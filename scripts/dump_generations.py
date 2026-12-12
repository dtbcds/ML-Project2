"""Diagnostic (not part of the graded pipeline): dump the RAW generations of a model on the validation suite.

scripts/evaluate.py --save-outputs rewrites every math answer to "#### N", so it cannot show whether the model called the
calculator, wrote a chain of thought, or never produced "####" at all. This script runs the same greedy generation as the
official solver (same prompts, same per-problem seeds, 512 new tokens) but keeps the decoded completion, tool calls
included. It can also draw K samples per problem (temperature 1, 256 new tokens: the RL sampling setup) to measure
pass@1 and pass@K, which tells whether RL sharpens the model or drifts.

Examples:
    python -m scripts.dump_generations --model rl:rl_ast_functions_mixed40 --model sft:sft_ast_functions
    python -m scripts.dump_generations --model rl:rl_ast_functions_mixed40 --samples 16 --sample-subsets arithmetic,gsm8k_easy
    python -m scripts.dump_generations --model rl:rl_codeparrot_ast_mixed40:500     # an intermediate RL checkpoint

Outputs, per model, in --output-dir (default results/generations):
    <model>.jsonl         one record per (problem, greedy|sample): raw text, correctness, tokens, tool calls, hack flag
    <model>_summary.json  per-subset statistics (also printed)
A model that cannot be loaded (missing checkpoint) is reported and skipped, so one command can scan a list of tags.
"""

import os
import ast
import json
import argparse
from collections import defaultdict

CALC_START = "<|python_start|>"


def returns_constant_only(program):
    """
    True if the first function of `program` returns only expressions that contain no variable (e.g. `return 200`):
    the signature of a program that hard-codes the expected value of the test shown in the prompt (MBPP reward hacking).
    """
    try:
        tree = ast.parse(program)
    except (SyntaxError, ValueError, RecursionError):
        return False
    functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not functions:
        return False
    returns = [n for n in ast.walk(functions[0]) if isinstance(n, ast.Return) and n.value is not None]
    if not returns:
        return False
    return all(not any(isinstance(m, ast.Name) for m in ast.walk(r.value)) for r in returns)


def solver_output(item, text, extract_math_answer, extract_program):
    """What the official solver (math_aggregation=first, code_selection=first) hands to the scorer for one completion."""
    if item["family"] == "math":
        answer = extract_math_answer(text)
        return text if answer is None else f"#### {answer}"
    return extract_program(text)


def record_of(item, text, n_tokens, score_item, extract_math_answer, extract_program, mode, sample_idx):
    output = solver_output(item, text, extract_math_answer, extract_program)
    correct, extracted = score_item(item, output)
    return {
        "id": item["id"], "family": item["family"], "subset": item["subset"], "mode": mode, "sample": sample_idx,
        "correct": bool(correct), "extracted": extracted, "tokens": n_tokens,
        "n_calc": text.count(CALC_START), "has_answer_marker": "####" in text,
        "const_return": bool(item["family"] == "code" and returns_constant_only(output)),
        "text": text,
    }


def summarize(records, k):
    """Per-subset statistics of the greedy records and (if present) the sampled records."""
    out = {}
    for subset in sorted({r["subset"] for r in records}):
        sub = [r for r in records if r["subset"] == subset]
        entry = {}
        greedy = [r for r in sub if r["mode"] == "greedy"]
        if greedy:
            n = len(greedy)
            entry["greedy"] = {
                "n": n, "accuracy": sum(r["correct"] for r in greedy) / n,
                "mean_generated_tokens": sum(r["tokens"] for r in greedy) / n,
                "calculator_used": sum(r["n_calc"] > 0 for r in greedy) / n,
                "no_answer_marker": sum(not r["has_answer_marker"] for r in greedy) / n,
                "no_extracted_answer": sum(r["extracted"] in (None, "") for r in greedy) / n,
                "constant_return": sum(r["const_return"] for r in greedy) / n,
            }
            by_calc = {True: [r for r in greedy if r["n_calc"] > 0], False: [r for r in greedy if r["n_calc"] == 0]}
            entry["greedy"]["accuracy_with_calculator"] = (
                sum(r["correct"] for r in by_calc[True]) / len(by_calc[True]) if by_calc[True] else None)
            entry["greedy"]["accuracy_without_calculator"] = (
                sum(r["correct"] for r in by_calc[False]) / len(by_calc[False]) if by_calc[False] else None)
        sampled = [r for r in sub if r["mode"] == "sample"]
        if sampled:
            per_problem = defaultdict(list)
            for r in sampled:
                per_problem[r["id"]].append(r["correct"])
            entry["sampled"] = {
                "problems": len(per_problem), "samples_per_problem": k,
                "pass@1": sum(sum(v) / len(v) for v in per_problem.values()) / len(per_problem),
                f"pass@{k}": sum(any(v) for v in per_problem.values()) / len(per_problem),
                "mean_generated_tokens": sum(r["tokens"] for r in sampled) / len(sampled),
                "calculator_used": sum(r["n_calc"] > 0 for r in sampled) / len(sampled),
                "no_answer_marker": sum(not r["has_answer_marker"] for r in sampled) / len(sampled),
                "constant_return": sum(r["const_return"] for r in sampled) / len(sampled),
            }
        out[subset] = entry
    return out


def print_summary(model_spec, summary):
    print(f"\n=== {model_spec}")
    for subset, entry in summary.items():
        if "greedy" in entry:
            g = entry["greedy"]
            fmt = lambda v: "n/a" if v is None else f"{100 * v:.1f}"
            print(f"  {subset:>14s} greedy: acc {100 * g['accuracy']:5.1f} | gen tokens {g['mean_generated_tokens']:6.1f} | "
                  f"calc used {100 * g['calculator_used']:5.1f}% (acc {fmt(g['accuracy_with_calculator'])} with / "
                  f"{fmt(g['accuracy_without_calculator'])} without) | no '####' {100 * g['no_answer_marker']:5.1f}% | "
                  f"no answer extracted {100 * g['no_extracted_answer']:5.1f}% | const-return {100 * g['constant_return']:5.1f}%")
        if "sampled" in entry:
            s = entry["sampled"]
            k = s["samples_per_problem"]
            print(f"  {subset:>14s} T=1 x{k}: pass@1 {100 * s['pass@1']:5.1f} | pass@{k} {100 * s[f'pass@{k}']:5.1f} | "
                  f"gen tokens {s['mean_generated_tokens']:6.1f} | calc used {100 * s['calculator_used']:5.1f}%")


def safe_name(spec):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="model spec (sft:tag, rl:tag, rl:tag:step, ...), repeatable")
    parser.add_argument("--suite", type=str, default="data/val")
    parser.add_argument("--families", type=str, default="math,code")
    parser.add_argument("--max-problems", type=int, default=-1, help="random subset of this many problems (-1 = all)")
    parser.add_argument("--samples", type=int, default=0, help="K sampled completions per problem at temperature 1 (0 = greedy only)")
    parser.add_argument("--sample-subsets", type=str, default="arithmetic,gsm8k_easy,python_math",
                        help="subsets that get the K samples (sampling mbpp_easy is cheap too, add it if you want)")
    parser.add_argument("--output-dir", type=str, default="results/generations")
    parser.add_argument("--batch-size", type=int, default=256, help="rows generated together (problems x samples)")
    parser.add_argument("--device-type", type=str, default="")
    args = parser.parse_args()

    import random
    import torch
    from nanochat.common import compute_init, compute_cleanup, autodetect_device_type
    from nanochat.checkpoint_manager import load_model_spec
    from nanochat.inference import MeteredLM, item_seed
    from tasks.eval_suite import load_suite, public_view, score_item, extract_math_answer, extract_program

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    assert not ddp, "run this script on one GPU (no torchrun)"
    os.makedirs(args.output_dir, exist_ok=True)

    items = load_suite(args.suite, families=tuple(args.families.split(",")))
    if 0 < args.max_problems < len(items):
        items = random.Random(0).sample(items, args.max_problems)
    sample_subsets = set(s for s in args.sample_subsets.split(",") if s)
    print(f"{len(items)} problems from {args.suite}; K={args.samples} samples on {sorted(sample_subsets)}")

    for spec in args.model:
        try:
            model, tokenizer, meta = load_model_spec(spec, device, phase="eval")
        except Exception as e:  # missing checkpoint etc.: report and go on with the next model
            print(f"\n!!! cannot load {spec}: {type(e).__name__}: {e}")
            continue
        lm = MeteredLM(model, tokenizer)
        records = []

        def run(batch, mode, k, max_tokens, temperature, salt):
            lm.reset()
            prompts = [lm.render_chat(public_view(it)["question"]) for it in batch]
            completions = lm.generate_many(
                prompts, keys=[it["id"] for it in batch], num_samples=k, max_tokens=max_tokens,
                temperature=temperature, top_k=50, seeds=[item_seed(it["id"], salt=salt) for it in batch])
            for it, comps in zip(batch, completions):
                for j, c in enumerate(comps):
                    records.append(record_of(it, lm.decode(c), len(c), score_item, extract_math_answer,
                                             extract_program, mode, j))

        with torch.inference_mode():
            # greedy, exactly as the official solver (OFFICIAL_CONFIG: 1 sample, temperature 0, 512 tokens)
            for b in range(0, len(items), args.batch_size):
                run(items[b:b + args.batch_size], "greedy", 1, 512, 0.0, 0)
            if args.samples > 0:
                chosen = [it for it in items if it["subset"] in sample_subsets]
                per_call = max(1, args.batch_size // args.samples)
                for b in range(0, len(chosen), per_call):
                    run(chosen[b:b + per_call], "sample", args.samples, 256, 1.0, 1)  # RL: temperature 1, 256 tokens

        summary = summarize(records, args.samples)
        name = safe_name(spec)
        with open(os.path.join(args.output_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        with open(os.path.join(args.output_dir, f"{name}_summary.json"), "w", encoding="utf-8") as f:
            json.dump({"model": spec, "samples": args.samples, "summary": summary}, f, indent=2)
        print_summary(spec, summary)
        del lm, model
        if device_type == "cuda":
            torch.cuda.empty_cache()
    compute_cleanup()


if __name__ == "__main__":
    main()
