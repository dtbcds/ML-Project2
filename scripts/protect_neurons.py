"""Probe SFT task gradients, then protect MLP neurons from an RL checkpoint."""

import argparse
import copy
import os
import random

import torch

from nanochat.checkpoint_manager import checkpoint_dir_of, find_last_step, load_checkpoint, load_model, save_checkpoint
from nanochat.compute import ledger_add_stage, ledger_from_meta, train_flops
from nanochat.datapipe import fingerprints
from tasks.registry import build_task


SFT_TAG = "sft_ast_functions"
RL_TAG = "rl_ast_functions_mixed40"
SCORES = "results/mbpp_neuron_scores.pt"
MODES = {"task10": (0.10, "task"), "task30": (0.30, "task"),
         "weighted30": (0.30, "weighted"), "random10": (0.10, "random")}


def probe(args):
    device = torch.device("cuda")
    model, tokenizer, meta = load_model("sft", device, phase="train", model_tag=SFT_TAG)
    layers = list(model.transformer.h)
    scores = {}
    cost = 0.0
    rng = random.Random(42)
    for source in ("mbpp", "gsm8k"):
        task, _ = build_task(source, kind="sft")
        selected = rng.sample(range(len(task)), min(args.samples, len(task)))
        importance = [torch.zeros(layer.mlp.c_fc.out_features, device=device) for layer in layers]
        for index in selected:
            ids, mask = tokenizer.render_conversation(task[index], max_tokens=model.config.sequence_len + 1)
            x = torch.tensor(ids[:-1], device=device).unsqueeze(0)
            y = torch.tensor(ids[1:], device=device).unsqueeze(0)
            y[torch.tensor(mask[1:], device=device).unsqueeze(0) == 0] = -1
            if x.numel() < 2 or not (y != -1).any():
                continue
            model.zero_grad(set_to_none=True)
            model(x, y).backward()
            cost += train_flops(model, x.numel())
            for i, layer in enumerate(layers):
                up = layer.mlp.c_fc.weight.grad.float().square().mean(dim=1)
                down = layer.mlp.c_proj.weight.grad.float().square().mean(dim=0)
                importance[i] += up + down
        scores[source] = torch.stack([v.cpu() / len(selected) for v in importance])
        print(f"{source}: probed {len(selected)} training examples", flush=True)
    os.makedirs(os.path.dirname(SCORES), exist_ok=True)
    torch.save({"scores": scores, "flops": cost, "samples": args.samples,
                "sft_tag": SFT_TAG, "sft_step": meta["step"],
                "data": fingerprints(["mbpp", "gsm8k"], "sft")}, SCORES)
    print(f"Saved {SCORES}; probe FLOPs {cost:.3e}", flush=True)


def protect(args):
    if args.mode not in MODES:
        raise ValueError(f"mode must be one of {tuple(MODES)}")
    probe_data = torch.load(SCORES, map_location="cpu", weights_only=True)
    sft_dir, rl_dir = checkpoint_dir_of("sft", SFT_TAG), checkpoint_dir_of("rl", RL_TAG)
    sft_step, rl_step = find_last_step(sft_dir), find_last_step(rl_dir)
    sft, _, sft_meta = load_checkpoint(sft_dir, sft_step, "cpu")
    rl, _, rl_meta = load_checkpoint(rl_dir, rl_step, "cpu")
    if probe_data["sft_step"] != sft_step or sft_meta["model_config"] != rl_meta["model_config"]:
        raise ValueError("Probe and checkpoints do not match")
    if rl_meta["compute_ledger"]["stages"][:-1] != sft_meta["compute_ledger"]["stages"]:
        raise ValueError("RL checkpoint does not descend from SFT checkpoint")
    fraction, kind = MODES[args.mode]
    scores = probe_data["scores"]
    # Rank within each layer so every layer receives the same protected fraction.
    specificity = scores["mbpp"] / (scores["gsm8k"] + scores["gsm8k"].median(dim=1).values[:, None] * 0.01 + 1e-12)
    generator = torch.Generator().manual_seed(42)
    merged = dict(rl)
    protected = 0
    for i, row in enumerate(specificity):
        up_key = f"transformer.h.{i}.mlp.c_fc.weight"
        down_key = f"transformer.h.{i}.mlp.c_proj.weight"
        count = max(1, round(fraction * row.numel()))
        index = (torch.randperm(row.numel(), generator=generator) if kind == "random"
                 else row.argsort(descending=True))[:count]
        strength = (0.75 * row[index] / row[index].max().clamp_min(1e-12)
                    if kind == "weighted" else torch.ones(count))
        up, down = rl[up_key].clone(), rl[down_key].clone()
        up[index] += strength[:, None] * (sft[up_key][index] - up[index])
        down[:, index] += strength[None, :] * (sft[down_key][:, index] - down[:, index])
        merged[up_key], merged[down_key] = up, down
        protected += count * (up.shape[1] + down.shape[0])
    meta = copy.deepcopy(rl_meta)
    meta["neuron_protection"] = {"mode": args.mode, "protected_parameters": protected,
                                  "probe_samples_per_task": probe_data["samples"],
                                  "probe_data": probe_data["data"]}
    meta["compute_ledger"] = ledger_add_stage(ledger_from_meta(rl_meta), "sft", probe_data["flops"],
                                               method="task_specific_parameter_selection", mode=args.mode,
                                               data=probe_data["data"])
    out = checkpoint_dir_of("rl", f"rl_ast_functions_{args.mode}")
    if os.path.exists(out):
        raise FileExistsError(out)
    save_checkpoint(out, rl_step, merged, None, meta)
    print(f"{args.mode}: protected {protected:,} MLP weights / {sum(v.numel() for v in rl.values()):,} total", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["probe", "protect"])
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--samples", type=int, default=64)
    options = parser.parse_args()
    if options.action == "probe":
        probe(options)
    elif not options.mode:
        parser.error("--mode is required for protect")
    else:
        protect(options)
