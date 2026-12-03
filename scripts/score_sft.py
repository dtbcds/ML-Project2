"""Score prepared SFT examples without changing their text or pipeline manifests."""

import argparse
import ast
import bisect
import json
import random
import re
from pathlib import Path


def text(content):
    return content if isinstance(content, str) else "".join(part["text"] for part in content)


def code_features(answer):
    code = answer.removeprefix("```python\n").removesuffix("\n```")
    tree = ast.parse(code)

    def depth(node):
        children = list(ast.iter_child_nodes(node))
        return 1 + max((depth(child) for child in children), default=0)

    nodes = list(ast.walk(tree))
    controls = (ast.If, ast.For, ast.While, ast.Try, ast.With, ast.IfExp)
    return {"ast_nodes": len(nodes), "control_flow": sum(isinstance(n, controls) for n in nodes),
            "ast_depth": depth(tree)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--domain", choices=("math", "code"), required=True)
    args = parser.parse_args()

    from nanochat.datapipe import read_manifest, source_root
    from nanochat.tokenizer import get_tokenizer
    from tasks.customjson import CustomJSON

    manifest = read_manifest(args.source, "sft")
    if manifest is None:
        parser.error(f"{args.source} has not been prepared")
    task = CustomJSON(str(Path(source_root(args.source, "sft")) / "train.jsonl"))
    tokenizer = get_tokenizer()
    rows = []
    for index in range(len(task)):
        messages = task[index]["messages"]
        question = text(next(m["content"] for m in messages if m["role"] == "user"))
        answer = text(next(m["content"] for m in reversed(messages) if m["role"] == "assistant"))
        ids, mask = tokenizer.render_conversation({"messages": messages}, max_tokens=1_000_000)
        row = {"index": index, "tokens": len(ids), "valid": False}
        if not question.strip() or not answer.strip() or len(ids) > 1025:
            row["reason"] = "empty_or_truncated"
        else:
            try:
                features = ({"question_numbers": len(re.findall(r"\b\d+(?:\.\d+)?\b", question)),
                             "solution_steps": max(1, answer.count("\n") + answer.count(". ") + 1)}
                            if args.domain == "math" else code_features(answer))
                features["solution_tokens"] = sum(mask)
                row.update(valid=True, features=features)
            except SyntaxError:
                row["reason"] = "invalid_python"
        rows.append(row)

    valid = [row for row in rows if row["valid"]]
    if len(valid) < 3:
        parser.error("fewer than three valid examples")
    names = list(valid[0]["features"])
    values = {name: sorted(row["features"][name] for row in valid) for name in names}
    for row in valid:
        row["score"] = sum(bisect.bisect_left(values[name], row["features"][name]) / len(valid)
                           for name in names) / len(names)
    ordered = sorted(valid, key=lambda row: (row["score"], row["index"]))
    buckets = [[], [], []]
    for rank, row in enumerate(ordered):
        row["bucket"] = min(2, 3 * rank // len(ordered))
        buckets[row["bucket"]].append(row)

    rng = random.Random(42)
    for bucket in buckets:
        probe_count = min(50, max(5, len(bucket) // 20))
        for row in rng.sample(bucket, min(probe_count, len(bucket))):
            row["probe"] = True

    examples = []
    for level, bucket in enumerate(buckets):
        for row in rng.sample(bucket, min(5, len(bucket))):
            messages = task[row["index"]]["messages"]
            examples.append({"bucket": level, "index": row["index"], "score": row["score"],
                             "question": text(messages[0]["content"])[:300],
                             "answer": text(messages[-1]["content"])[:300]})

    output = Path("results") / f"scored_{args.source}.json"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump({"source": args.source, "domain": args.domain,
                   "fingerprint": manifest["fingerprint"], "rows": rows,
                   "bucket_counts": [len(bucket) for bucket in buckets],
                   "examples": examples}, f)
        f.write("\n")
    print(f"{output}: {len(valid)}/{len(rows)} valid; buckets {[len(b) for b in buckets]}")


if __name__ == "__main__":
    main()
