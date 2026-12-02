"""Sample a prepared catalogue source and report token lengths for manual review."""

import argparse
import json
import random
from pathlib import Path


def percentile(values, fraction):
    values = sorted(values)
    return values[round((len(values) - 1) * fraction)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("pretrain", "sft"), required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--sample-size", type=int, default=100)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")

    from nanochat.datapipe import read_manifest, source_root
    from nanochat.tokenizer import get_tokenizer

    manifest = read_manifest(args.source, args.kind)
    if manifest is None:
        parser.error(f"{args.source} has not been prepared")
    tokenizer = get_tokenizer()
    rng = random.Random(42)

    if args.kind == "sft":
        from tasks.customjson import CustomJSON

        task = CustomJSON(str(Path(source_root(args.source, "sft")) / "train.jsonl"))
        examples = (task[i] for i in rng.sample(range(len(task)), min(args.sample_size, len(task))))
        samples = []
        for example in examples:
            ids, _ = tokenizer.render_conversation(example, max_tokens=1_000_000)
            samples.append((len(ids), json.dumps(example, ensure_ascii=False)))
    else:
        import pyarrow.parquet as pq
        from nanochat.dataset import list_parquet_files

        groups = []
        for path in list_parquet_files(args.source, "train"):
            parquet = pq.ParquetFile(path)
            groups.extend((path, i, parquet.metadata.row_group(i).num_rows)
                          for i in range(parquet.num_row_groups))
        if not groups:
            parser.error(f"{args.source} has no training documents")
        samples = []
        for path, group, _ in rng.choices(groups, weights=[g[2] for g in groups], k=args.sample_size):
            rows = pq.ParquetFile(path).read_row_group(group, columns=["text"])["text"]
            document = rows[rng.randrange(len(rows))].as_py()
            samples.append((len(tokenizer.encode(document)), document))

    lengths = [length for length, _ in samples]
    report = {
        "source": args.source,
        "kind": args.kind,
        "manifest_fingerprint": manifest["fingerprint"],
        "pipeline_counts": manifest["counts"],
        "sample_size": len(samples),
        "token_lengths": {"min": min(lengths), "median": percentile(lengths, 0.5),
                          "p90": percentile(lengths, 0.9), "max": max(lengths)},
        "samples": [{"tokens": length, "preview": text[:1000]}
                    for length, text in samples],
    }
    output = Path("results") / f"audit_{args.kind}_{args.source}.json"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(output)


if __name__ == "__main__":
    main()
