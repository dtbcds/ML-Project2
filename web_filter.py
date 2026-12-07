"""FineWeb selection filters and the FineWeb-Edu scoring job."""

import hashlib
import json
import os
from pathlib import Path


def long_english(document, record):
    score = record.get("language_score") or 0
    tokens = record.get("token_count") or 0
    return score >= 0.92 and 200 <= tokens <= 8192


_selected = None


def educational(document, record):
    global _selected
    if _selected is None:
        root = Path(os.environ["NANOCHAT_BASE_DIR"]) / "selection" / "fineweb_edu"
        _selected = set().union(*(set(p.read_text().splitlines()) for p in sorted(root.glob("*.ids"))))
        if not _selected:
            raise RuntimeError(f"No FineWeb-Edu selections found in {root}")
    return hashlib.sha256(document.encode("utf-8")).hexdigest() in _selected


def score_fineweb():
    """Score the four catalog shards, then write a standard data-pipeline config."""
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_name = "HuggingFaceFW/fineweb-edu-classifier"
    root = Path(os.environ["NANOCHAT_BASE_DIR"])
    raw = root / "raw" / "HuggingFaceFW--fineweb" / "sample-10BT" / "train"
    selected = root / "selection" / "fineweb_edu"
    selected.mkdir(parents=True, exist_ok=True)
    paths = [raw / f"{i:05d}.parquet" for i in range(4)]
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError(f"Download the four catalog FineWeb shards first: {raw}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval().cuda()
    params = sum(p.numel() for p in model.parameters())
    revision = model.config._commit_hash
    totals = []
    for shard, path in enumerate(paths):
        ids_path = selected / f"{shard:05d}.ids"
        stats_path = selected / f"{shard:05d}.json"
        if ids_path.exists() and stats_path.exists():
            totals.append(json.loads(stats_path.read_text()))
            continue
        scored = kept = tokens = 0
        tmp = ids_path.with_suffix(".tmp")
        with tmp.open("w") as out, torch.inference_mode():
            for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["text"]):
                docs = [doc or "" for doc in batch.column(0).to_pylist()]
                inputs = tokenizer(docs, padding=True, truncation=True, max_length=512, return_tensors="pt")
                tokens += int(inputs["attention_mask"].sum())
                logits = model(**{k: v.cuda() for k, v in inputs.items()}).logits[:, 0].float().cpu()
                for doc, score in zip(docs, logits):
                    scored += 1
                    if score >= 2.0:
                        kept += 1
                        out.write(hashlib.sha256(doc.encode("utf-8")).hexdigest() + "\n")
        tmp.replace(ids_path)
        stats = {"scored": scored, "kept": kept, "tokens": tokens, "revision": revision}
        stats_path.write_text(json.dumps(stats))
        totals.append(stats)
        print(f"shard {shard}: {kept:,}/{scored:,} kept", flush=True)

    if any(s["revision"] != revision for s in totals):
        raise RuntimeError("Classifier revision changed between shards; remove old selections and rescore")
    digest = hashlib.sha256()
    for shard in range(4):
        digest.update((selected / f"{shard:05d}.ids").read_bytes())
    config = {"pretrain": {"fineweb_edu": {
        "registry": "fineweb", "num_shards": 4, "filter": "web_filter:educational",
        "data_flops": 2 * params * sum(s["tokens"] for s in totals),
        "notes": f"{model_name}@{revision}; score >= 2; sha256 {digest.hexdigest()}",
    }}}
    Path("results").mkdir(exist_ok=True)
    Path("results/fineweb_edu_config.json").write_text(json.dumps(config, indent=2))
    print(f"selected {sum(s['kept'] for s in totals):,}; C_data={config['pretrain']['fineweb_edu']['data_flops']:.3e}")


if __name__ == "__main__":
    score_fineweb()
