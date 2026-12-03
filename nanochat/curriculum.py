"""Reorder a prepared SFT mixture using scored training indices."""

import json
import random
from pathlib import Path

import numpy as np

from nanochat.datapipe import read_manifest
from tasks.customjson import CustomJSON


def order_mixture(dataset, strategy, score_dir):
    rng = random.Random(42)
    scored = {}
    for source in ("gsm8k", "mbpp", "tinygsm"):
        with (Path(score_dir) / f"scored_{source}.json").open(encoding="utf-8") as f:
            scored[source] = json.load(f)
        assert scored[source]["fingerprint"] == read_manifest(source, "sft")["fingerprint"]

    groups = {}
    eligible = {}
    for task_idx, task in enumerate(dataset.tasks):
        if not isinstance(task, CustomJSON):
            raise ValueError("curriculum requires integer SFT mixture epochs")
        source = Path(task.filepath).parent.name
        rows = scored[source]["rows"] if source in scored else None
        for local in range(len(task)):
            score = rows[local] if rows is not None else None
            if score is not None and (not score["valid"] or score.get("probe", False)):
                continue
            position = int(dataset.starts[task_idx]) + local
            bucket = score["bucket"] if score is not None else None
            groups.setdefault(source, []).append((position, bucket))
            eligible[position] = source

    pools = {}
    for source, entries in groups.items():
        if strategy == "random" or source not in scored:
            rng.shuffle(entries)
            pools[source] = iter(position for position, _ in entries)
        else:
            levels = range(3) if strategy == "easy" else range(2, -1, -1)
            ordered = []
            for level in levels:
                part = [position for position, bucket in entries if bucket == level]
                rng.shuffle(part)
                ordered.extend(part)
            pools[source] = iter(ordered)

    slots = (eligible[int(position)] for position in dataset.order if int(position) in eligible)
    order = [next(pools[source]) for source in slots]
    dataset.order = np.asarray(order, dtype=np.int64)
    dataset.num_conversations = len(order)
    return len(order)
