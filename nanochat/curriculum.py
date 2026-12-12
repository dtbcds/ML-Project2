"""Reorder a prepared SFT mixture using scored training indices."""

import json
import math
import random
from pathlib import Path

import numpy as np

from nanochat.datapipe import read_manifest
from tasks.customjson import CustomJSON


def order_mixture(dataset, strategy, score_dir, seed=42):
    rng = random.Random(seed)
    scored = {}
    sources = ("gsm8k", "mbpp", "tinygsm")
    for extra in ("tinygsm_unique", "tinygsm_scale"):
        if any(Path(task.filepath).parent.name == extra for task in dataset.tasks):
            sources += (extra,)
    for source in sources:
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
            difficulty = score["score"] if score is not None else None
            groups.setdefault(source, []).append((position, bucket, difficulty))
            eligible[position] = source

    pools = {}
    for source, entries in groups.items():
        if strategy == "random" or source not in scored:
            rng.shuffle(entries)
            pools[source] = iter(position for position, _, _ in entries)
        elif strategy == "hard_fine" or (strategy == "hard_fine_tinygsm" and source in ("tinygsm", "tinygsm_unique", "tinygsm_scale")):
            rng.shuffle(entries)
            entries.sort(key=lambda entry: (entry[1], entry[2]), reverse=True)
            pools[source] = iter(position for position, _, _ in entries)
        else:
            levels = range(3) if strategy == "easy" else range(2, -1, -1)
            ordered = []
            tail = []
            for level in levels:
                part = [position for position, bucket, _ in entries if bucket == level]
                rng.shuffle(part)
                if strategy == "hard_tail":
                    held = len(part) // 5
                    ordered.extend(part[:-held] if held else part)
                    tail.extend(part[-held:] if held else [])
                else:
                    ordered.extend(part)
            if tail:
                rng.shuffle(tail)
                ordered.extend(tail)
            pools[source] = iter(ordered)

    template = list(dataset.order)
    if seed != 42:
        random.Random(seed).shuffle(template)
    slots = (eligible[int(position)] for position in template if int(position) in eligible)
    order = [next(pools[source]) for source in slots]
    dataset.order = np.asarray(order, dtype=np.int64)
    dataset.num_conversations = len(order)
    return len(order)


class AdaptiveMixture:
    """Keep source slots fixed while sampling scored difficulty buckets."""

    def __init__(self, dataset, score_dir, seed=42):
        self.dataset = dataset
        self.rng = random.Random(seed)
        self.groups = {}
        self.probes = {}
        self.probabilities = {}
        self.ema = {}
        self.consumed = {}
        scored = {}
        first_tasks = {}
        for source in ("gsm8k", "mbpp", "tinygsm"):
            with (Path(score_dir) / f"scored_{source}.json").open(encoding="utf-8") as f:
                scored[source] = json.load(f)
            assert scored[source]["fingerprint"] == read_manifest(source, "sft")["fingerprint"]
            self.groups[source] = [[], [], []]
            self.probabilities[source] = [1 / 3] * 3
            self.ema[source] = [0.0] * 3

        eligible = {}
        for task_idx, task in enumerate(dataset.tasks):
            if not isinstance(task, CustomJSON):
                raise ValueError("adaptive curriculum requires integer SFT mixture epochs")
            source = Path(task.filepath).parent.name
            first_tasks.setdefault(source, task)
            rows = scored[source]["rows"] if source in scored else None
            for local in range(len(task)):
                row = rows[local] if rows is not None else None
                if row is not None and (not row["valid"] or row.get("probe", False)):
                    continue
                position = int(dataset.starts[task_idx]) + local
                eligible[position] = source
                if row is not None:
                    self.groups[source][row["bucket"]].append(position)
                else:
                    self.groups.setdefault(source, []).append(position)

        template = list(dataset.order)
        if seed != 42:
            random.Random(seed).shuffle(template)
        self.slots = [eligible[int(pos)] for pos in template if int(pos) in eligible]
        self.unscored_cursor = {}
        for source, positions in self.groups.items():
            if source not in scored:
                self.rng.shuffle(positions)
                self.unscored_cursor[source] = 0
        for source, data in scored.items():
            task = first_tasks[source]
            for bucket in range(3):
                self.probes[(source, bucket)] = [task[row["index"]] for row in data["rows"]
                                                  if row.get("probe") and row["bucket"] == bucket]
                assert self.groups[source][bucket] and self.probes[(source, bucket)]
                self.consumed[(source, bucket)] = {"examples": 0, "tokens": 0}

    def __len__(self):
        return len(self.slots)

    def __getitem__(self, index):
        source = self.slots[index]
        if source in self.probabilities:
            bucket = self.rng.choices(range(3), weights=self.probabilities[source])[0]
            position = self.rng.choice(self.groups[source][bucket])
            info = (source, bucket)
        else:
            positions = self.groups[source]
            cursor = self.unscored_cursor[source]
            position = positions[cursor % len(positions)]
            self.unscored_cursor[source] = cursor + 1
            info = None
        task_idx = int(np.searchsorted(self.dataset.starts, position, side="right")) - 1
        conversation = self.dataset.tasks[task_idx][position - int(self.dataset.starts[task_idx])]
        return {**conversation, "_curriculum": info}

    def record(self, source, bucket, tokens):
        counts = self.consumed[(source, bucket)]
        counts["examples"] += 1
        counts["tokens"] += tokens

    def update(self, previous, current, alpha=0.8, beta=5.0, exploration=0.15, signal="progress"):
        for source in self.probabilities:
            for bucket in range(3):
                key = (source, bucket)
                if not math.isfinite(current[key]):
                    raise ValueError(f"non-finite probe loss for {key}")
                value = ((previous[key] - current[key]) / max(previous[key], 1e-8)
                         if signal == "progress" else current[key])
                self.ema[source][bucket] = alpha * self.ema[source][bucket] + (1 - alpha) * value
            logits = [beta * value for value in self.ema[source]]
            values = [math.exp(value - max(logits)) for value in logits]
            total = sum(values)
            self.probabilities[source] = [(1 - exploration) * value / total + exploration / 3
                                          for value in values]
