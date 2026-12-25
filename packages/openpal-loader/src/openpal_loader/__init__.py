"""Small map-style datasets. Torch's DataLoader can collate NumPy items."""

import wave
from pathlib import Path

import numpy as np
from openpal_core import Package, ValidationError, inside
from openpal_core.union import validate_union
from openpal_core.validation import read_task

from .imu import _windows, resample


class Dataset:
    def __init__(self, inputs, labels, ids, excluded, stats=None):
        self.inputs = inputs
        self.labels = labels
        self.ids = ids
        self.excluded_assets = excluded
        self.stats = stats
        if not len(labels):
            raise ValueError("Empty split after filtering")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        x = self.inputs[index]
        if isinstance(x, Path):
            with wave.open(str(x), "rb") as f:
                raw = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
                x = raw.reshape(-1, f.getnchannels()).T.astype(np.float32) / 32768
        return x, int(self.labels[index])


def _validate_once(package, task):
    spec = read_task(task)
    if Path(package).is_file():
        packages, report = validate_union(package, task)
    else:
        packages = [Package(package)]
        report = packages[0].validate(task)
    if report["task"] != "PASS":
        raise ValidationError("STRICT_TASK_FAILED", "Strict task validation failed")
    return packages, spec, report


def load_splits(package, task, splits=("train", "val", "test")):
    """Validate package and task once, then build map-style datasets for all requested splits."""
    requested = tuple(splits)
    if not requested or any(s not in ("train", "val", "test") for s in requested):
        raise ValueError(requested)
    packages, spec, report = _validate_once(package, task)
    inp = spec["input"]
    excluded = report["excluded_assets"]
    if inp["modality"] == "audio":
        target = spec["target"]
        drop = set(excluded)
        all_assets = [(p, a) for p in packages for a in p.signals() if a["id"] not in drop]
        out = {}
        for split in requested:
            assets = [(p, a) for p, a in all_assets if a["split"] == split]
            out[split] = Dataset(
                [inside(p.root, a["uri"]) for p, a in assets],
                [target["classes"].index(a["labels"][target["label"]]) for p, a in assets],
                [a["id"] for p, a in assets],
                excluded,
            )
        return out
    ids, raw = _windows(packages[0], spec, excluded)
    x = resample(raw, spec["window"], inp["sampling_rate"])
    parts = np.array([i[-1] for i in ids])
    stats = None
    if spec.get("normalization"):
        train = x[parts == "train"]
        if len(train) == 0:
            raise ValueError("No training windows")
        mean = train.mean((0, 2), dtype=np.float64)
        std = train.std((0, 2), dtype=np.float64)
        stats = {"mean": mean.tolist(), "std": std.tolist()}
        x = (x - mean.astype(np.float32)[:, None]) / np.maximum(
            std.astype(np.float32)[:, None], 1e-6
        )
    return {
        split: Dataset(
            x[parts == split],
            [i[3] for i in ids if i[-1] == split],
            [i[:3] for i in ids if i[-1] == split],
            excluded,
            stats,
        )
        for split in requested
    }


def load_dataset(package, task, split):
    """Load the requested split. Audio is decoded lazily and keeps its native length."""
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    return load_splits(package, task, splits=(split,))[split]
