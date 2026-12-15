"""Reconstruct raw windows for augmentation, then resample and crop at task time."""

import numpy as np
import pyarrow.parquet as pq
from openpal_core import Package, inside
from openpal_core.validation import read_task


def dog_windows(package, task):
    p = Package(package)
    spec = read_task(task)
    report = p.validate(task)
    if report["task"] != "PASS" or spec["input"]["modality"] != "imu":
        raise ValueError("Strict task validation failed")
    return _windows(p, spec, report["excluded_assets"])


def _windows(p, spec, excluded):
    inp = spec["input"]
    names = [c[0].upper() + "Neck_" + c[1] for c in inp["channels"]]
    classes = spec["target"]["classes"]
    splits = {r["subject_id"]: r["split"] for r in p.rows("splits")}
    sessions = {r["session_id"]: r["test"] for r in p.rows("sessions")}
    chunks = []
    ids = []
    drop = set(excluded)
    for a in p.signals():
        if a["id"] in drop:
            continue
        t = pq.ParquetFile(inside(p.root, a["uri"])).read()
        hz = a["sample_rate"]
        n = int(spec["window"]["duration_seconds"] * hz)
        step = int(spec["window"]["stride_seconds"] * hz)
        if (
            n / hz != spec["window"]["duration_seconds"]
            or step / hz != spec["window"]["stride_seconds"]
            or n <= 0
            or step <= 0
        ):
            raise ValueError("Expected positive window and stride")
        time = t["t_sec"].to_numpy()
        if not np.allclose(np.diff(time), 1 / hz, rtol=0, atol=1e-5):
            raise ValueError("Timestamp gap")
        x = np.column_stack([t[k].to_numpy() for k in names]).astype(np.float32)
        y = np.zeros(len(t), np.int32)
        for field in ("Behavior_1", "Behavior_2", "Behavior_3"):
            d = t[field].combine_chunks().dictionary_encode()
            bits = np.array(
                [1 << classes.index(v) if v in classes else 0 for v in d.dictionary.to_pylist()],
                np.int32,
            )
            y |= bits[d.indices.to_numpy()]
        start = np.arange(0, len(t) - n + 1, step)
        seq = y[start[:, None] + np.arange(n)]
        valid = (seq == seq[:, :1]).all(1) & np.isin(seq[:, 0], 1 << np.arange(len(classes)))
        start = start[valid]
        signal = x[start[:, None] + np.arange(n)]
        if not np.isfinite(signal).all():
            raise ValueError("Nonfinite signal")
        chunks.append(signal)
        dog = a["subject_id"]
        for i in start:
            ids.append(
                (
                    dog,
                    sessions[a["session_id"]],
                    float(time[i]),
                    int(y[i]).bit_length() - 1,
                    splits[dog],
                )
            )
    return ids, np.concatenate(chunks)


def resample(x, window, hz, source_hz=100):
    try:
        from scipy.signal import resample_poly
    except ModuleNotFoundError as exc:
        raise ImportError("Install openpal[imu] or openpal-loader[imu] for resampling") from exc

    if window["crop"] != "center":
        raise ValueError("Only center crop supported")
    y = resample_poly(x, up=hz, down=source_hz, axis=1, padtype="line")
    n = window["output_samples"]
    start = (y.shape[1] - n) // 2
    if start < 0 or n <= 0:
        raise ValueError("Invalid crop")
    return np.ascontiguousarray(y[:, start : start + n].transpose(0, 2, 1))
