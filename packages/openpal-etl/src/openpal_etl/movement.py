"""Native-rate movement sources. No interpolation or model normalization."""

import hashlib
import itertools
import json
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from openpal_core import Builder, digest, inside, signal_hash
from pyarrow import csv


def record(b, sid, key, source, t, hz, axes, *, label=None, split=None, **meta):
    b.subject(sid, source, split)
    b.session(key, sid, source)
    uri = "assets/raw/" + hashlib.sha256(key.encode()).hexdigest() + ".parquet"
    dest = b.root / uri
    dest.parent.mkdir(exist_ok=True, parents=True)
    pq.write_table(t, dest, compression="zstd")
    payload = b"".join(t[k].to_numpy().astype("<f8", copy=False).tobytes() for k in axes)
    b.add(
        "assets",
        key,
        source,
        asset_id=key,
        subject_id=sid,
        session_id=key,
        uri=uri,
        modality="imu",
        sample_rate=hz,
        frames=len(t),
        sha256=digest(dest),
        signal_sha256=signal_hash("imu", hz, len(axes), "float64", payload, axes=axes),
        axes=axes,
        **meta,
    )
    if label:
        tags = t[label].to_pylist()
        edges = [0] + [i for i in range(1, len(t)) if tags[i] != tags[i - 1]] + [len(t)]
        for i, j in itertools.pairwise(edges):
            if tags[i]:
                b.event(
                    key, sid, key, f"{source}:{i + 1}-{j}", i / hz, j / hz, "behavior", str(tags[i])
                )


def movement(out, name, url, species):
    b = Builder(out, name, url, species, access="public")
    b.meta.update(
        clock="sample index from stream start",
        offset_unit="seconds",
        time_role="sampling",
        time_precision="sample",
        signal_units="native values, no unit conversion",
    )
    return b


def dunford(raw, out):
    b = movement(out, "dunford", "https://doi.org/10.5061/dryad.q2bvq83sx", ["cat"])
    b.meta.update(terms_ref="CC0-1.0", rights_provenance="verified_primary")
    f = next(raw.glob("*.csv"))
    b.source(f)
    table = csv.read_csv(f, convert_options=csv.ConvertOptions(column_types={"Time": pa.string()}))
    b.meta.update(
        split_rule="seven-class holdout M4 validation, F2 and M2 test",
        warnings=[
            "File order and Time retained. Same-second timestamps are repeated. No wall-clock interpolation."
        ],
    )
    ids = table["ID"].to_numpy()
    # Separate clips at wall-clock gaps. Never bridge unrelated segments.
    seconds = table["Time"].to_pylist()
    from datetime import time

    stamp = [time.fromisoformat(v) for v in seconds]
    dt = np.diff([t.hour * 3600 + t.minute * 60 + t.second for t in stamp])
    cuts = np.r_[0, np.flatnonzero((ids[:-1] != ids[1:]) | (dt < 0) | (dt > 1)) + 1, len(ids)]
    for lo, hi in itertools.pairwise(cuts):
        sid = ids[lo]
        split = "test" if sid in ("F2", "M2") else "val" if sid == "M4" else "train"
        record(
            b,
            sid,
            f"{sid}-{lo}",
            f"{f.name}:{lo + 1}-{hi}",
            table.slice(int(lo), int(hi - lo)),
            40,
            ["AccX", "AccY", "AccZ"],
            label="Behaviour",
            split=split,
        )
    return b.finish()


def purrbuddy(raw, out):
    b = movement(
        out, "purrbuddy", "https://github.com/IsaacTSampson/purrbuddy-labelled-imu-data", ["cat"]
    )
    b.meta.update(
        clock="source UTC t_ms retained, event offsets use nominal 104 Hz sample index",
        warnings=[
            "One animal. Session-only exploration. Batched timestamps and gaps prevent precise alignment."
        ],
    )
    for f in sorted(raw.glob("archi_*.parquet")):
        b.source(f)
        t = pq.read_table(f)
        record(
            b,
            "archi",
            f.stem,
            f.name,
            t,
            104,
            ["Ax", "Ay", "Az", "Gx", "Gy", "Gz"],
            label="Activity",
        )
    return b.finish()


def hapt(raw, out):
    b = movement(out, "hapt", "https://doi.org/10.24432/C54G7M", ["human"])
    f = raw / "hapt_raw_with_splits.zip"
    b.source(f)
    b.meta["split_rule"] = "UCI subject_id_train/test. Human auxiliary domain."
    with ZipFile(f) as z:
        members = {Path(n).name: n for n in z.namelist()}

        def values(k):
            return np.loadtxt(BytesIO(z.read(members[k])), dtype=int)

        split = {int(i): s for s in ["train", "test"] for i in values(f"subject_id_{s}.txt")}
        labels = values("labels.txt")
        classes = dict(
            l.split(maxsplit=1)
            for l in z.read(members["activity_labels.txt"]).decode().splitlines()
            if l.strip()
        )
        for name in sorted(members):
            m = re.fullmatch(r"acc_exp(\d+)_user(\d+).txt", name)
            if not m:
                continue
            exp, sid = m.groups()
            key = f"{sid}-{exp}"
            arr = np.column_stack(
                [
                    np.loadtxt(BytesIO(z.read(members[name.replace("acc", k)])))
                    for k in ("acc", "gyro")
                ]
            )
            axes = ["ax", "ay", "az", "gx", "gy", "gz"]
            t = pa.table(dict(zip(axes, arr.T)))
            record(b, sid, key, name, t, 50, axes, split=split[int(sid)])
            for idx, (e, s, c, lo, hi) in enumerate(labels, 1):
                if (e, s) == (int(exp), int(sid)):
                    b.event(
                        key,
                        sid,
                        key,
                        f"labels.txt:{idx}",
                        (lo - 1) / 50,
                        hi / 50,
                        "activity",
                        classes[str(c)],
                    )
    return b.finish()


def realworld(raw, out):
    b = movement(
        out,
        "realworld",
        "https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/",
        ["human"],
    )
    b.meta.update(
        coverage="accelerometer and gyroscope archives",
        clock="attr_time as recorded, nominal 50 Hz",
        warnings=["Human auxiliary domain. Each original stream is indexed independently."],
    )
    manifest = raw / "manifest.json"
    b.source(manifest)

    def members(z, prefix):
        for n in sorted(z.namelist()):
            if n.endswith(".csv"):
                yield prefix + n, z.read(n)
            if n.endswith(".zip"):
                with ZipFile(BytesIO(z.read(n))) as nested:
                    yield from members(nested, prefix + n + "#")

    for item in json.loads(manifest.read_text(encoding="utf-8"))["files"]:
        name = item["path"]
        path = inside(raw, name)
        b.source(path, name)
        if b.meta["inputs"][name] != item["sha256"]:
            raise ValueError(name)
        sid = name.split("/")[0]
        with ZipFile(path) as z:
            for key, content in members(z, name + "#"):
                t = csv.read_csv(BytesIO(content))
                axes = t.column_names[-3:]
                record(
                    b,
                    sid,
                    key,
                    key,
                    t,
                    50,
                    axes,
                    source_archive=name,
                    activity=path.stem.split("_")[1],
                )
    return b.finish()


def caprine(raw, out):
    from matio import load_from_mat

    b = movement(out, "caprine", "https://doi.org/10.17026/dans-zp6-fmna", ["goat", "sheep"])
    b.meta.update(
        terms_ref="CC0-1.0",
        rights_provenance="verified_primary",
        split_rule="G4/S2 held out, remaining animals train",
        warnings=["Use segment_ID boundaries even when timestamps are continuous."],
    )
    for path in sorted(raw.glob("*.mat")):
        sid = path.stem
        b.source(path)
        props = load_from_mat(str(path), raw_data=True)["tdata"].properties
        cols = {}
        for k, v in zip(props["varnames"].flat, props["data"].flat):
            arr = v.ravel()
            cols[k.item()] = [x.item() for x in arr] if arr.dtype.kind == "O" else arr
        t = pa.table(cols)
        record(
            b,
            sid,
            sid,
            path.name,
            t,
            200,
            ["ax", "ay", "az", "gx", "gy", "gz"],
            label="label",
            split="test" if sid in ("G4", "S2") else "train",
        )
    return b.finish()


def cattle(raw, out, *, japanese):
    """Archived neck accelerometry. Never mix these animals into the dog benchmark."""
    archive = raw / ("JapaneseBlackBeefData.zip" if japanese else "db-cow-walking.zip")
    b = movement(
        out,
        "japanese_black" if japanese else "holstein",
        "JapaneseBlackBeefData.zip#ReadMe.md"
        if japanese
        else "https://github.com/WASP-lab/db-cow-walking",
        ["cattle"],
    )
    b.source(archive)
    b.meta.update(
        clock="sample index from file start, source timestamps retained",
        signal_units="g" if japanese else "source values, units unverified",
        warnings=["Original timestamps may contain gaps. Check continuity before windowing."],
    )
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".csv"):
                continue
            key = Path(name).stem
            t = csv.read_csv(
                BytesIO(z.read(name)),
                convert_options=csv.ConvertOptions(
                    column_types={("TimeStamp_JST" if japanese else "Time"): pa.string()}
                ),
            )
            if japanese:
                record(b, key, key, name, t, 25, ["AccX", "AccY", "AccZ"], label="Label")
            else:
                _, behavior, sid, _, _ = key.split("_")
                record(b, sid, key, name, t, 10, t.column_names[1:])
                b.event(key, sid, key, name, 0, len(t) / 10, "behavior", behavior)
    return b.finish()
