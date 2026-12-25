"""Stream DogMove without introducing task-specific windows or changing sensor axes."""

import csv as text_csv
import itertools
import json
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from openpal_core import Builder, digest, signal_hash
from pyarrow import csv


def dogmove(raw, out, *, split_file):
    b = Builder(
        out,
        "dogmove",
        "https://doi.org/10.1016/j.dib.2022.107822",
        ["dog"],
        terms="CC-BY-4.0",
        access="public",
        rights_provenance="verified_primary",
    )
    archive = raw / "DogMoveData_csv_format.zip"
    b.source(archive)

    info = raw / "DogInfo.csv"
    b.source(info)
    with info.open(encoding="utf-8-sig", newline="") as f:
        dogs = {r["DogID"]: r for r in text_csv.DictReader(f)}
    b.meta["subject_fields"] = "DogInfo.csv as source strings, original codes preserved"
    b.source(split_file, "split_rule")
    assignment = json.loads(split_file.read_text(encoding="utf-8"))["splits"]
    splits = {str(s): ("val" if k == "validation" else k) for k, v in assignment.items() for s in v}
    if len(splits) != sum(map(len, assignment.values())):
        raise ValueError("Overlapping dogs")
    b.meta.update(
        split_rule="supplied canonical dog roster",
        clock="seconds from test start",
        time_precision="0.01 s",
        time_role="sampling",
        offset_unit="seconds",
        signal_units="source values unchanged, no inferred conversion",
        timestamp_breaks=0,
    )
    (out / "assets/raw").mkdir(parents=True)
    row = 0

    def flush(parts):
        nonlocal row
        t = pa.Table.from_batches(parts).combine_chunks()
        dog, test = [t[k][0].as_py() for k in ("DogID", "TestNum")]
        if not dog.isdecimal() or not test.isdecimal():
            raise ValueError("Expected numeric DogMove identifiers")
        session = f"{dog}-{test}"
        if session in b.sessions:
            raise ValueError("Discontinuous session")
        loc = f"DogMoveData.csv:rows={row + 1}-{row + len(t)}"
        b.subject(dog, "DogInfo.csv:DogID=" + dog, splits[dog], **dogs[dog])
        raw_age = (dogs[dog].get("Age months") or "").strip()
        try:
            age_days = round(float(raw_age) * 30.4375, 1) if raw_age else None
        except ValueError:
            age_days = None
        b.session(
            session,
            dog,
            loc,
            relative_day=float(int(test) - 1),
            animal_age_days=age_days,
            test=test,
            clock="t_sec",
        )
        uri = f"assets/raw/{session}.parquet"
        pq.write_table(t, out / uri, compression="zstd")
        times = t["t_sec"].to_numpy()
        gaps = ~np.isclose(np.diff(times), 0.01, rtol=0, atol=1e-5)
        b.meta["timestamp_breaks"] += int(gaps.sum())
        if gaps.any():
            raise ValueError(f"Check discontinuities in {session}")

        axes = list(t.column_names[3:15])
        payload = b"".join(t[k].to_numpy().astype("<f8", copy=False).tobytes() for k in axes)
        b.add(
            "assets",
            session,
            loc,
            asset_id=session,
            subject_id=dog,
            session_id=session,
            uri=uri,
            modality="imu",
            sample_rate=100,
            frames=len(t),
            sha256=digest(out / uri),
            signal_sha256=signal_hash("imu", 100, len(axes), "float64", payload, axes=axes),
            axes=axes,
        )
        for field in ["Task", "Behavior_1", "Behavior_2", "Behavior_3", "PointEvent"]:
            enc = t[field].chunk(0).dictionary_encode()
            labels = enc.indices.to_numpy()
            cuts = np.r_[0, np.where(labels[:-1] != labels[1:])[0] + 1, len(labels)]
            for lo, hi in itertools.pairwise(cuts):
                label = enc.dictionary[int(labels[lo])].as_py()
                if label == "<undefined>":
                    continue
                b.event(
                    session,
                    dog,
                    session,
                    f"DogMoveData.csv:{row + lo + 1}-{row + hi}:{field}",
                    lo / 100,
                    hi / 100,
                    field,
                    label,
                )
        row += len(t)

    with ZipFile(archive) as z, z.open("DogMoveData.csv") as stream:
        options = csv.ConvertOptions(column_types={"DogID": pa.string(), "TestNum": pa.string()})
        reader = csv.open_csv(stream, convert_options=options)
        parts = []
        last = None
        for batch in reader:
            pair = [batch[k].to_numpy(zero_copy_only=False) for k in ("DogID", "TestNum")]
            changes = (pair[0][1:] != pair[0][:-1]) | (pair[1][1:] != pair[1][:-1])
            edges = np.r_[0, np.where(changes)[0] + 1, len(batch)]
            for lo, hi in itertools.pairwise(edges):
                key = tuple(col[lo] for col in pair)
                if parts and key != last:
                    flush(parts)
                    parts = []
                parts.append(batch.slice(int(lo), int(hi - lo)))
                last = key
        if parts:
            flush(parts)
    if set(b.subjects) != set(splits):
        raise ValueError("Subject roster mismatch")
    b.meta["source_rows"] = row
    return b.finish()
