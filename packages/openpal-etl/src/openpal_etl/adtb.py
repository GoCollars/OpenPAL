"""ADTB recording index with original timestamps, native signals and BR quality counts."""

import csv
import hashlib
import io
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.csv as pc
from openpal_core import Builder, signal_hash
from pyarrow import compute


def adtb(raw, out):
    b = Builder(
        out,
        "adtb",
        "https://doi.org/10.17632/5mzfpt455r.1",
        ["dog"],
        "CC-BY-4.0",
        "public",
        rights_provenance="verified_primary",
    )
    archive = raw / "ADTB_v1.zip"
    b.source(archive)
    b.meta.update(
        coverage="native CSV sensor streams and original auxiliary tables",
        clock="local device timestamp, zone unspecified",
        time_role="sampling",
        time_precision="source Timestamp column",
        warnings=[
            "Clock error bound unknown. Do not assume exact synchronization.",
            "General.BR retained as reported. BB_RR.BR and RtoR are separate signals.",
        ],
    )
    with ZipFile(archive) as z:
        dogs = next(k for k in z.namelist() if k.endswith("Dogs.csv"))
        ids = {
            r["Code"]
            for r in csv.DictReader(z.read(dogs).decode("utf-8-sig", errors="replace").splitlines())
        }
        for member in sorted(z.namelist()):
            path = Path(member)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Invalid archive member")
            if member.endswith("/"):
                continue
            if path.name == "readme.md" or "Other" in path.parts:
                dest = out / "assets/raw/other" / path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(member))
                continue
            _, sensor, date, dog, file = path.parts
            code = re.search(r"_DC(\d+)", file)
            if dog not in ids or not code:
                raise ValueError(member)
            visit = f"{dog}:{date}:DC{code[1]}"
            b.subject(dog, "Data Collection-Dogs.csv:Code=" + dog)
            b.session(
                visit,
                dog,
                member,
                session_start_utc=date,
                recording_date=date,
                clock="wall time",
                max_error_ms=None,
            )
            values = z.read(member)
            sha = hashlib.sha256(values).hexdigest()
            uri = f"assets/raw/{sensor}/{sha}.csv"
            dest = out / uri
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(values)
            kind = file.split("_", 2)[-1].split("_DC")[0]
            lines = values.splitlines()
            first = lines[1].split(b",")[0].decode(errors="replace") if len(lines) > 1 else None
            last = lines[-1].split(b",")[0].decode(errors="replace") if first else None
            br_count = br_missing = None
            if sensor == "Bioharness" and kind == "General" and first:
                rr = list(csv.DictReader(io.StringIO(values.decode("utf-8-sig"))))
                br_count = sum(bool(r.get("BR", "").strip()) for r in rr)
                br_missing = len(rr) - br_count
            h = None
            if sensor == "Actigraph" and first:
                table = pc.read_csv(io.BytesIO(values))
                cols = [col for col in table.column_names if col != "Timestamp"]
                payload = b"".join(
                    compute.cast(table[col], "float64")
                    .to_numpy()
                    .astype("<f8", copy=False)
                    .tobytes()
                    for col in cols
                )
                h = signal_hash("imu", 100, len(cols), "float64", payload, axes=cols)
            elif sensor in ("Bioharness", "Polar") and first:
                reader = csv.reader(
                    io.StringIO(values.decode("utf-8-sig", errors="replace"), newline="")
                )
                header = next(reader, [])
                cols = [c for c in header if c != "Timestamp"]
                keep_idx = [i for i, c in enumerate(header) if c != "Timestamp"]
                rows_parsed = []
                for row_vals in reader:
                    if not row_vals:
                        continue
                    parsed = []
                    for i in keep_idx:
                        v = row_vals[i].strip() if i < len(row_vals) else ""
                        try:
                            parsed.append(float(v) if v else float("nan"))
                        except ValueError:
                            parsed.append(float("nan"))
                    rows_parsed.append(parsed)
                if rows_parsed and cols:
                    arr = np.asarray(rows_parsed, dtype="<f8")
                    payload = b"".join(arr[:, j].tobytes() for j in range(arr.shape[1]))
                    h = signal_hash("physiology", None, len(cols), "float64", payload, axes=cols)
            key = f"{sensor}/{date}/{dog}/{file}"
            b.add(
                "assets",
                key,
                member,
                asset_id=key,
                subject_id=dog,
                session_id=visit,
                uri=uri,
                sha256=sha,
                signal_sha256=h,
                modality="imu" if sensor == "Actigraph" else "physiology",
                sample_rate=100 if sensor == "Actigraph" else None,
                device=sensor,
                stream=kind,
                start_raw=first,
                end_raw=last,
                frames=max(len(lines) - 1, 0),
                br_present=br_count,
                br_blank=br_missing,
            )
    return b.finish()
