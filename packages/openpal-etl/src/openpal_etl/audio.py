"""Source-specific annotation mapping. Preserve original WAV bytes and all labels."""

import csv
import hashlib
import io
import json
import wave
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from openpal_core import Builder, signal_hash


def tables(path, sep=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))


def tracks(b, archive):
    b.source(
        archive,
        "/".join(archive.parts[-2:])
        if b.meta["source_namespace"] == "barkopedia"
        else archive.name,
    )
    with ZipFile(archive) as z:
        for f in sorted(z.infolist(), key=lambda f: f.filename):
            name = Path(f.filename)
            if name.suffix.lower() == ".wav" and "__MACOSX" not in name.parts:
                yield name, z.read(f), archive.name + "#" + f.filename


def clip(b, key, loc, data, sid=None, session=None, labels=None, split=None, **extra):
    with wave.open(io.BytesIO(data), "rb") as w:
        rate, frames, width, ch = (
            w.getframerate(),
            w.getnframes(),
            w.getsampwidth(),
            w.getnchannels(),
        )
        pcm = w.readframes(frames)
    if not frames or len(pcm) != width * ch * frames:
        raise ValueError(f"Truncated WAV {loc}")
    sha = hashlib.sha256(data).hexdigest()
    uri = f"assets/raw/{sha[:2]}/{sha}.wav"
    dest = b.root / uri
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.write_bytes(data)
    labels = labels or {}
    b.add(
        "assets",
        key,
        loc,
        asset_id=key,
        session_id=session,
        subject_id=sid,
        modality="audio",
        sample_rate=rate,
        channels=ch,
        sample_width=width,
        frames=frames,
        uri=uri,
        sha256=sha,
        signal_sha256=signal_hash("audio", rate, ch, f"pcm_s{width * 8}le", pcm),
        source_split=split,
        labels_json=json.dumps(labels, sort_keys=True),
        **extra,
    )
    for field, value in labels.items():
        b.event(key, sid, session, loc, 0, frames / rate, field, value)
    return frames / rate


def audio(out, name, ref, terms, species="dog"):
    b = Builder(out, name, ref, [species], terms, "public")
    b.meta.update(
        clock="start of each WAV",
        time_role="annotation",
        offset_unit="seconds",
        time_precision="source timestamps or sample boundaries",
    )
    return b


def catmeows(raw, out, *, split_file=None):
    b = audio(out, "catmeows", "https://zenodo.org/records/4008297", "CC-BY-NC-4.0", "cat")
    contexts = {"B": "brushing", "F": "waiting for food", "I": "isolation"}
    owners = defaultdict(set)
    splits = {}
    if split_file:
        b.source(split_file, "split_rule")
        splits = json.loads(split_file.read_text(encoding="utf-8"))["splits"]
        count = sum(map(len, splits.values()))
        splits = {str(k): s for s, v in splits.items() for k in v}
        if len(splits) != count:
            raise ValueError("Overlapping cats")
        # Historical v0.1.0 metadata is hashed into the CatMeows release ID.
        b.meta["split_rule"] = "supplied OPAL roster, not provided by the original authors"
    for name, data, loc in tracks(b, raw / "dataset.zip"):
        c, sid, breed, sex, owner, seq = name.stem.split("_")
        owners[sid].add(owner)
        b.subject(sid, loc, splits.get(sid), breed=breed, sex=sex)
        key = f"{sid}-{seq[0]}"
        b.session(key, sid, loc, source_session=seq[0])
        if seq[0] not in "123":
            b.meta["warnings"].append(f"Undocumented session: {loc}")
        clip(
            b,
            name.stem,
            loc,
            data,
            sid,
            key,
            {"context": contexts[c]},
            owner_code=owner,
            raw_context=c,
        )
    for sid, values in owners.items():
        if len(values) > 1:
            b.meta["warnings"].append(f"Multiple owner codes: {sid}")
    if split_file and set(splits) != set(b.subjects):
        raise ValueError("Invalid cat roster")
    b.meta["coverage"] = "main dataset.zip, extras kept separate"
    return b.finish()


def emotional_canines(raw, out):
    b = audio(
        out,
        "emotional_canines",
        "https://github.com/tmdang1101/EmotionalCanines",
        "CC-BY-NC-SA-4.0",
    )
    for breed in ("husky", "shiba"):
        labels = {}
        for part in ("train", "test"):
            f = raw / f"{breed}_{part}_labels.csv"
            b.source(f)
            for row in tables(f):
                key = row.pop("audio_id")
                if key in labels:
                    raise ValueError(key)
                labels[key] = row
        for name, data, loc in tracks(b, raw / f"{breed}.zip"):
            clip(
                b,
                name.stem,
                loc,
                data,
                labels=labels.pop(name.stem),
                split=name.parent.name,
                breed=breed,
            )
        if labels:
            raise ValueError("Missing recordings")
    b.meta["warnings"].append("Individual dog and source video IDs unavailable")
    return b.finish()


def barkopedia(raw, out):
    b = audio(
        out,
        "barkopedia",
        "https://huggingface.co/datasets/ArlingtonCL2/Barkopedia_Dog_Act_Env",
        "MIT",
    )
    for folder, csv_name in (
        ("train", "train_label.csv"),
        ("validation", "valid_labels.csv"),
        ("test", None),
    ):
        labels = {}
        if csv_name:
            f = raw / folder / csv_name
            b.source(f)
            for r in tables(f):
                labels[r["audio_id"]] = {
                    "activity": r["activity"],
                    "environment": r["environement"],
                }
        for f in sorted((raw / folder).glob("*.zip")):
            for name, data, loc in tracks(b, f):
                label = labels.pop(name.stem) if csv_name else {}
                clip(b, folder + "/" + name.stem, loc, data, labels=label, split=folder)
        if labels:
            raise ValueError("Unmatched Barkopedia labels")
    b.meta["warnings"].append(
        "Source IDs repeat across splits. Test labels and dog IDs unavailable."
    )
    return b.finish()


def dogspeak(raw, out):
    b = audio(
        out,
        "dogspeak",
        "https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset",
        "CC-BY-NC-SA-4.0",
    )
    b.source(raw / "metadata.csv")
    labels = {r["filename"]: r for r in tables(raw / "metadata.csv")}
    for f in sorted(raw.glob("*.zip")):
        for name, data, loc in tracks(b, f):
            r = labels.pop(name.name)
            sid = r["dog_id"]
            if sid != name.parent.name:
                raise ValueError(loc)
            b.subject(sid, loc, breed=r["breed"], sex=r["sex"])
            clip(b, name.stem, loc, data, sid)
    for key, r in labels.items():
        b.add("reports", key, "metadata.csv:" + key, **r)
    b.meta.update(coverage="partial" if labels else "native", missing_audio=len(labels))
    if (raw / "husky_partial.zip").exists():
        b.meta["warnings"].append(
            "Partial Husky clips matched by filename and dog ID. No complete upstream archive checksum."
        )
    b.meta["warnings"].append("No source video identifier")
    return b.finish()


def play_pant(raw, out):
    b = audio(
        out,
        "dog_play_pant",
        "https://zenodo.org/records/18972388",
        "conflict: CC-BY-4.0 / CC-BY-NC-4.0",
    )
    b.meta.update(
        coverage="edited sessions, both annotation layers",
        warnings=["Terms conflict between README and source page"],
    )
    f = raw / "05 Metadata.csv"
    b.source(f)
    records = {r["Audio_file"]: r for r in tables(f, ";")}
    archive = next(raw.glob("04*.zip"))
    b.source(archive)
    with ZipFile(archive) as z:
        names = {Path(f).name: f for f in z.namelist() if "__MACOSX" not in f}
        for name, data, loc in tracks(b, next(raw.glob("03*.zip"))):
            r = records.pop(name.name)
            sid, key = r["ID_dog"], name.stem
            b.subject(sid, loc, breed=r["Dog_breed"], sex=r["Dog_sex"])
            b.session(
                key,
                sid,
                loc,
                session_start_utc=r["Recording_date"],
                date=r["Recording_date"],
                microphone=r["Microphone"],
                context=r["Context"],
            )
            clip(b, key, loc, data, sid, key)
            for suffix, layer in [(".Table", "expert"), (".Table.1.selections.txt", "initial")]:
                path = names[key + suffix]
                content = z.read(path).decode("utf-8-sig").splitlines()
                for line, row in enumerate(csv.DictReader(content, delimiter="\t"), 2):
                    if layer == "expert":
                        start, end, label, tier = row["tmin"], row["tmax"], row["text"], row["tier"]
                    else:
                        start, end, label, tier = (
                            row["Begin Time (s)"],
                            row["End Time (s)"],
                            row["Annotation"],
                            "raven",
                        )
                    b.event(key, sid, key, f"{path}:{line}", start, end, tier, label, layer=layer)
    if records:
        raise ValueError("Missing play session")
    return b.finish()


def cat_extras(raw, out):
    b = audio(out, "catmeows_extras", "https://zenodo.org/records/4008297", "CC-BY-NC-4.0", "cat")
    b.meta.update(
        coverage="other vocalizations and sequences only",
        warnings=["May overlap the main corpus. Exclude from independent evaluation."],
    )
    for name, data, loc in tracks(b, raw / "extras.zip"):
        clip(b, str(name), loc, data, collection=name.parent.name)
    return b.finish()


def fsd50k(raw, out):
    """Read complete split ZIP sets only. Retain every ground truth row."""
    import subprocess
    from tempfile import TemporaryDirectory

    b = audio(
        out, "fsd50k", "https://zenodo.org/records/4060432", "per clip in reports.license", "mixed"
    )
    truth = raw / "FSD50K.ground_truth.zip"
    meta = raw / "FSD50K.metadata.zip"
    b.source(truth)
    b.source(meta)
    missing = 0
    for part, n in (("eval", 1), ("dev", 5)):
        with ZipFile(truth) as z, ZipFile(meta) as m:
            rows = list(
                csv.DictReader(z.read(f"FSD50K.ground_truth/{part}.csv").decode().splitlines())
            )
            info = json.loads(m.read(f"FSD50K.metadata/{part}_clips_info_FSD50K.json"))
        index = {r["fname"]: r for r in rows}
        base = raw / f"FSD50K.{part}_audio"
        chunks = [Path(f"{base}.z{i:02}") for i in range(1, n + 1)] + [Path(f"{base}.zip")]
        complete = all(f.is_file() for f in chunks)
        for row in rows:
            key = row["fname"]
            b.add(
                "reports",
                key,
                f"{part}.csv:{key}",
                source_split=row.get("split", part),
                labels=row["labels"],
                mids=row["mids"],
                license=info[key]["license"],
                asset_ref=key if complete else None,
            )
        if not complete:
            missing += len(rows)
            continue
        for f in chunks:
            b.source(f)
        with TemporaryDirectory(dir=out.parent) as tmp:
            merged = Path(tmp) / "merged.zip"
            for f in chunks:
                (Path(tmp) / f.name).symlink_to(f.resolve())
            subprocess.run(
                ["zip", "-q", "-s", "0", chunks[-1].name, "--out", merged.name],
                cwd=tmp,
                check=True,
                stdin=subprocess.DEVNULL,
            )
            with ZipFile(merged) as z:
                for name in sorted(z.namelist()):
                    if not name.lower().endswith(".wav"):
                        continue
                    key = Path(name).stem
                    row = index.pop(key)
                    clip(
                        b,
                        key,
                        chunks[-1].name + "#" + name,
                        z.read(name),
                        split=row.get("split", part),
                    )
        if index:
            raise ValueError("Missing FSD50K audio")
    b.meta.update(
        coverage="partial" if missing else "native",
        missing_audio=missing,
        warnings=[
            "Multi-label environmental recordings. No animal identifiers. Check each recording's terms."
        ],
    )
    return b.finish()
