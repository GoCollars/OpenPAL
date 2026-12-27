"""Standalone three-corpus canine audio comparison script without OpenPAL.

Reads raw archives directly to parse manifests, splits, and licences, compute
file and decoded-signal hashes, and identify duplicate groups, cross-corpus
overlaps, split overlaps, differing labels, and differing commercial statuses.
"""

import csv
import hashlib
import io
import json
import re
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

ALLOW_SPDX = {
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "BSD-3-Clause-Clear",
}
NC_RE = re.compile(r"(^|[^A-Za-z0-9])(NC|BY-NC|non-commercial)([^A-Za-z0-9]|$)", re.IGNORECASE)


def classify_license(raw_text, provenance="declared_only"):
    token = raw_text.strip().split()[0] if isinstance(raw_text, str) and raw_text.strip() else ""
    if token in ALLOW_SPDX:
        return "PASS" if provenance == "verified_primary" else "WARNING"
    if isinstance(raw_text, str) and NC_RE.search(raw_text):
        return "RESTRICTED"
    return "UNKNOWN"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def iter_wavs(archive):
    with ZipFile(archive) as z:
        for info in sorted(z.infolist(), key=lambda x: x.filename):
            p = Path(info.filename)
            if p.suffix.lower() == ".wav" and "__MACOSX" not in p.parts:
                yield p, z.read(info)


def hash_wav(data):
    with wave.open(io.BytesIO(data), "rb") as w:
        rate, frames, width, ch = (
            w.getframerate(),
            w.getnframes(),
            w.getsampwidth(),
            w.getnchannels(),
        )
        pcm = w.readframes(frames)
    if not frames or len(pcm) != width * ch * frames:
        raise ValueError("Truncated WAV")
    file_sha = hashlib.sha256(data).hexdigest()
    hdr = f"openpal-signal-v1|audio|{float(rate):.12g}|{ch}|pcm_s{width * 8}le|\0".encode()
    sig_sha = hashlib.sha256(hdr + pcm).hexdigest()
    return file_sha, sig_sha


def load_barkopedia(root):
    lic = classify_license(json.loads((root / "manifest.json").read_text())["license"])
    rows = []
    for folder, csv_name in (
        ("train", "train_label.csv"),
        ("validation", "valid_labels.csv"),
        ("test", None),
    ):
        labels = {}
        if csv_name:
            for r in read_csv(root / folder / csv_name):
                labels[r["audio_id"]] = {
                    "activity": r["activity"],
                    "environment": r["environement"],
                }
        for zpath in sorted((root / folder).glob("*.zip")):
            for name, data in iter_wavs(zpath):
                fsha, ssha = hash_wav(data)
                rows.append(
                    {
                        "id": f"barkopedia/{folder}/{name.stem}",
                        "corpus": "barkopedia",
                        "split": folder,
                        "labels": labels.pop(name.stem) if csv_name else {},
                        "sha256": fsha,
                        "signal_sha256": ssha,
                    }
                )
    return lic, rows


def load_dogspeak(root):
    lic = classify_license(json.loads((root / "manifest.json").read_text())["license"])
    meta = {r["filename"]: r for r in read_csv(root / "metadata.csv")}
    rows = []
    for zpath in (
        root / "chihuahua.zip",
        root / "german_shepherd.zip",
        root / "recovered" / "husky_partial.zip",
    ):
        for name, data in iter_wavs(zpath):
            r = meta.pop(name.name)
            if r["dog_id"] != name.parent.name:
                raise ValueError(name)
            fsha, ssha = hash_wav(data)
            rows.append(
                {
                    "id": f"dogspeak/{name.stem}",
                    "corpus": "dogspeak",
                    "split": None,
                    "labels": {},
                    "sha256": fsha,
                    "signal_sha256": ssha,
                }
            )
    return lic, rows


def load_emotional_canines(root):
    lic = classify_license(json.loads((root / "manifest.json").read_text())["license"])
    rows = []
    for breed in ("husky", "shiba"):
        labels = {}
        for part in ("train", "test"):
            for r in read_csv(root / f"{breed}_{part}_labels.csv"):
                labels[r.pop("audio_id")] = r
        for name, data in iter_wavs(root / f"{breed}.zip"):
            fsha, ssha = hash_wav(data)
            rows.append(
                {
                    "id": f"emotional_canines/{name.stem}",
                    "corpus": "emotional_canines",
                    "split": name.parent.name,
                    "labels": labels.pop(name.stem),
                    "sha256": fsha,
                    "signal_sha256": ssha,
                }
            )
    return lic, rows


def compare(raw_root):
    root = Path(raw_root)
    licenses, records = {}, []
    for name, loader, subdir in (
        ("barkopedia", load_barkopedia, "barkopedia_dog_act_env"),
        ("dogspeak", load_dogspeak, "dogspeak"),
        ("emotional_canines", load_emotional_canines, "emotional_canines"),
    ):
        licenses[name], rows = loader(root / subdir)
        records.extend(rows)
    grouped = defaultdict(list)
    for rec in records:
        grouped["sha256", rec["sha256"]].append(rec)
        grouped["signal_sha256", rec["signal_sha256"]].append(rec)
    groups, lic_conflicts = [], []
    for (kind, val), items in sorted(grouped.items()):
        if len(items) < 2:
            continue
        splits = {x["split"] for x in items if x["split"]}
        lbls = defaultdict(set)
        for x in items:
            for k, v in x["labels"].items():
                lbls[k].add(v)
        conflicts = sorted(k for k, v in lbls.items() if len(v) > 1)
        corpora = sorted({x["corpus"] for x in items})
        g = {
            "kind": kind,
            "value": val,
            "records": [x["id"] for x in items],
            "across_splits": len(splits) > 1,
            "conflicts": conflicts,
            "corpora": corpora,
        }
        groups.append(g)
        if len({licenses[c] for c in corpora}) > 1:
            lic_conflicts.append(g)
    sha_groups = [g for g in groups if g["kind"] == "sha256"]
    sig_groups = [g for g in groups if g["kind"] == "signal_sha256"]
    cross_sha = [g for g in sha_groups if len(g["corpora"]) > 1]
    cross_sig = [g for g in sig_groups if len(g["corpora"]) > 1]
    lic_sha = [g for g in lic_conflicts if g["kind"] == "sha256"]
    lic_sig = [g for g in lic_conflicts if g["kind"] == "signal_sha256"]
    return {
        "total_clips": len(records),
        "clips_per_corpus": dict(sorted(Counter(r["corpus"] for r in records).items())),
        "licenses": dict(sorted(licenses.items())),
        "total_groups": {"sha256": len(sha_groups), "signal_sha256": len(sig_groups)},
        "cross_corpus_groups": {"sha256": len(cross_sha), "signal_sha256": len(cross_sig)},
        "cross_corpus_pairs_sha256": dict(
            sorted(Counter("+".join(g["corpora"]) for g in cross_sha).items())
        ),
        "cross_split_groups": {
            "sha256": sum(g["across_splits"] for g in sha_groups),
            "signal_sha256": sum(g["across_splits"] for g in sig_groups),
        },
        "label_conflict_groups": {
            "sha256": sum(bool(g["conflicts"]) for g in sha_groups),
            "signal_sha256": sum(bool(g["conflicts"]) for g in sig_groups),
        },
        "license_conflict_groups": {"sha256": len(lic_sha), "signal_sha256": len(lic_sig)},
        "cross_corpus_sha256_hashes": sorted(g["value"] for g in cross_sha),
        "license_conflict_sha256_hashes": sorted(g["value"] for g in lic_sha),
    }


print(json.dumps(compare(sys.argv[1]), sort_keys=True))
