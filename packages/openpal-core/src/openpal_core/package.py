"""The manifest is the only entry point. All indexed files live inside the package."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "0.1.0"
TABLES = {
    "entities": "data/entities.parquet",
    "sessions": "data/sessions.parquet",
    "events": "data/events/part-0.parquet",
    "reports": "data/reports.parquet",
    "assets": "assets/index.parquet",
    "codes": "metadata/codes.parquet",
    "splits": "metadata/splits.parquet",
}
GRAIN = {
    "entities": "one confirmed subject",
    "sessions": "one recording session",
    "events": "one source annotation interval",
    "reports": "one source observation or record",
    "assets": "one native signal or file",
    "codes": "one label meaning",
    "splits": "one subject assignment",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def inside(root, relative):
    p = (root / relative).resolve()
    if Path(relative).is_absolute() or not p.is_relative_to(root.resolve()):
        raise ValueError(f"Path outside package: {relative}")
    return p


def signals(namespace, assets, assignments):
    splits = {x["subject_id"]: x["split"] for x in assignments}
    for a in assets:
        yield {
            **a,
            "id": namespace + "/" + a["asset_id"],
            "split": splits.get(a.get("subject_id"), a.get("source_split")),
            "labels": json.loads(a.get("labels_json") or "{}"),
        }


def duplicates(rows):
    groups = defaultdict(list)
    for row in rows:
        for field in ("sha256", "signal_sha256", "parent_recording"):
            value = row.get(field)
            if value:
                groups[field, value].append(row)
    for (kind, value), items in sorted(groups.items()):
        if len(items) < 2:
            continue
        splits = {x["split"] for x in items if x.get("split")}
        labels = defaultdict(set)
        for x in items:
            for k, v in x.get("labels", {}).items():
                labels[k].add(v)
        yield {
            "kind": kind,
            "value": value,
            "records": [x["id"] for x in items],
            "across_splits": len(splits) > 1,
            "conflicts": []
            if kind == "parent_recording"
            else sorted(k for k, v in labels.items() if len(v) > 1),
        }


class Package:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.manifest = json.loads(
            inside(self.root, "metadata/manifest.json").read_text(encoding="utf-8")
        )
        if self.manifest["protocol_version"] != VERSION:
            raise ValueError("Unsupported protocol version")

    @classmethod
    def open(cls, path):
        return cls(path)

    def table(self, name):
        return pq.ParquetFile(inside(self.root, TABLES[name])).read()

    def rows(self, name):
        return self.table(name).to_pylist() if name in self.manifest["tables"] else []

    def info(self):
        return {
            **{
                k: self.manifest[k]
                for k in (
                    "source_namespace",
                    "release_id",
                    "protocol_version",
                    "terms_ref",
                    "coverage",
                    "species_scope",
                    "access",
                )
            },
            "asset_bytes": sum(
                inside(self.root, p).stat().st_size
                for p in self.manifest["files"]
                if p.startswith("assets/raw/")
            ),
            "rows": {k: v["rows"] for k, v in self.manifest["tables"].items()},
        }

    def validate(self, task=None):
        from .validation import validate

        return validate(self, task)

    def signals(self):
        return signals(self.manifest["source_namespace"], self.rows("assets"), self.rows("splits"))


class Builder:
    def __init__(self, root, name, source, species, terms="unknown", access="unknown"):
        self.root = Path(root)
        if self.root.exists() and any(self.root.iterdir()):
            raise FileExistsError(self.root)
        for d in ("data", "assets", "metadata"):
            (self.root / d).mkdir(exist_ok=True, parents=True)
        self.meta = {
            "protocol_version": VERSION,
            "source_namespace": name,
            "source_ref": source,
            "species_scope": species,
            "terms_ref": terms,
            "access": access,
            "coverage": "native",
            "warnings": [],
            "tables": {},
            "inputs": {},
            "files": {},
        }
        self.data = defaultdict(list)
        self.subjects = {}
        self.sessions = {}
        self.codes = set()

    def source(self, path, key=None):
        self.meta["inputs"][key or path.name] = digest(path)

    def add(self, table, key, locator, **values):
        self.data[table].append(dict(record_id=str(key), source_locator=locator, **values))

    def subject(self, sid, locator, split=None, **attrs):
        if not isinstance(sid, str) or not sid:
            raise ValueError("Expected string subject ID")
        if sid in self.subjects:
            if self.subjects[sid] != split:
                raise ValueError("Inconsistent subject split")
            return
        self.subjects[sid] = split
        self.add(
            "entities",
            sid,
            locator,
            subject_id=sid,
            animal_ref=self.meta["source_namespace"] + ":" + sid,
            link_status="confirmed",
            link_method="direct_id",
            evidence_ref=locator,
            **attrs,
        )
        if split:
            self.add("splits", sid, "manifest:split_rule", subject_id=sid, split=split)

    def session(self, key, sid, locator, **extra):
        if key in self.sessions:
            if self.sessions[key] != sid:
                raise ValueError("Inconsistent session subject")
            return
        self.sessions[key] = sid
        self.add("sessions", key, locator, session_id=key, subject_id=sid, **extra)

    def event(self, asset, sid, session, locator, start, end, field, label, **extra):
        code = field + "/" + label
        if code not in self.codes:
            self.codes.add(code)
            self.add("codes", code, locator, code=code, field=field, raw_label=label)
        key = str(len(self.data["events"]))
        self.add(
            "events",
            key,
            locator,
            event_id=key,
            source_id=self.meta["source_namespace"],
            source_record_id=locator,
            subject_id=sid,
            session_id=session,
            asset_ref=asset,
            start_offset=float(start),
            end_offset=float(end),
            code=code,
            **extra,
        )

    def finish(self):
        for name, rows in self.data.items():
            if not rows:
                continue
            path = self.root / TABLES[name]
            path.parent.mkdir(parents=True, exist_ok=True)
            if any(r.keys() != rows[0].keys() for r in rows):
                raise ValueError(f"Inconsistent columns in {name}")
            table = pa.Table.from_pylist(rows)
            pq.write_table(table, path, compression="zstd")
            self.meta["tables"][name] = {
                "table_id": name,
                "grain": GRAIN[name],
                "rows": len(rows),
                "field_dictionary": {
                    f.name: str(f.type) for f in pq.ParquetFile(path).schema_arrow
                },
            }
        directory = self.root / "metadata"
        directory.mkdir(exist_ok=True)
        records = signals(self.meta["source_namespace"], self.data["assets"], self.data["splits"])
        (directory / "duplicates.json").write_text(
            json.dumps(list(duplicates(records)), indent=2), encoding="utf-8", newline="\n"
        )
        self.meta["files"] = {
            p.relative_to(self.root).as_posix(): digest(p)
            for p in sorted(self.root.rglob("*"))
            if p.is_file()
        }
        self.meta["release_id"] = fingerprint(self.meta)
        (directory / "manifest.json").write_text(
            json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
        )
        return Package(self.root)
