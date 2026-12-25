"""The manifest is the only entry point. All indexed files live inside the package."""

import hashlib
import json
import math
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "0.1.1"
SUPPORTED_VERSIONS = ("0.1.0", "0.1.1")
LINK_STATUSES = ("confirmed", "inferred", "candidate")
ANNOTATION_SOURCES = ("human", "model", "unknown")
RIGHTS_PROVENANCE_VALUES = ("verified_primary", "declared_only", "unknown")
_UNSET = object()
_OPTIONAL_COLUMNS = {
    "sessions": ("tz_offset_min",),
    "events": ("event_time_utc", "tz_offset_min", "numeric_value", "unit", "annotation_source"),
}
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
    "entities": "one linked subject",
    "sessions": "one recording session or visit",
    "events": "one waveform interval or sparse clinical event",
    "reports": "one source observation or record",
    "assets": "one native signal or file",
    "codes": "one label meaning",
    "splits": "one subject assignment",
}


class ValidationError(ValueError):
    """Structured package or task validation error."""

    def __init__(self, code, message):
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def default_rights_provenance(terms_ref):
    """Default rights provenance when a package declares terms without independent audit."""
    if isinstance(terms_ref, str) and terms_ref.strip() and terms_ref.strip().lower() != "unknown":
        return "declared_only"
    return "unknown"


def _check_iso_temporal(value, label):
    if value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ValidationError("INVALID_TIMESTAMP", f"Expected ISO-8601 string for {label}")
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        if len(raw) == 10:
            date.fromisoformat(raw)
        else:
            datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValidationError("INVALID_TIMESTAMP", f"Invalid ISO-8601 {label}: {value}") from exc


def _check_tz_offset(value, label):
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or not -720 <= value <= 840:
        raise ValidationError(
            "INVALID_TZ_OFFSET",
            f"Expected integer tz_offset_min in [-720, 840] for {label}, got {value!r}",
        )


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(data):
    """Deterministic SHA-256 over compact UTF-8 sorted-key JSON.

    Uses ``json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    allow_nan=False)`` encoded as UTF-8. This is deterministic under Python's JSON serializer
    rather than a full RFC 8785 (JCS) canonicalizer (e.g. IEEE-754 number formatting follows
    Python's ``json`` module).
    """
    payload = json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def signal_hash(modality, sample_rate, channels, dtype, payload_bytes, *, axes=None):
    """Domain-separated SHA-256 over decoded signal samples plus physical framing metadata.

    Header prefix (UTF-8, NUL-terminated):
        ``openpal-signal-v1|{modality}|{rate}|{ch}|{dtype}|{axes}\\0``
    where ``rate`` is ``"null"`` or ``f"{float(sample_rate):.12g}"`` and ``axes`` is the
    comma-joined axis order (empty string when omitted).

    Canonical payload byte layout:
        - ``pcm_s16le``: little-endian signed 16-bit PCM, interleaved frames×channels.
        - ``float64``: little-endian IEEE-754 float64, C-contiguous frames×channels.
    """
    rate_str = "null" if sample_rate is None else f"{float(sample_rate):.12g}"
    axes_str = ",".join(axes) if axes else ""
    header = f"openpal-signal-v1|{modality}|{rate_str}|{channels}|{dtype}|{axes_str}\0".encode()
    h = hashlib.sha256()
    h.update(header)
    h.update(payload_bytes)
    return h.hexdigest()


def inside(root, relative):
    p = (root / relative).resolve()
    if Path(relative).is_absolute() or not p.is_relative_to(root.resolve()):
        raise ValidationError("PATH_ESCAPE", f"Path outside package: {relative}")
    return p


def signals(namespace, assets, assignments, events=None):
    splits = {x["subject_id"]: x["split"] for x in assignments}
    ev_by_asset = defaultdict(list)
    if events:
        for e in events:
            ref = e.get("asset_ref")
            if ref is None:
                continue
            code = e.get("code", "")
            field, _, raw_label = code.partition("/")
            if field:
                ev_by_asset[ref].append(
                    (float(e["start_offset"]), float(e["end_offset"]), field, raw_label)
                )
    for a in assets:
        yield {
            **a,
            "id": namespace + "/" + a["asset_id"],
            "split": splits.get(a.get("subject_id"), a.get("source_split")),
            "labels": json.loads(a.get("labels_json") or "{}"),
            "events": ev_by_asset.get(a["asset_id"], []),
        }


def _event_conflicts(items):
    """Detect conflicting raw_label values on overlapping [start, end) intervals for the same field."""
    found = set()
    by_item = [x.get("events") or [] for x in items]
    for i in range(len(by_item)):
        if not by_item[i]:
            continue
        for j in range(i + 1, len(by_item)):
            if not by_item[j]:
                continue
            for s1, e1, f1, l1 in by_item[i]:
                for s2, e2, f2, l2 in by_item[j]:
                    if f1 == f2 and l1 != l2 and max(s1, s2) < min(e1, e2):
                        found.add(f"event:{f1}")
    return sorted(found)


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
        if kind == "parent_recording":
            conflicts = []
        else:
            labels = defaultdict(set)
            for x in items:
                for k, v in x.get("labels", {}).items():
                    labels[k].add(v)
            clip_conflicts = [k for k, v in labels.items() if len(v) > 1]
            ev_conflicts = _event_conflicts(items)
            # Avoid duplicating clip-level field conflicts already reported via labels_json
            clip_set = set(clip_conflicts)
            conflicts = sorted(
                clip_conflicts + [c for c in ev_conflicts if c.removeprefix("event:") not in clip_set]
            )
        yield {
            "kind": kind,
            "value": value,
            "records": [x["id"] for x in items],
            "across_splits": len(splits) > 1,
            "conflicts": conflicts,
        }


class Package:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.manifest = json.loads(
            inside(self.root, "metadata/manifest.json").read_text(encoding="utf-8")
        )
        if self.manifest.get("protocol_version") not in SUPPORTED_VERSIONS:
            raise ValidationError("PROTOCOL_VERSION", "Unsupported protocol version")

    @classmethod
    def open(cls, path):
        return cls(path)

    def table(self, name):
        if name not in TABLES:
            raise ValidationError("UNKNOWN_TABLE", f"Unknown table: {name}")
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
        return signals(
            self.manifest["source_namespace"],
            self.rows("assets"),
            self.rows("splits"),
            self.rows("events"),
        )


class Builder:
    def __init__(
        self,
        root,
        name,
        source,
        species,
        terms="unknown",
        access="unknown",
        *,
        rights_provenance=None,
    ):
        self.root = Path(root)
        if self.root.exists() and any(self.root.iterdir()):
            raise FileExistsError(self.root)
        if rights_provenance is not None and rights_provenance not in RIGHTS_PROVENANCE_VALUES:
            raise ValidationError(
                "INVALID_RIGHTS_PROVENANCE",
                f"Unsupported rights_provenance: {rights_provenance!r}",
            )
        for d in ("data", "assets", "metadata"):
            (self.root / d).mkdir(exist_ok=True, parents=True)
        resolved_rp = (
            rights_provenance
            if rights_provenance is not None
            else default_rights_provenance(terms)
        )
        self._auto_rights_provenance = rights_provenance is None
        self._initial_rights_provenance = resolved_rp
        self.meta = {
            "protocol_version": VERSION,
            "source_namespace": name,
            "source_ref": source,
            "species_scope": species,
            "terms_ref": terms,
            "rights_provenance": resolved_rp,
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

    def subject(
        self, sid, locator, split=None, *, link_status="confirmed", link_method="direct_id", **attrs
    ):
        if not isinstance(sid, str) or not sid:
            raise ValueError("Expected string subject ID")
        if link_status not in LINK_STATUSES:
            raise ValueError(f"Unsupported link_status: {link_status}")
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
            link_status=link_status,
            link_method=link_method,
            evidence_ref=locator,
            **attrs,
        )
        if split:
            self.add("splits", sid, "manifest:split_rule", subject_id=sid, split=split)

    def session(self, key, sid, locator, *, tz_offset_min=_UNSET, **extra):
        if key in self.sessions:
            if self.sessions[key] != sid:
                raise ValueError("Inconsistent session subject")
            return
        if tz_offset_min is not _UNSET:
            _check_tz_offset(tz_offset_min, "sessions.tz_offset_min")
            extra["tz_offset_min"] = tz_offset_min
        self.sessions[key] = sid
        self.add("sessions", key, locator, session_id=key, subject_id=sid, **extra)

    def event(
        self,
        asset,
        sid,
        session,
        locator,
        start,
        end,
        field,
        label,
        *,
        event_time_utc=_UNSET,
        tz_offset_min=_UNSET,
        numeric_value=_UNSET,
        unit=_UNSET,
        annotation_source=_UNSET,
        **extra,
    ):
        if not isinstance(field, str) or not field or "/" in field:
            raise ValidationError(
                "INVALID_CODE_FIELD",
                f"Code field must be a non-empty string without '/': {field!r}",
            )
        if event_time_utc is not _UNSET:
            _check_iso_temporal(event_time_utc, "events.event_time_utc")
            extra["event_time_utc"] = event_time_utc
        if tz_offset_min is not _UNSET:
            _check_tz_offset(tz_offset_min, "events.tz_offset_min")
            extra["tz_offset_min"] = tz_offset_min
        if numeric_value is not _UNSET:
            if numeric_value is not None:
                if (
                    isinstance(numeric_value, bool)
                    or not isinstance(numeric_value, (int, float))
                    or not math.isfinite(numeric_value)
                ):
                    raise ValidationError(
                        "INVALID_NUMERIC",
                        f"Expected finite float64 for events.numeric_value, got {numeric_value!r}",
                    )
                numeric_value = float(numeric_value)
            extra["numeric_value"] = numeric_value
        if unit is not _UNSET:
            if unit is not None and (not isinstance(unit, str) or not unit.strip()):
                raise ValidationError(
                    "INVALID_UNIT", f"Expected non-empty string for events.unit, got {unit!r}"
                )
            extra["unit"] = unit
        if annotation_source is not _UNSET:
            if annotation_source is not None and annotation_source not in ANNOTATION_SOURCES:
                raise ValidationError(
                    "INVALID_ANNOTATION_SOURCE",
                    f"Unsupported annotation_source: {annotation_source!r}",
                )
            extra["annotation_source"] = annotation_source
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
            start_offset=None if start is None else float(start),
            end_offset=None if end is None else float(end),
            code=code,
            **extra,
        )

    def finish(self):
        if (
            self._auto_rights_provenance
            and self.meta.get("rights_provenance") == self._initial_rights_provenance
        ):
            self.meta["rights_provenance"] = default_rights_provenance(self.meta.get("terms_ref"))
        for name, rows in self.data.items():
            if not rows:
                continue
            if name in _OPTIONAL_COLUMNS:
                present_opt = [c for c in _OPTIONAL_COLUMNS[name] if any(c in r for r in rows)]
                if present_opt:
                    for r in rows:
                        for c in present_opt:
                            r.setdefault(c, None)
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
        records = signals(
            self.meta["source_namespace"],
            self.data["assets"],
            self.data["splits"],
            self.data["events"],
        )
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
