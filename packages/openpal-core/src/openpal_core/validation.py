import json
import math
import re
from datetime import date, datetime

import pyarrow as pa
import yaml

from .package import (
    ANNOTATION_SOURCES,
    LINK_STATUSES,
    RIGHTS_PROVENANCE_VALUES,
    TABLES,
    ValidationError,
    default_rights_provenance,
    digest,
    duplicates,
    fingerprint,
    inside,
)
from .presets import task_path

COMMERCIAL_ALLOW_SPDX = frozenset(
    {
        "CC0-1.0",
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSD-3-Clause-Clear",
    }
)
DEDUP_POLICIES = ("drop_cross_split_and_conflicts", "keep_eval_drop_train")
_SPLIT_PRIORITY = {"test": 3, "val": 2, "validation": 2, "train": 1}
_NC_PATTERN = re.compile(r"(^|[^A-Za-z0-9])(NC|BY-NC|non-commercial)([^A-Za-z0-9]|$)", re.IGNORECASE)


def classify_commercial_use(terms_ref, rights_provenance=None):
    """Classify SPDX/terms strings + rights provenance into PASS, WARNING, RESTRICTED, or UNKNOWN.

    Commercial PASS requires BOTH a permissive SPDX identifier AND ``rights_provenance="verified_primary"``
    (or legacy ``rights_provenance=None`` only when called without provenance context). Permissive
    identifiers with ``declared_only`` or ``unknown`` provenance return ``WARNING`` so strict
    commercial tasks block them unless explicitly overridden.
    """
    if not isinstance(terms_ref, str) or not terms_ref.strip():
        return "UNKNOWN"
    token = terms_ref.strip()
    if token in COMMERCIAL_ALLOW_SPDX:
        if rights_provenance is None or rights_provenance == "verified_primary":
            return "PASS"
        return "WARNING"
    if _NC_PATTERN.search(token):
        return "RESTRICTED"
    return "UNKNOWN"


def _validate_iso_temporal(value, label):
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


def _validate_numeric(value, label, *, non_negative=False):
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValidationError("INVALID_NUMERIC", f"Expected finite number for {label}")
    if non_negative and value < 0:
        raise ValidationError("INVALID_NUMERIC", f"Expected non-negative value for {label}")


def _validate_tz_offset(value, label):
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or not -720 <= value <= 840:
        raise ValidationError(
            "INVALID_TZ_OFFSET",
            f"Expected integer tz_offset_min in [-720, 840] for {label}, got {value!r}",
        )


def read_task(path):
    t = yaml.safe_load(task_path(path).read_text(encoding="utf-8"))
    if not isinstance(t, dict) or not all(
        t.get(k) for k in ("task", "version", "dataset", "input", "target")
    ):
        raise ValidationError("INCOMPLETE_TASK", "Incomplete task")
    if set(t) - {
        "task",
        "version",
        "dataset",
        "input",
        "target",
        "split",
        "window",
        "deduplication",
        "normalization",
        "use",
        "allow_declared_only_rights",
    }:
        raise ValidationError("UNSUPPORTED_TASK_OPTION", "Unsupported task option")
    if "allow_declared_only_rights" in t and not isinstance(t["allow_declared_only_rights"], bool):
        raise ValidationError(
            "INVALID_TASK_OPTION", "allow_declared_only_rights must be a boolean"
        )
    sp = t.get("split")
    if (
        not isinstance(sp, dict)
        or sp.get("strategy") != "predefined"
        or sp.get("group_by") != "animal_ref"
        or set(sp) - {"strategy", "group_by", "min_link_status"}
        or sp.get("min_link_status", "confirmed") not in ("confirmed", "inferred")
    ):
        raise ValidationError("INVALID_SPLIT_CONFIG", "Use the canonical subject split")
    if t.get("normalization") not in (None, {"method": "zscore", "fit_on": "train"}):
        raise ValidationError("INVALID_NORMALIZATION", "Only training-set normalization is supported")
    dedup = t.get("deduplication")
    if (
        not isinstance(dedup, dict)
        or set(dedup) != {"policy"}
        or dedup.get("policy") not in DEDUP_POLICIES
    ):
        raise ValidationError("INVALID_DEDUP_POLICY", "Declare duplicate handling explicitly")
    if not isinstance(t["dataset"], list) or not all(isinstance(v, str) for v in t["dataset"]):
        raise ValidationError("INVALID_DATASET_LIST", "Expected dataset names")
    inp = t["input"]
    target = t["target"]
    if not isinstance(inp, dict) or not isinstance(target, dict):
        raise TypeError("Expected input and target mappings")
    if target.get("type") != "classification" or not target.get("label"):
        raise ValidationError("INVALID_TARGET", "Expected a classification target")
    if not isinstance(inp.get("sampling_rate"), int) or inp["sampling_rate"] <= 0:
        raise ValidationError("INVALID_SAMPLE_RATE", "Expected a positive integer sampling rate")
    if t.get("use", "research") not in ("research", "commercial"):
        raise ValidationError("UNKNOWN_TASK_USE", "Unknown task use")
    if set(target) - {"type", "label", "classes", "require_single_behavior"}:
        raise ValidationError("UNSUPPORTED_TARGET_OPTION", "Unsupported target option")
    if inp.get("modality") == "imu":
        if set(inp) != {"modality", "location", "channels", "sampling_rate"}:
            raise ValidationError("UNSUPPORTED_IMU_OPTION", "Unsupported IMU option")
        w = t.get("window", {})
        if not isinstance(w, dict) or set(w) != {
            "duration_seconds",
            "stride_seconds",
            "output_samples",
            "crop",
        }:
            raise ValidationError("INVALID_WINDOW", "Invalid window")
        if any(
            not isinstance(w[k], (int, float)) or w[k] <= 0 or not float(w[k] * 100).is_integer()
            for k in ("duration_seconds", "stride_seconds")
        ):
            raise ValidationError("UNALIGNED_WINDOW", "Window must align to native samples")
        if (
            t["dataset"] != ["dogmove"]
            or inp.get("location") != "neck"
            or inp.get("channels") != ["ax", "ay", "az", "gx", "gy", "gz"]
        ):
            raise ValidationError("UNSUPPORTED_IMU_TASK", "Expected six DogMove collar axes")
        if target["label"] != "behavior" or target.get("require_single_behavior") is not True:
            raise ValidationError("INVALID_IMU_TARGET", "Expected a single behavior")
        if (
            w.get("crop") != "center"
            or not isinstance(w.get("output_samples"), int)
            or not 0 < w["output_samples"] <= w.get("duration_seconds", 0) * inp["sampling_rate"]
            or w.get("stride_seconds", 0) <= 0
        ):
            raise ValidationError("INVALID_WINDOW", "Invalid window")
    elif (
        "require_single_behavior" in target
        or set(inp) != {"modality", "sampling_rate"}
        or inp.get("modality") != "audio"
        or t.get("normalization")
        or "window" in t
    ):
        raise ValidationError(
            "UNSUPPORTED_TASK_MODALITY", "Only full audio clips or DogMove windows are supported"
        )
    labels = target.get("classes")
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(x, str) and x for x in labels)
        or len(labels) != len(set(labels))
        or (inp["modality"] == "imu" and len(labels) > 31)
    ):
        raise ValidationError("INVALID_CLASSES", "Expected ordered unique classes")
    return t


def exclusions(groups, policy="drop_cross_split_and_conflicts", splits=None):
    if policy not in DEDUP_POLICIES:
        raise ValidationError("INVALID_DEDUP_POLICY", f"Unsupported deduplication policy: {policy}")
    if policy == "drop_cross_split_and_conflicts":
        return sorted(
            {r for g in groups if g["across_splits"] or g["conflicts"] for r in g["records"]}
        )
    dropped = set()
    for g in groups:
        if g["conflicts"]:
            dropped.update(g["records"])
        elif g["across_splits"]:
            split_map = splits if splits is not None else g.get("record_splits")
            if split_map is None:
                raise ValidationError(
                    "MISSING_SPLIT_MAP",
                    "keep_eval_drop_train requires record-to-split mapping",
                )
            ranks = {r: _SPLIT_PRIORITY.get(split_map.get(r), 0) for r in g["records"]}
            keep_rank = max(ranks.values(), default=0)
            if keep_rank <= 0:
                dropped.update(g["records"])
            else:
                for r in g["records"]:
                    if ranks[r] < keep_rank:
                        dropped.add(r)
    return sorted(dropped)


def validate(package, task=None):
    m = package.manifest
    if not all(
        m.get(k)
        for k in (
            "source_ref",
            "source_namespace",
            "access",
            "terms_ref",
            "species_scope",
            "tables",
            "files",
        )
    ):
        raise ValidationError("MISSING_PROVENANCE", "Missing provenance or table inventory")
    if "warnings" not in m or not isinstance(m["warnings"], list):
        raise ValidationError("MISSING_WARNINGS", "Manifest must include a warnings list")
    if fingerprint({k: v for k, v in m.items() if k != "release_id"}) != m.get("release_id"):
        raise ValidationError("MANIFEST_DIGEST", "Manifest digest mismatch")
    if (
        m["access"] not in ("unknown", "public", "restricted", "controlled")
        or "metadata/duplicates.json" not in m["files"]
    ):
        raise ValidationError("INVALID_ACCESS", "Invalid access or missing duplicate inventory")
    rights_prov = m.get("rights_provenance")
    if rights_prov is not None and rights_prov not in RIGHTS_PROVENANCE_VALUES:
        raise ValidationError(
            "INVALID_RIGHTS_PROVENANCE",
            f"Unsupported rights_provenance: {rights_prov!r}",
        )
    for f, h in m["files"].items():
        if digest(inside(package.root, f)) != h:
            raise ValidationError("INTEGRITY_FAILURE", f"Integrity failure: {f}")
    for name, spec in m["tables"].items():
        if name not in TABLES or TABLES[name] not in m["files"]:
            raise ValidationError("UNLISTED_TABLE", f"Unlisted table: {name}")
        t = package.table(name)
        if len(t) == 0:
            raise ValidationError("EMPTY_TABLE", f"Declared table has zero rows: {name}")
        if (
            not spec.get("grain")
            or spec.get("table_id") != name
            or len(t) != spec.get("rows")
            or spec.get("field_dictionary") != {f.name: str(f.type) for f in t.schema}
        ):
            raise ValidationError("SCHEMA_MISMATCH", f"Schema mismatch: {name}")
        if "record_id" not in t.schema.names or "source_locator" not in t.schema.names:
            raise ValidationError("MISSING_RECORD_KEYS", f"Missing record keys: {name}")
        rec_type = t.schema.field("record_id").type
        if not (pa.types.is_string(rec_type) or pa.types.is_large_string(rec_type)):
            raise ValidationError(
                "INVALID_RECORD_ID_TYPE", f"record_id must be string in {name}, got {rec_type}"
            )
        if (
            len(t["record_id"].unique()) != len(t)
            or t["record_id"].null_count
            or t["source_locator"].null_count
        ):
            raise ValidationError("RECORD_KEY_CONFLICT", f"Missing or conflicting record keys: {name}")

    entities = package.rows("entities")
    subject_status = {}
    for r in entities:
        sid = r.get("subject_id")
        status = r.get("link_status")
        if (
            not sid
            or status not in LINK_STATUSES
            or sid in subject_status
            or r.get("animal_ref") != m["source_namespace"] + ":" + sid
            or (status in ("confirmed", "inferred") and not r.get("evidence_ref"))
        ):
            raise ValidationError("INVALID_ENTITY", "Expected unique valid entities")
        subject_status[sid] = status
    subjects = set(subject_status)

    splits = package.rows("splits")
    if len({r["subject_id"] for r in splits}) != len(splits) or any(
        r["subject_id"] not in subjects
        or subject_status[r["subject_id"]] == "candidate"
        or r["split"] not in ("train", "val", "test")
        for r in splits
    ):
        raise ValidationError("INVALID_SPLIT", "Invalid subject split")

    session_rows = package.rows("sessions")
    sessions = {}
    for r in session_rows:
        sk = r.get("session_id")
        if not sk or sk in sessions:
            raise ValidationError("INVALID_SESSION", "Invalid session linkage")
        sid = r.get("subject_id")
        if sid is not None and sid not in subjects:
            raise ValidationError("INVALID_SESSION", "Invalid session linkage")
        _validate_iso_temporal(r.get("session_start_utc"), "session_start_utc")
        _validate_tz_offset(r.get("tz_offset_min"), "sessions.tz_offset_min")
        _validate_numeric(r.get("relative_day"), "relative_day")
        _validate_numeric(r.get("animal_age_days"), "animal_age_days", non_negative=True)
        _validate_numeric(r.get("max_error_ms"), "max_error_ms", non_negative=True)
        sessions[sk] = sid

    asset_rows = package.rows("assets")
    assets = {}
    for a in asset_rows:
        aid = a.get("asset_id")
        if not aid or aid in assets:
            raise ValidationError("DUPLICATE_ASSET", "Duplicate asset key")
        assets[aid] = a
    for a in assets.values():
        if a.get("session_id") is not None and (
            a["session_id"] not in sessions or sessions[a["session_id"]] != a.get("subject_id")
        ):
            raise ValidationError("UNKNOWN_SESSION", "Unknown or mismatched session")
        if a.get("subject_id") is not None and a["subject_id"] not in subjects:
            raise ValidationError("UNKNOWN_SUBJECT", "Unknown subject")
        if a["uri"] not in m["files"] or m["files"][a["uri"]] != a["sha256"]:
            raise ValidationError("ASSET_CHECKSUM", "Asset checksum mismatch")

    for r in package.rows("reports"):
        if r.get("asset_ref") is not None and r["asset_ref"] not in assets:
            raise ValidationError("INVALID_REPORT_ASSET", "Invalid report asset")
        if r.get("subject_id") is not None and r["subject_id"] not in subjects:
            raise ValidationError("INVALID_REPORT_SUBJECT", "Invalid report subject")

    codes = set()
    for r in package.rows("codes"):
        field = r.get("field")
        raw_label = r.get("raw_label")
        code = r.get("code")
        if not isinstance(field, str) or not field or "/" in field:
            raise ValidationError(
                "INVALID_CODE_FIELD",
                f"Code field must be a non-empty string without '/': {field!r}",
            )
        if raw_label is None or code != f"{field}/{raw_label}":
            raise ValidationError(
                "INVALID_CODE_FIELD",
                f"Code {code!r} does not match {field}/{raw_label}",
            )
        codes.add(code)

    if "events" in m["tables"]:
        ev_schema = package.table("events").schema
        if "numeric_value" in ev_schema.names:
            nv_type = ev_schema.field("numeric_value").type
            if not (pa.types.is_float64(nv_type) or pa.types.is_null(nv_type)):
                raise ValidationError(
                    "INVALID_NUMERIC",
                    f"events.numeric_value must be float64, got {nv_type}",
                )

    events = package.rows("events")
    has_waveform_events = False
    for e in events:
        if e.get("code") not in codes:
            raise ValidationError("UNRESOLVED_CODE", "Unresolved annotation code")
        _validate_iso_temporal(e.get("event_time_utc"), "events.event_time_utc")
        _validate_tz_offset(e.get("tz_offset_min"), "events.tz_offset_min")
        _validate_numeric(e.get("numeric_value"), "events.numeric_value")
        unit = e.get("unit")
        if unit is not None and (not isinstance(unit, str) or not unit.strip()):
            raise ValidationError("INVALID_UNIT", f"Expected non-empty string for events.unit: {unit!r}")
        ann_src = e.get("annotation_source")
        if ann_src is not None and ann_src not in ANNOTATION_SOURCES:
            raise ValidationError(
                "INVALID_ANNOTATION_SOURCE",
                f"Unsupported annotation_source: {ann_src!r}",
            )
        ref = e.get("asset_ref")
        if ref is None:
            # Sparse longitudinal clinical/visit event (no waveform anchor)
            sid = e.get("subject_id")
            if not sid or sid not in subjects:
                raise ValidationError(
                    "INVALID_SPARSE_EVENT", "Sparse event requires a known subject_id"
                )
            sess = e.get("session_id")
            if sess is not None and (sess not in sessions or sessions[sess] != sid):
                raise ValidationError(
                    "INVALID_SPARSE_EVENT", "Sparse event session does not match subject"
                )
            if e.get("start_offset") is not None or e.get("end_offset") is not None:
                raise ValidationError(
                    "INVALID_SPARSE_EVENT", "Sparse event without asset_ref must omit offsets"
                )
        else:
            has_waveform_events = True
            if ref not in assets:
                raise ValidationError("UNKNOWN_ASSET", f"Unknown event asset_ref: {ref}")
            a = assets[ref]
            if (
                e.get("subject_id") != a.get("subject_id")
                or e.get("session_id") != a.get("session_id")
            ):
                raise ValidationError("UNRESOLVED_ANNOTATION", "Unresolved annotation")
            rate = a.get("sample_rate")
            if rate is None or rate <= 0:
                raise ValidationError(
                    "INVALID_EVENT_BOUNDS", "Waveform event requires positive asset sample_rate"
                )
            s0, s1 = e.get("start_offset"), e.get("end_offset")
            if (
                s0 is None
                or s1 is None
                or not 0 <= s0 < s1 <= a["frames"] / rate + 1e-8
            ):
                raise ValidationError("INVALID_EVENT_BOUNDS", "Invalid event bounds")
        obs_min = e.get("observed_minutes")
        if obs_min is not None:
            if isinstance(obs_min, bool) or not isinstance(obs_min, int) or obs_min < 0:
                raise ValidationError(
                    "INVALID_OBSERVED_MINUTES",
                    f"observed_minutes must be a non-negative integer: {obs_min!r}",
                )
            if ref is not None:
                max_min = math.ceil((s1 - s0) / 60.0 - 1e-9)
                if obs_min > max_min:
                    raise ValidationError(
                        "INVALID_OBSERVED_MINUTES",
                        f"observed_minutes ({obs_min}) exceeds interval duration ({max_min} min)",
                    )

    if has_waveform_events and not all(
        m.get(k) for k in ("clock", "time_role", "time_precision", "offset_unit")
    ):
        raise ValidationError("MISSING_TIME_SEMANTICS", "Missing time semantics")

    groups = list(duplicates(package.signals()))
    if groups != json.loads(
        inside(package.root, "metadata/duplicates.json").read_text(encoding="utf-8")
    ):
        raise ValidationError("DUPLICATE_MISMATCH", "Duplicate report mismatch")

    linked_statuses = {
        subject_status[s] for s in subjects if subject_status[s] in ("confirmed", "inferred")
    }
    all_entities_linked = bool(subjects) and all(
        subject_status[s] in ("confirmed", "inferred") for s in subjects
    )
    all_assets_linked = all(
        a.get("subject_id") in subjects and subject_status[a["subject_id"]] in ("confirmed", "inferred")
        for a in assets.values()
    )
    if all_entities_linked and all_assets_linked:
        identity_status = "PASS" if linked_statuses == {"confirmed"} else "INFERRED"
    else:
        identity_status = "UNKNOWN"

    ready = identity_status in ("PASS", "INFERRED") and len(splits) == len(subjects)
    resolved_rp = (
        rights_prov if rights_prov is not None else default_rights_provenance(m["terms_ref"])
    )
    report = {
        "schema": "PASS",
        "integrity": "PASS",
        "asset_linkage": "PASS",
        "provenance": "PASS",
        "animal_identity": identity_status,
        "split_leakage": "FAIL"
        if any(g["across_splits"] for g in groups)
        else ("PASS" if ready else "UNKNOWN"),
        "label_conflict": "WARNING" if any(g["conflicts"] for g in groups) else "PASS",
        "commercial_use": classify_commercial_use(m["terms_ref"], resolved_rp),
        "rights_provenance": resolved_rp,
        "parent_recording": "UNKNOWN"
        if not assets or any(not a.get("parent_recording") for a in assets.values())
        else "PASS",
        "warnings": m["warnings"],
    }
    if task:
        spec = read_task(task)
        if spec["dataset"] != [m["source_namespace"]]:
            raise ValidationError("TASK_DATASET_MISMATCH", "Task dataset mismatch")
        return check_task(package, spec, report, groups)
    return report


def check_task(package, spec, report, groups, *, all_splits=None):
    min_status = spec["split"].get("min_link_status", "confirmed")
    allowed_identity = ("PASS",) if min_status == "confirmed" else ("PASS", "INFERRED")
    ready = report["animal_identity"] in allowed_identity and len(package.rows("splits")) == len(
        package.rows("entities")
    )
    policy = spec["deduplication"]["policy"]
    record_splits = (
        all_splits if all_splits is not None else {a["id"]: a["split"] for a in package.signals()}
    )
    excluded = exclusions(groups, policy=policy, splits=record_splits)
    report["excluded_assets"] = excluded
    drop = set(excluded)
    kept = [a for a in package.signals() if a["id"] not in drop]
    inp = spec["input"]
    target = spec["target"]
    ok = ready and bool(kept) and all(a["modality"] == inp["modality"] for a in kept)
    if spec.get("use") == "commercial":
        cm = report["commercial_use"]
        allowed_override = spec.get("allow_declared_only_rights") is True and cm == "WARNING"
        if cm != "PASS" and not allowed_override:
            ok = False
    if inp["modality"] == "audio":
        ok = ok and all(
            a["sample_rate"] == inp["sampling_rate"]
            and a.get("sample_width") == 2
            and a["labels"].get(target["label"]) in target["classes"]
            for a in kept
        )
    else:
        ok = (
            ok
            and all(a["sample_rate"] == 100 for a in kept)
            and set(target["classes"])
            <= {c["raw_label"] for c in package.rows("codes") if c["field"].startswith("Behavior_")}
        )
    required = {r["split"] for r in package.rows("splits")}
    available = {a["split"] for a in kept}
    report["task"] = "PASS" if ok and "train" in available and required <= available else "FAIL"
    return report
