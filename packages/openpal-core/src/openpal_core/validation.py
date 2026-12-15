import json

import yaml

from .package import TABLES, digest, duplicates, fingerprint, inside
from .presets import task_path


def read_task(path):
    t = yaml.safe_load(task_path(path).read_text(encoding="utf-8"))
    if not isinstance(t, dict) or not all(
        t.get(k) for k in ("task", "version", "dataset", "input", "target")
    ):
        raise ValueError("Incomplete task")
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
    }:
        raise ValueError("Unsupported task option")
    if t.get("split") != {"strategy": "predefined", "group_by": "animal_ref"}:
        raise ValueError("Use the canonical subject split")
    if t.get("normalization") not in (None, {"method": "zscore", "fit_on": "train"}):
        raise ValueError("Only training-set normalization is supported")
    if t.get("deduplication") != {"policy": "drop_cross_split_and_conflicts"}:
        raise ValueError("Declare duplicate handling explicitly")
    if not isinstance(t["dataset"], list) or not all(isinstance(v, str) for v in t["dataset"]):
        raise ValueError("Expected dataset names")
    inp = t["input"]
    target = t["target"]
    if not isinstance(inp, dict) or not isinstance(target, dict):
        raise TypeError("Expected input and target mappings")
    if target.get("type") != "classification" or not target.get("label"):
        raise ValueError("Expected a classification target")
    if not isinstance(inp.get("sampling_rate"), int) or inp["sampling_rate"] <= 0:
        raise ValueError("Expected a positive integer sampling rate")
    if t.get("use", "research") not in ("research", "commercial"):
        raise ValueError("Unknown task use")
    if set(target) - {"type", "label", "classes", "require_single_behavior"}:
        raise ValueError("Unsupported target option")
    if inp.get("modality") == "imu":
        if set(inp) != {"modality", "location", "channels", "sampling_rate"}:
            raise ValueError("Unsupported IMU option")
        w = t.get("window", {})
        if not isinstance(w, dict) or set(w) != {
            "duration_seconds",
            "stride_seconds",
            "output_samples",
            "crop",
        }:
            raise ValueError("Invalid window")
        if any(
            not isinstance(w[k], (int, float)) or w[k] <= 0 or not float(w[k] * 100).is_integer()
            for k in ("duration_seconds", "stride_seconds")
        ):
            raise ValueError("Window must align to native samples")
        if (
            t["dataset"] != ["dogmove"]
            or inp.get("location") != "neck"
            or inp.get("channels") != ["ax", "ay", "az", "gx", "gy", "gz"]
        ):
            raise ValueError("Expected six DogMove collar axes")
        if target["label"] != "behavior" or target.get("require_single_behavior") is not True:
            raise ValueError("Expected a single behavior")
        if (
            w.get("crop") != "center"
            or not isinstance(w.get("output_samples"), int)
            or not 0 < w["output_samples"] <= w.get("duration_seconds", 0) * inp["sampling_rate"]
            or w.get("stride_seconds", 0) <= 0
        ):
            raise ValueError("Invalid window")
    elif (
        "require_single_behavior" in target
        or set(inp) != {"modality", "sampling_rate"}
        or inp.get("modality") != "audio"
        or t.get("normalization")
        or "window" in t
    ):
        raise ValueError("Only full audio clips or DogMove windows are supported")
    labels = target.get("classes")
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(x, str) and x for x in labels)
        or len(labels) != len(set(labels))
        or (inp["modality"] == "imu" and len(labels) > 31)
    ):
        raise ValueError("Expected ordered unique classes")
    return t


def exclusions(groups):
    return sorted({r for g in groups if g["across_splits"] or g["conflicts"] for r in g["records"]})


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
        raise ValueError("Missing provenance or table inventory")
    if fingerprint({k: v for k, v in m.items() if k != "release_id"}) != m["release_id"]:
        raise ValueError("Manifest digest mismatch")
    if (
        m["access"] not in ("unknown", "public", "restricted", "controlled")
        or "metadata/duplicates.json" not in m["files"]
    ):
        raise ValueError("Invalid access or missing duplicate inventory")
    for f, h in m["files"].items():
        if digest(inside(package.root, f)) != h:
            raise ValueError(f"Integrity failure: {f}")
    for name, spec in m["tables"].items():
        if TABLES[name] not in m["files"]:
            raise ValueError("Unlisted table")
        t = package.table(name)
        if (
            not spec["grain"]
            or spec["table_id"] != name
            or len(t) != spec["rows"]
            or spec["field_dictionary"] != {f.name: str(f.type) for f in t.schema}
        ):
            raise ValueError(f"Schema mismatch: {name}")
        if (
            len(t["record_id"].unique()) != len(t)
            or t["record_id"].null_count
            or t["source_locator"].null_count
        ):
            raise ValueError(f"Missing or conflicting record keys: {name}")
    entities = package.rows("entities")
    subjects = {
        r["subject_id"] for r in entities if r["link_status"] == "confirmed" and r["evidence_ref"]
    }
    if len(subjects) != len(entities) or any(
        not r["subject_id"] or r["animal_ref"] != m["source_namespace"] + ":" + r["subject_id"]
        for r in entities
    ):
        raise ValueError("Expected unique confirmed entities")
    splits = package.rows("splits")
    if len({r["subject_id"] for r in splits}) != len(splits) or any(
        r["subject_id"] not in subjects or r["split"] not in ("train", "val", "test")
        for r in splits
    ):
        raise ValueError("Invalid subject split")
    sessions = {r["session_id"]: r["subject_id"] for r in package.rows("sessions")}
    asset_rows = package.rows("assets")
    assets = {a["asset_id"]: a for a in asset_rows}
    if len(sessions) != len(package.rows("sessions")) or any(
        s is not None and s not in subjects for s in sessions.values()
    ):
        raise ValueError("Invalid session linkage")
    if len(assets) != len(asset_rows):
        raise ValueError("Duplicate asset key")
    for a in assets.values():
        if a.get("session_id") is not None and (
            a["session_id"] not in sessions or sessions[a["session_id"]] != a.get("subject_id")
        ):
            raise ValueError("Unknown or mismatched session")
        if a.get("subject_id") is not None and a["subject_id"] not in subjects:
            raise ValueError("Unknown subject")
        if a["uri"] not in m["files"] or m["files"][a["uri"]] != a["sha256"]:
            raise ValueError("Asset checksum mismatch")
    for r in package.rows("reports"):
        if r.get("asset_ref") is not None and r["asset_ref"] not in assets:
            raise ValueError("Invalid report asset")
        if r.get("subject_id") is not None and r["subject_id"] not in subjects:
            raise ValueError("Invalid report subject")
    codes = {r["code"] for r in package.rows("codes")}
    for e in package.rows("events"):
        a = assets[e["asset_ref"]]
        if (
            e["code"] not in codes
            or e["subject_id"] != a.get("subject_id")
            or e["session_id"] != a.get("session_id")
        ):
            raise ValueError("Unresolved annotation")
        if not 0 <= e["start_offset"] < e["end_offset"] <= a["frames"] / a["sample_rate"] + 1e-8:
            raise ValueError("Invalid event bounds")
    if "events" in m["tables"] and not all(
        m.get(k) for k in ("clock", "time_role", "time_precision", "offset_unit")
    ):
        raise ValueError("Missing time semantics")
    groups = list(duplicates(package.signals()))
    if groups != json.loads(
        inside(package.root, "metadata/duplicates.json").read_text(encoding="utf-8")
    ):
        raise ValueError("Duplicate report mismatch")
    identity = bool(subjects) and all(a.get("subject_id") in subjects for a in assets.values())
    ready = identity and len(splits) == len(subjects)
    report = {
        "schema": "PASS",
        "integrity": "PASS",
        "asset_linkage": "PASS",
        "provenance": "PASS",
        "animal_identity": "PASS" if identity else "UNKNOWN",
        "split_leakage": "FAIL"
        if any(g["across_splits"] for g in groups)
        else ("PASS" if ready else "UNKNOWN"),
        "label_conflict": "WARNING" if any(g["conflicts"] for g in groups) else "PASS",
        "commercial_use": "RESTRICTED" if "NC" in m["terms_ref"] else "UNKNOWN",
        "parent_recording": "UNKNOWN"
        if not assets or any(not a.get("parent_recording") for a in assets.values())
        else "PASS",
        "warnings": m["warnings"],
    }
    if task:
        spec = read_task(task)
        if spec["dataset"] != [m["source_namespace"]]:
            raise ValueError("Task dataset mismatch")
        return check_task(package, spec, report, groups)
    return report


def check_task(package, spec, report, groups):
    ready = report["animal_identity"] == "PASS" and len(package.rows("splits")) == len(
        package.rows("entities")
    )
    excluded = exclusions(groups)
    report["excluded_assets"] = excluded
    drop = set(excluded)
    kept = [a for a in package.signals() if a["id"] not in drop]
    inp = spec["input"]
    target = spec["target"]
    ok = ready and bool(kept) and all(a["modality"] == inp["modality"] for a in kept)
    if spec.get("use") == "commercial" and report["commercial_use"] != "PASS":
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
