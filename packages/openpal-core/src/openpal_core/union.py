"""Logical union. Pin each release without copying signal files or joining animals."""

import json
import os
from itertools import chain
from pathlib import Path

from .package import Package, default_rights_provenance, duplicates
from .validation import classify_commercial_use


def _pkg_rights_prov(p):
    rp = p.manifest.get("rights_provenance")
    return rp if rp is not None else default_rights_provenance(p.manifest.get("terms_ref"))


def _license_conflicts(packages, groups):
    """Flag duplicate groups spanning packages with conflicting commercial_use classifications."""
    meta = {
        p.manifest["source_namespace"]: {
            "terms_ref": p.manifest.get("terms_ref", "unknown"),
            "rights_provenance": _pkg_rights_prov(p),
            "commercial_use": classify_commercial_use(
                p.manifest.get("terms_ref"), _pkg_rights_prov(p)
            ),
        }
        for p in packages
    }
    conflicts = []
    for g in groups:
        namespaces = sorted({r.partition("/")[0] for r in g["records"]})
        statuses = {meta[ns]["commercial_use"] for ns in namespaces if ns in meta}
        if len(statuses) > 1:
            conflicts.append(
                {
                    "kind": g["kind"],
                    "value": g["value"],
                    "records": g["records"],
                    "licenses": {ns: meta[ns] for ns in namespaces if ns in meta},
                }
            )
    return conflicts


def members(paths, *, validate=True):
    seen = {}
    for path in paths:
        p = Package(path)
        name = p.manifest["source_namespace"]
        if name in seen:
            if seen[name] != p.manifest["release_id"]:
                raise ValueError("Choose one snapshot per namespace")
            continue
        if validate:
            p.validate()
        seen[name] = p.manifest["release_id"]
        yield p


def merge(paths, out):
    out = Path(out)
    # Package roots are resolved. Use the same physical base for relative paths.
    base = out.parent.resolve()
    packages = list(members(paths))
    if not packages:
        raise ValueError("Empty union")
    if any(out.resolve().is_relative_to(p.root) for p in packages):
        raise ValueError("Cannot write inside source")
    groups = list(duplicates(chain.from_iterable(p.signals() for p in packages)))
    lic_conflicts = _license_conflicts(packages, groups)
    result = {
        "members": [
            {
                "source_namespace": p.manifest["source_namespace"],
                "release_id": p.manifest["release_id"],
                "terms_ref": p.manifest.get("terms_ref", "unknown"),
                "rights_provenance": _pkg_rights_prov(p),
                "commercial_use": classify_commercial_use(
                    p.manifest.get("terms_ref"), _pkg_rights_prov(p)
                ),
                "path": os.path.relpath(p.root, base),
            }
            for p in packages
        ],
        "duplicates": groups,
        "license_conflicts": lic_conflicts,
    }
    with out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
    return {
        "members": len(packages),
        "groups": len(groups),
        "across_splits": sum(g["across_splits"] for g in groups),
        "license_conflicts": len(lic_conflicts),
    }


def open_union(path, *, validate=True):
    path = Path(path)
    items = json.loads(path.read_text(encoding="utf-8"))["members"]
    packages = list(members((path.parent / r["path"] for r in items), validate=validate))
    if len(packages) != len(items) or any(
        p.manifest[k] != r[k]
        for p, r in zip(packages, items)
        for k in ("source_namespace", "release_id")
    ):
        raise ValueError("Union membership changed")
    return packages


def validate_union(path, task=None):
    """Recompute all groups even if a union file has been edited."""
    from .validation import check_task, exclusions, read_task

    packages = open_union(path, validate=not task)
    groups = list(duplicates(chain.from_iterable(p.signals() for p in packages)))
    stored = json.loads(Path(path).read_text(encoding="utf-8"))
    if groups != stored["duplicates"]:
        raise ValueError("Union duplicate inventory changed")
    lic_conflicts = _license_conflicts(packages, groups)
    if "license_conflicts" in stored and lic_conflicts != stored["license_conflicts"]:
        raise ValueError("Union license conflict inventory changed")
    result = {
        "members": len(packages),
        "groups": len(groups),
        "across_splits": sum(g["across_splits"] for g in groups),
        "license_conflicts": len(lic_conflicts),
    }
    if task:
        spec = read_task(task)
        if sorted(spec["dataset"]) != sorted(p.manifest["source_namespace"] for p in packages):
            raise ValueError("Task dataset mismatch")
        all_splits = {a["id"]: a["split"] for p in packages for a in p.signals()}
        policy = spec["deduplication"]["policy"]
        reports = [
            check_task(p, spec, p.validate(), groups, all_splits=all_splits) for p in packages
        ]
        result["task"] = "PASS" if reports and all(r["task"] == "PASS" for r in reports) else "FAIL"
        result["excluded_assets"] = exclusions(groups, policy=policy, splits=all_splits)
    return packages, result
