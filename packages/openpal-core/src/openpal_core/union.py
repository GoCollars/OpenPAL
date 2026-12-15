"""Logical union. Pin each release without copying signal files or joining animals."""

import json
import os
from itertools import chain
from pathlib import Path

from .package import Package, duplicates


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
    result = {
        "members": [
            {
                "source_namespace": p.manifest["source_namespace"],
                "release_id": p.manifest["release_id"],
                "path": os.path.relpath(p.root, base),
            }
            for p in packages
        ],
        "duplicates": groups,
    }
    with out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
    return {
        "members": len(packages),
        "groups": len(groups),
        "across_splits": sum(g["across_splits"] for g in groups),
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
    if groups != json.loads(Path(path).read_text(encoding="utf-8"))["duplicates"]:
        raise ValueError("Union duplicate inventory changed")
    result = {
        "members": len(packages),
        "groups": len(groups),
        "across_splits": sum(g["across_splits"] for g in groups),
    }
    if task:
        spec = read_task(task)
        if sorted(spec["dataset"]) != sorted(p.manifest["source_namespace"] for p in packages):
            raise ValueError("Task dataset mismatch")
        reports = [check_task(p, spec, p.validate(), groups) for p in packages]
        result["task"] = "PASS" if reports and all(r["task"] == "PASS" for r in reports) else "FAIL"
        result["excluded_assets"] = exclusions(groups)
    return packages, result
