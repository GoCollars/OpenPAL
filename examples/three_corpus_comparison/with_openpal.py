"""Three-corpus canine audio comparison script using OpenPAL."""

import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import openpal


def compare(opal_root):
    root = Path(opal_root)
    paths = [root / n for n in ("barkopedia", "dogspeak", "emotional_canines")]
    pkgs = [openpal.Package(p) for p in paths]
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "union.json"
        openpal.merge(paths, out)
        union = json.loads(out.read_text(encoding="utf-8"))
    groups, lic_conflicts = union["duplicates"], union["license_conflicts"]
    sha_groups = [g for g in groups if g["kind"] == "sha256"]
    sig_groups = [g for g in groups if g["kind"] == "signal_sha256"]
    corpora = lambda g: sorted({r.partition("/")[0] for r in g["records"]})
    cross_sha = [g for g in sha_groups if len(corpora(g)) > 1]
    cross_sig = [g for g in sig_groups if len(corpora(g)) > 1]
    lic_sha = [g for g in lic_conflicts if g["kind"] == "sha256"]
    lic_sig = [g for g in lic_conflicts if g["kind"] == "signal_sha256"]
    clips = {p.manifest["source_namespace"]: p.manifest["tables"]["assets"]["rows"] for p in pkgs}
    return {
        "total_clips": sum(clips.values()),
        "clips_per_corpus": dict(sorted(clips.items())),
        "licenses": {
            m["source_namespace"]: m["commercial_use"]
            for m in sorted(union["members"], key=lambda x: x["source_namespace"])
        },
        "total_groups": {"sha256": len(sha_groups), "signal_sha256": len(sig_groups)},
        "cross_corpus_groups": {"sha256": len(cross_sha), "signal_sha256": len(cross_sig)},
        "cross_corpus_pairs_sha256": dict(
            sorted(Counter("+".join(corpora(g)) for g in cross_sha).items())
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
