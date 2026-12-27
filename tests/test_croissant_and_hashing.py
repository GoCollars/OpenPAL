"""Tests for MLCommons Croissant 1.0 JSON-LD export and domain-separated signal_sha256 boundaries."""

import hashlib
import io
import json
import struct
import wave

import numpy as np
import openpal
import openpal_core
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from openpal_core import (
    VERSION,
    Builder,
    Package,
    ValidationError,
    digest,
    export_croissant,
    fingerprint,
    signal_hash,
)
from openpal_core.cli import main
from openpal_core.validation import classify_commercial_use, exclusions
from openpal_etl.audio import audio, clip


def _make_wav(pcm_bytes: bytes, *, rate: int = 8000, channels: int = 1, width: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as stream:
        stream.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        stream.writeframes(pcm_bytes)
    return buf.getvalue()


def _append_riff_info_chunk(wav_bytes: bytes, tag: bytes, text: str) -> bytes:
    """Append a valid RIFF LIST/INFO metadata subchunk without touching PCM audio data."""
    assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"
    payload = text.encode("ascii") + b"\x00"
    if len(payload) % 2:
        payload += b"\x00"
    subchunk = tag + struct.pack("<I", len(payload)) + payload
    list_body = b"INFO" + subchunk
    list_chunk = b"LIST" + struct.pack("<I", len(list_body)) + list_body
    combined = wav_bytes + list_chunk
    new_riff_size = len(combined) - 8
    return b"RIFF" + struct.pack("<I", new_riff_size) + combined[8:]


def _decode_wav(wav_bytes: bytes) -> tuple[int, int, int, int, bytes]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as stream:
        rate = stream.getframerate()
        frames = stream.getnframes()
        width = stream.getsampwidth()
        channels = stream.getnchannels()
        pcm = stream.readframes(frames)
    return rate, frames, width, channels, pcm


def _write_imu_parquet_bytes(arr: np.ndarray, axes: tuple[str, ...]) -> bytes:
    table = pa.table(
        {axis: pa.array(arr[:, idx], type=pa.float64()) for idx, axis in enumerate(axes)}
    )
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd")
    return buf.getvalue()


def test_export_croissant_synthetic_package_and_cli(tmp_path, capsys):
    assert openpal.export_croissant is openpal_core.export_croissant is export_croissant

    b = Builder(
        tmp_path / "pkg",
        "demo_synth",
        "https://example.org/datasets/demo_synth",
        ["dog", "cat"],
        terms="CC-BY-4.0",
        access="public",
    )
    b.meta.update(
        clock="sample",
        time_role="sampling",
        offset_unit="seconds",
        time_precision="sample",
    )
    b.subject("a1", "row:1", "train", weight_kg=12.5, neutered=True, age_years=4)
    b.session("s1", "a1", "row:1", relative_day=0.0, optional_note=None)

    # Write a WAV asset, a CSV raw file, and an opaque .bin file to exercise encoding formats
    pcm = np.arange(800, dtype="<i2").tobytes()
    wav_bytes = _make_wav(pcm, rate=8000, channels=1)
    wav_rel = "assets/raw/clip1.wav"
    wav_path = b.root / wav_rel
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path.write_bytes(wav_bytes)

    csv_rel = "assets/raw/notes.csv"
    (b.root / csv_rel).write_text("col1,col2\n1,2\n", encoding="utf-8")

    bin_rel = "assets/raw/blob.bin"
    (b.root / bin_rel).write_bytes(b"\x00\x01\x02\x03")

    b.add(
        "assets",
        "clip1",
        "row:1",
        asset_id="clip1",
        subject_id="a1",
        session_id="s1",
        uri=wav_rel,
        modality="audio",
        sample_rate=8000,
        channels=1,
        sample_width=2,
        frames=800,
        sha256=digest(wav_path),
        signal_sha256=signal_hash("audio", 8000, 1, "pcm_s16le", pcm),
        axes=["ch0"],
    )
    b.event("clip1", "a1", "s1", "row:1", 0.0, 0.1, "context", "bark")
    pkg = b.finish()
    assert pkg.validate()["schema"] == "PASS"

    doc = export_croissant(pkg.root)

    # Top-level MLCommons Croissant 1.0 contract
    ctx = doc["@context"]
    assert ctx["@language"] == "en"
    assert ctx["@vocab"] == "https://schema.org/"
    assert ctx["cr"] == "http://mlcommons.org/croissant/"
    assert ctx["dct"] == "http://purl.org/dc/terms/"
    assert ctx["sc"] == "https://schema.org/"
    for key in (
        "data",
        "dataType",
        "extract",
        "field",
        "fileObject",
        "fileSet",
        "recordSet",
        "references",
        "source",
    ):
        assert key in ctx

    assert doc["@type"] == "sc:Dataset"
    assert doc["dct:conformsTo"] == "http://mlcommons.org/croissant/1.0"
    assert doc["name"] == "demo_synth"
    assert VERSION in doc["description"]
    assert "0.1.1" in doc["description"]
    assert "dog, cat" in doc["description"]
    assert "https://example.org/datasets/demo_synth" in doc["description"]
    assert doc["url"] == "https://example.org/datasets/demo_synth"
    assert doc["version"] == pkg.manifest["release_id"]
    assert doc["license"] == "https://spdx.org/licenses/CC-BY-4.0.html"

    # Distribution: exact file coverage, sorted order, MIME types, SHA-256 parity, contentSize
    dist = doc["distribution"]
    expected_paths = sorted(pkg.manifest["files"])
    assert [f["contentUrl"] for f in dist] == expected_paths
    dist_by_id = {f["@id"]: f for f in dist}
    for entry in dist:
        rel = entry["contentUrl"]
        assert entry["@type"] == "cr:FileObject"
        assert entry["@id"] == rel
        assert entry["name"] == rel
        assert entry["sha256"] == pkg.manifest["files"][rel]
        assert entry["contentSize"] == f"{(pkg.root / rel).stat().st_size} B"

    assert dist_by_id["data/entities.parquet"]["encodingFormat"] == "application/vnd.apache.parquet"
    assert dist_by_id["metadata/duplicates.json"]["encodingFormat"] == "application/json"
    assert dist_by_id[wav_rel]["encodingFormat"] == "audio/wav"
    assert dist_by_id[csv_rel]["encodingFormat"] == "text/csv"
    assert dist_by_id[bin_rel]["encodingFormat"] == "application/octet-stream"

    # RecordSets & Fields mapped from real PyArrow schemas
    rs_by_name = {rs["name"]: rs for rs in doc["recordSet"]}
    assert set(rs_by_name) == set(pkg.manifest["tables"])

    entities_fields = {f["name"]: f for f in rs_by_name["entities"]["field"]}
    assert entities_fields["subject_id"]["dataType"] == "sc:Text"
    assert entities_fields["weight_kg"]["dataType"] == "sc:Float"
    assert entities_fields["neutered"]["dataType"] == "sc:Boolean"
    assert entities_fields["age_years"]["dataType"] == "sc:Integer"
    assert entities_fields["subject_id"]["source"] == {
        "fileObject": {"@id": "data/entities.parquet"},
        "extract": {"column": "subject_id"},
    }

    sessions_fields = {f["name"]: f for f in rs_by_name["sessions"]["field"]}
    assert sessions_fields["optional_note"]["dataType"] == "sc:Text"

    assets_fields = {f["name"]: f for f in rs_by_name["assets"]["field"]}
    assert assets_fields["axes"]["dataType"] == "sc:Text"
    assert assets_fields["axes"]["repeated"] is True
    assert assets_fields["sample_rate"]["dataType"] == "sc:Integer"

    for rs in doc["recordSet"]:
        assert rs["@type"] == "cr:RecordSet"
        for field in rs["field"]:
            assert field["@type"] == "cr:Field"
            assert field["dataType"] in {"sc:Text", "sc:Integer", "sc:Float", "sc:Boolean"}
            assert field["source"]["fileObject"]["@id"] in dist_by_id
            assert field["source"]["extract"]["column"] == field["name"]

    # CLI stdout export
    assert main(["export-croissant", str(pkg.root)]) == 0
    stdout_doc = json.loads(capsys.readouterr().out)
    assert stdout_doc == doc

    # CLI --out file export
    out_file = tmp_path / "out" / "croissant.json"
    assert main(["export-croissant", str(pkg.root), "--out", str(out_file)]) == 0
    assert capsys.readouterr().out == ""
    assert json.loads(out_file.read_text(encoding="utf-8")) == doc


@pytest.mark.parametrize(
    ("terms_ref", "expected_license"),
    [
        ("CC-BY-4.0", "https://spdx.org/licenses/CC-BY-4.0.html"),
        ("CC0-1.0", "https://spdx.org/licenses/CC0-1.0.html"),
        ("CC-BY-NC-4.0", "https://spdx.org/licenses/CC-BY-NC-4.0.html"),
        ("CC-BY-NC-SA-4.0", "https://spdx.org/licenses/CC-BY-NC-SA-4.0.html"),
        ("MIT", "https://spdx.org/licenses/MIT.html"),
        ("conflict: CC-BY-4.0 / CC-BY-NC-4.0", "conflict: CC-BY-4.0 / CC-BY-NC-4.0"),
        ("unknown", "unknown"),
        ("per clip in reports.license", "per clip in reports.license"),
    ],
)
def test_export_croissant_license_mapping(tmp_path, terms_ref, expected_license):
    b = Builder(tmp_path / "pkg", "lic_demo", "https://example.org/lic", ["cat"], terms=terms_ref)
    b.subject("c1", "row:1")
    pkg = b.finish()
    doc = export_croissant(pkg.root)
    assert doc["license"] == expected_license


def test_signal_sha256_riff_metadata_mutation_caught_end_to_end(tmp_path):
    """Case 1: Mutated RIFF/LIST metadata chunk changes file sha256 but preserves signal_sha256."""
    t = np.arange(800, dtype=np.float64) / 8000.0
    pcm = np.round(12000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<i2").tobytes()
    wav_orig = _make_wav(pcm, rate=8000, channels=1)
    wav_meta = _append_riff_info_chunk(wav_orig, b"INAM", "retagged-recording-copy")

    assert hashlib.sha256(wav_orig).hexdigest() != hashlib.sha256(wav_meta).hexdigest()

    r1, f1, w1, c1, p1 = _decode_wav(wav_orig)
    r2, f2, w2, c2, p2 = _decode_wav(wav_meta)
    assert (r1, f1, w1, c1, p1) == (r2, f2, w2, c2, p2)

    sig1 = signal_hash("audio", r1, c1, f"pcm_s{w1 * 8}le", p1)
    sig2 = signal_hash("audio", r2, c2, f"pcm_s{w2 * 8}le", p2)
    assert sig1 == sig2

    # End-to-end verification: OpenPAL builder catches cross-split duplicate via signal_sha256
    b = audio(tmp_path / "pkg", "riff_dup", "https://example.org/riff", "CC0-1.0", "dog")
    b.subject("d1", "loc:1", "train")
    b.subject("d2", "loc:2", "test")
    clip(b, "a1", "loc:1", wav_orig, "d1", labels={"context": "bark"})
    clip(b, "a2", "loc:2", wav_meta, "d2", labels={"context": "bark"})
    pkg = b.finish()
    assets = {row["asset_id"]: row for row in pkg.rows("assets")}
    assert assets["a1"]["sha256"] != assets["a2"]["sha256"]
    assert assets["a1"]["signal_sha256"] == assets["a2"]["signal_sha256"]
    report = pkg.validate()
    assert report["split_leakage"] == "FAIL"
    dups = json.loads((pkg.root / "metadata/duplicates.json").read_text(encoding="utf-8"))
    assert len(dups) == 1
    assert dups[0]["kind"] == "signal_sha256"
    assert dups[0]["across_splits"] is True


def test_signal_sha256_domain_separation_no_collisions():
    """Cases 2-4: Identical raw bytes under different rate, channel layout, or axis order never collide."""
    t = np.arange(800, dtype=np.float64) / 8000.0
    pcm = np.round(12000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<i2").tobytes()

    # Case 2: Same raw PCM bytes at 8000 Hz vs 16000 Hz
    wav_8k = _make_wav(pcm, rate=8000, channels=1)
    wav_16k = _make_wav(pcm, rate=16000, channels=1)
    assert hashlib.sha256(wav_8k).hexdigest() != hashlib.sha256(wav_16k).hexdigest()
    assert signal_hash("audio", 8000, 1, "pcm_s16le", pcm) != signal_hash(
        "audio", 16000, 1, "pcm_s16le", pcm
    )

    # Case 3: Same raw PCM bytes reshaped 1 ch x 800 fr vs 2 ch x 400 fr
    wav_1ch = _make_wav(pcm, rate=8000, channels=1)
    wav_2ch = _make_wav(pcm, rate=8000, channels=2)
    r1, f1, _, c1, p1 = _decode_wav(wav_1ch)
    r2, f2, _, c2, p2 = _decode_wav(wav_2ch)
    assert (r1, f1, c1) == (8000, 800, 1)
    assert (r2, f2, c2) == (8000, 400, 2)
    assert p1 == p2
    assert hashlib.sha256(wav_1ch).hexdigest() != hashlib.sha256(wav_2ch).hexdigest()
    assert signal_hash("audio", 8000, 1, "pcm_s16le", p1) != signal_hash(
        "audio", 8000, 2, "pcm_s16le", p2
    )

    # Case 4: Same IMU payload bytes with swapped axis order ("x","y","z") vs ("z","y","x")
    rng = np.random.default_rng(7)
    imu = rng.normal(size=(100, 3)).astype("<f8")
    raw_imu_bytes = imu.tobytes()
    pq_xyz = _write_imu_parquet_bytes(imu, ("x", "y", "z"))
    pq_zyx = _write_imu_parquet_bytes(imu, ("z", "y", "x"))
    assert hashlib.sha256(pq_xyz).hexdigest() != hashlib.sha256(pq_zyx).hexdigest()
    assert signal_hash(
        "imu", 100, 3, "float64", raw_imu_bytes, axes=("x", "y", "z")
    ) != signal_hash("imu", 100, 3, "float64", raw_imu_bytes, axes=("z", "y", "x"))


def test_signal_sha256_exact_hash_sensitivity_boundaries():
    """Cases 5-9: Controlled exact-hash limitations for trim, LSB, float rounding, resample, and units."""
    t = np.arange(800, dtype=np.float64) / 8000.0
    samples = np.round(12000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<i2")
    pcm = samples.tobytes()
    wav_base = _make_wav(pcm, rate=8000, channels=1)
    file_base = hashlib.sha256(wav_base).hexdigest()
    sig_base = signal_hash("audio", 8000, 1, "pcm_s16le", pcm)

    # Case 5: 1-sample trim (800 -> 799 frames)
    pcm_trim = samples[:-1].tobytes()
    wav_trim = _make_wav(pcm_trim, rate=8000, channels=1)
    assert hashlib.sha256(wav_trim).hexdigest() != file_base
    assert signal_hash("audio", 8000, 1, "pcm_s16le", pcm_trim) != sig_base

    # Case 6: 1-LSB perturbation (+1 on a single int16 sample)
    samples_lsb = samples.copy()
    samples_lsb[400] = np.int16(int(samples_lsb[400]) + 1)
    pcm_lsb = samples_lsb.tobytes()
    wav_lsb = _make_wav(pcm_lsb, rate=8000, channels=1)
    assert hashlib.sha256(wav_lsb).hexdigest() != file_base
    assert signal_hash("audio", 8000, 1, "pcm_s16le", pcm_lsb) != sig_base

    # Case 7: float32 -> float64 rounding drift on IMU signal
    imu_t = np.linspace(0.1, 3.0, 300, dtype="<f8")
    imu_f64 = np.sin(imu_t).reshape(100, 3)
    imu_f32_roundtrip = imu_f64.astype("<f4").astype("<f8")
    assert np.max(np.abs(imu_f64 - imu_f32_roundtrip)) < 1e-7
    pq_f64 = _write_imu_parquet_bytes(imu_f64, ("x", "y", "z"))
    pq_f32rt = _write_imu_parquet_bytes(imu_f32_roundtrip, ("x", "y", "z"))
    assert hashlib.sha256(pq_f64).hexdigest() != hashlib.sha256(pq_f32rt).hexdigest()
    assert signal_hash(
        "imu", 100, 3, "float64", imu_f64.tobytes(), axes=("x", "y", "z")
    ) != signal_hash("imu", 100, 3, "float64", imu_f32_roundtrip.tobytes(), axes=("x", "y", "z"))

    # Case 8: Resampling 8000 Hz -> 16000 Hz
    t_16k = np.arange(1600, dtype=np.float64) / 16000.0
    resampled = np.round(np.interp(t_16k, t, samples.astype(np.float64))).astype("<i2")
    pcm_16k = resampled.tobytes()
    wav_resamp = _make_wav(pcm_16k, rate=16000, channels=1)
    assert hashlib.sha256(wav_resamp).hexdigest() != file_base
    assert signal_hash("audio", 16000, 1, "pcm_s16le", pcm_16k) != sig_base

    # Case 9: Unit conversion g -> m/s^2 (x 9.80665)
    imu_ms2 = imu_f64 * 9.80665
    pq_ms2 = _write_imu_parquet_bytes(imu_ms2, ("x", "y", "z"))
    assert hashlib.sha256(pq_ms2).hexdigest() != hashlib.sha256(pq_f64).hexdigest()
    assert signal_hash(
        "imu", 100, 3, "float64", imu_ms2.tobytes(), axes=("x", "y", "z")
    ) != signal_hash("imu", 100, 3, "float64", imu_f64.tobytes(), axes=("x", "y", "z"))


def test_union_cross_package_license_conflict(tmp_path):
    """Cross-package merge flags identical audio shared across MIT (PASS) and BY-NC-SA (RESTRICTED)."""
    from openpal_core.union import merge, validate_union
    from openpal_etl.audio import audio, clip

    pcm = np.arange(800, dtype="<i2").tobytes()
    shared_wav = _make_wav(pcm, rate=8000, channels=1)

    b_mit = audio(tmp_path / "pkg_mit", "pkg_mit", "https://example.org/mit", "MIT", "dog")
    b_mit.subject("d1", "loc:1", "train")
    clip(b_mit, "a1", "loc:1", shared_wav, "d1", labels={"context": "bark"})
    p_mit = b_mit.finish()

    b_nc = audio(tmp_path / "pkg_nc", "pkg_nc", "https://example.org/nc", "CC-BY-NC-SA-4.0", "dog")
    b_nc.subject("d2", "loc:2", "train")
    clip(b_nc, "a2", "loc:2", shared_wav, "d2", labels={"context": "bark"})
    p_nc = b_nc.finish()

    union_path = tmp_path / "union.json"
    rep = merge([p_mit.root, p_nc.root], union_path)
    assert rep["license_conflicts"] >= 1
    stored = json.loads(union_path.read_text(encoding="utf-8"))
    assert len(stored["license_conflicts"]) == rep["license_conflicts"]
    lics = stored["license_conflicts"][0]["licenses"]
    assert lics["pkg_mit"]["rights_provenance"] == "declared_only"
    assert lics["pkg_mit"]["commercial_use"] == "WARNING"
    assert lics["pkg_nc"]["commercial_use"] == "RESTRICTED"

    _, val_rep = validate_union(union_path)
    assert val_rep["license_conflicts"] == rep["license_conflicts"]


def test_v011_sparse_clinical_timezone_and_rights_provenance(tmp_path):
    """v0.1.1 sparse clinical event fields, session/event tz_offset_min, and rights_provenance."""
    b = Builder(
        tmp_path / "clin_v011",
        "vet_longitudinal",
        "https://example.org/vet_longitudinal",
        ["dog", "cat"],
        terms="CC-BY-4.0",
        access="public",
    )
    assert b.meta["protocol_version"] == "0.1.1"
    assert b.meta["rights_provenance"] == "declared_only"

    b.subject("p1", "visit:1", "train")
    b.session("s1", "p1", "visit:1", session_start_utc="2025-03-15T14:00:00Z", tz_offset_min=-300)
    b.session("s2", "p1", "visit:2", session_start_utc="2025-03-16T08:00:00Z", tz_offset_min=None)

    b.event(
        None,
        "p1",
        "s1",
        "lab:1",
        None,
        None,
        "lab",
        "glucose",
        event_time_utc="2025-03-15T14:15:00Z",
        tz_offset_min=-300,
        numeric_value=108,
        unit="mg/dL",
        annotation_source="human",
    )
    b.event(
        None,
        "p1",
        "s2",
        "obs:1",
        None,
        None,
        "clinical_note",
        "alert",
        event_time_utc="2025-03-16T08:30:00+09:00",
        tz_offset_min=540,
        annotation_source="model",
    )
    pkg = b.finish()
    rep = pkg.validate()
    assert rep["schema"] == "PASS"
    assert rep["rights_provenance"] == "declared_only"
    assert pkg.table("events").schema.field("numeric_value").type == pa.float64()
    ev_rows = pkg.rows("events")
    assert ev_rows[0]["numeric_value"] == 108.0
    assert ev_rows[0]["unit"] == "mg/dL"
    assert ev_rows[0]["annotation_source"] == "human"
    assert ev_rows[0]["tz_offset_min"] == -300
    assert ev_rows[1]["numeric_value"] is None
    assert ev_rows[1]["unit"] is None
    assert ev_rows[1]["annotation_source"] == "model"

    # Explicit verified_primary and unknown defaults
    b_ver = Builder(
        tmp_path / "ver_pkg",
        "verified_demo",
        "https://example.org/ver",
        ["dog"],
        terms="CC0-1.0",
        access="public",
        rights_provenance="verified_primary",
    )
    b_ver.subject("d1", "row:1")
    p_ver = b_ver.finish()
    assert p_ver.manifest["rights_provenance"] == "verified_primary"
    assert p_ver.validate()["rights_provenance"] == "verified_primary"

    b_unk = Builder(tmp_path / "unk_pkg", "unk_demo", "https://example.org/unk", ["dog"])
    b_unk.subject("d1", "row:1")
    p_unk = b_unk.finish()
    assert p_unk.manifest["rights_provenance"] == "unknown"
    assert p_unk.validate()["rights_provenance"] == "unknown"

    # Invalid values fail with structured ValidationError codes
    b_bad = Builder(tmp_path / "bad_pkg", "bad", "https://example.org/bad", ["dog"])
    b_bad.subject("d1", "row:1")
    for bad_tz in (-721, 841, True, 30.5):
        with pytest.raises(ValidationError) as ei:
            b_bad.session(f"s_{bad_tz}", "d1", "row:1", tz_offset_min=bad_tz)
        assert ei.value.code == "INVALID_TZ_OFFSET"
    with pytest.raises(ValidationError) as ei:
        b_bad.event(None, "d1", None, "e:1", None, None, "lab", "x", event_time_utc="not-a-date")
    assert ei.value.code == "INVALID_TIMESTAMP"
    with pytest.raises(ValidationError) as ei:
        b_bad.event(None, "d1", None, "e:2", None, None, "lab", "x", numeric_value=float("nan"))
    assert ei.value.code == "INVALID_NUMERIC"
    with pytest.raises(ValidationError) as ei:
        b_bad.event(None, "d1", None, "e:3", None, None, "lab", "x", unit="   ")
    assert ei.value.code == "INVALID_UNIT"
    with pytest.raises(ValidationError) as ei:
        b_bad.event(None, "d1", None, "e:4", None, None, "lab", "x", annotation_source="crowd")
    assert ei.value.code == "INVALID_ANNOTATION_SOURCE"
    with pytest.raises(ValidationError) as ei:
        Builder(
            tmp_path / "bad_rp",
            "bad_rp",
            "https://example.org/bad_rp",
            ["dog"],
            rights_provenance="self_certified",
        )
    assert ei.value.code == "INVALID_RIGHTS_PROVENANCE"

    # Backward compatibility: v0.1.0 manifests without rights_provenance validate cleanly
    # and yield commercial_use=WARNING (not PASS) for permissive SPDX tags.
    man_path = p_ver.root / "metadata/manifest.json"
    m_leg = json.loads(man_path.read_text(encoding="utf-8"))
    m_leg["protocol_version"] = "0.1.0"
    m_leg.pop("rights_provenance", None)
    m_leg["release_id"] = fingerprint({k: v for k, v in m_leg.items() if k != "release_id"})
    man_path.write_text(json.dumps(m_leg, indent=2), encoding="utf-8")
    rep_leg = Package(p_ver.root).validate()
    assert rep_leg["schema"] == "PASS"
    assert rep_leg["rights_provenance"] == "declared_only"
    assert rep_leg["commercial_use"] == "WARNING"


def test_v011_keep_eval_drop_train_priority_dedup(tmp_path):
    """keep_eval_drop_train preserves eval splits on identical duplicates but drops conflicts."""
    import yaml
    from openpal_loader import load_dataset

    # Direct unit checks on exclusions()
    groups_identical_train_test = [
        {
            "kind": "signal_sha256",
            "value": "h1",
            "records": ["p/train_dup", "p/test_keep"],
            "across_splits": True,
            "conflicts": [],
        },
        {
            "kind": "signal_sha256",
            "value": "h2",
            "records": ["p/val_drop", "p/test_keep2"],
            "across_splits": True,
            "conflicts": [],
        },
        {
            "kind": "signal_sha256",
            "value": "h3",
            "records": ["p/train_c", "p/test_c"],
            "across_splits": True,
            "conflicts": ["context"],
        },
    ]
    split_map = {
        "p/train_dup": "train",
        "p/test_keep": "test",
        "p/val_drop": "val",
        "p/test_keep2": "test",
        "p/train_c": "train",
        "p/test_c": "test",
    }
    assert exclusions(groups_identical_train_test) == [
        "p/test_c",
        "p/test_keep",
        "p/test_keep2",
        "p/train_c",
        "p/train_dup",
        "p/val_drop",
    ]
    assert exclusions(
        groups_identical_train_test, policy="keep_eval_drop_train", splits=split_map
    ) == ["p/test_c", "p/train_c", "p/train_dup", "p/val_drop"]

    # End-to-end task validation + dataset loading with keep_eval_drop_train
    pcm_dup = np.full(16, 42, dtype="<i2").tobytes()
    pcm_uniq = np.full(16, 99, dtype="<i2").tobytes()
    b = audio(tmp_path / "pkg_keep", "catmeows", "https://example.org/cm", "CC-BY-4.0", "cat")
    b.subject("01", "loc:1", "train")
    b.subject("02", "loc:2", "train")
    b.subject("03", "loc:3", "test")
    clip(b, "tr_dup", "loc:1", _make_wav(pcm_dup), "01", labels={"context": "brushing"})
    clip(b, "tr_ok", "loc:2", _make_wav(pcm_uniq), "02", labels={"context": "isolation"})
    clip(b, "te_keep", "loc:3", _make_wav(pcm_dup), "03", labels={"context": "brushing"})
    pkg = b.finish()

    base_task = {
        "task": "cat_context_test",
        "version": 1,
        "dataset": ["catmeows"],
        "input": {"modality": "audio", "sampling_rate": 8000},
        "target": {
            "type": "classification",
            "label": "context",
            "classes": ["brushing", "waiting for food", "isolation"],
        },
        "split": {"strategy": "predefined", "group_by": "animal_ref"},
        "deduplication": {"policy": "drop_cross_split_and_conflicts"},
    }
    conservative_yaml = tmp_path / "conservative.yaml"
    conservative_yaml.write_text(yaml.safe_dump(base_task), encoding="utf-8")
    # Conservative policy drops both tr_dup and te_keep -> empties test split -> FAIL
    rep_cons = pkg.validate(conservative_yaml)
    assert rep_cons["excluded_assets"] == ["catmeows/te_keep", "catmeows/tr_dup"]
    assert rep_cons["task"] == "FAIL"

    # keep_eval_drop_train drops ONLY tr_dup -> test split survives -> PASS!
    keep_task = {**base_task, "deduplication": {"policy": "keep_eval_drop_train"}}
    keep_yaml = tmp_path / "keep_eval.yaml"
    keep_yaml.write_text(yaml.safe_dump(keep_task), encoding="utf-8")
    rep_keep = pkg.validate(keep_yaml)
    assert rep_keep["excluded_assets"] == ["catmeows/tr_dup"]
    assert rep_keep["task"] == "PASS"
    ds_train = load_dataset(pkg.root, keep_yaml, "train")
    ds_test = load_dataset(pkg.root, keep_yaml, "test")
    assert ds_train.ids == ["catmeows/tr_ok"]
    assert ds_test.ids == ["catmeows/te_keep"]

    # Label-conflicting duplicate across train/test STILL drops BOTH under keep_eval_drop_train
    b_conf = audio(tmp_path / "pkg_conf", "catmeows", "https://example.org/cm", "CC-BY-4.0", "cat")
    b_conf.subject("01", "loc:1", "train")
    b_conf.subject("02", "loc:2", "train")
    b_conf.subject("03", "loc:3", "test")
    clip(b_conf, "tr_dup", "loc:1", _make_wav(pcm_dup), "01", labels={"context": "brushing"})
    clip(b_conf, "tr_ok", "loc:2", _make_wav(pcm_uniq), "02", labels={"context": "isolation"})
    clip(b_conf, "te_conf", "loc:3", _make_wav(pcm_dup), "03", labels={"context": "isolation"})
    pkg_conf = b_conf.finish()
    rep_conf = pkg_conf.validate(keep_yaml)
    assert rep_conf["excluded_assets"] == ["catmeows/te_conf", "catmeows/tr_dup"]
    assert rep_conf["task"] == "FAIL"

    # Cross-package union with keep_eval_drop_train drops train duplicate and keeps test duplicate
    b_u1 = audio(tmp_path / "u_one", "u_one", "https://example.org/u1", "CC-BY-4.0", "cat")
    b_u1.subject("01", "loc:1", "train")
    b_u1.subject("02", "loc:2", "train")
    clip(b_u1, "tr_dup", "loc:1", _make_wav(pcm_dup), "01", labels={"context": "brushing"})
    clip(b_u1, "tr_ok", "loc:2", _make_wav(pcm_uniq), "02", labels={"context": "isolation"})
    p_u1 = b_u1.finish()

    b_u2 = audio(tmp_path / "u_two", "u_two", "https://example.org/u2", "CC-BY-4.0", "cat")
    b_u2.subject("03", "loc:3", "train")
    b_u2.subject("04", "loc:4", "test")
    clip(
        b_u2,
        "tr_u2",
        "loc:3",
        _make_wav(np.full(16, 77, dtype="<i2").tobytes()),
        "03",
        labels={"context": "isolation"},
    )
    clip(b_u2, "te_keep", "loc:4", _make_wav(pcm_dup), "04", labels={"context": "brushing"})
    p_u2 = b_u2.finish()

    union_path = tmp_path / "union_keep.json"
    openpal.merge([p_u1.root, p_u2.root], union_path)
    union_task = {**keep_task, "dataset": ["u_one", "u_two"]}
    union_yaml = tmp_path / "union_keep.yaml"
    union_yaml.write_text(yaml.safe_dump(union_task), encoding="utf-8")
    _, u_rep = openpal.validate_union(union_path, union_yaml)
    assert u_rep["task"] == "PASS"
    assert u_rep["excluded_assets"] == ["u_one/tr_dup"]


def test_v011_code_field_slash_rejection_and_raw_label_slash_allowed(tmp_path):
    """codes.field rejects '/' (INVALID_CODE_FIELD) while raw_label allows '/' (e.g. Bark/yelp)."""
    b = Builder(tmp_path / "slash_ok", "slash_demo", "https://example.org/s", ["dog"])
    b.subject("d1", "row:1")
    with pytest.raises(ValidationError) as ei:
        b.event(None, "d1", None, "row:1", None, None, "bad/field", "Bark")
    assert ei.value.code == "INVALID_CODE_FIELD"

    # raw_label containing '/' is valid and unambiguously invertible via partition("/")
    b.event(None, "d1", None, "row:1", None, None, "vocalization", "Bark/yelp")
    pkg = b.finish()
    assert pkg.validate()["schema"] == "PASS"
    code_row = pkg.rows("codes")[0]
    assert code_row["code"] == "vocalization/Bark/yelp"
    assert code_row["code"].partition("/") == ("vocalization", "/", "Bark/yelp")

    # Tampered codes.parquet with '/' in field is caught by validate()
    codes_path = pkg.root / "metadata/codes.parquet"
    t = pq.read_table(codes_path).to_pylist()
    t[0]["field"] = "voc/sub"
    t[0]["code"] = "voc/sub/Bark/yelp"
    pq.write_table(pa.Table.from_pylist(t), codes_path)
    ev_path = pkg.root / "data/events/part-0.parquet"
    ev = pq.read_table(ev_path).to_pylist()
    ev[0]["code"] = "voc/sub/Bark/yelp"
    pq.write_table(pa.Table.from_pylist(ev), ev_path)
    man_path = pkg.root / "metadata/manifest.json"
    m = json.loads(man_path.read_text(encoding="utf-8"))
    m["files"]["metadata/codes.parquet"] = digest(codes_path)
    m["files"]["data/events/part-0.parquet"] = digest(ev_path)
    m["release_id"] = fingerprint({k: v for k, v in m.items() if k != "release_id"})
    man_path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    with pytest.raises(ValidationError) as ei2:
        Package(pkg.root).validate()
    assert ei2.value.code == "INVALID_CODE_FIELD"


def test_v011_spdx_bsd_variants_and_signal_hash_test_vectors(tmp_path):
    """Verify exact SPDX BSD IDs vs bare 'BSD', and pinned signal_sha256 test vectors."""
    assert classify_commercial_use("BSD-2-Clause") == "PASS"
    assert classify_commercial_use("BSD-3-Clause") == "PASS"
    assert classify_commercial_use("BSD-3-Clause-Clear") == "PASS"
    assert classify_commercial_use("MIT", "verified_primary") == "PASS"
    assert classify_commercial_use("MIT", "declared_only") == "WARNING"
    assert classify_commercial_use("MIT", "unknown") == "WARNING"
    assert classify_commercial_use("CC-BY-NC-4.0", "verified_primary") == "RESTRICTED"
    assert classify_commercial_use("BSD") == "UNKNOWN"

    b = Builder(
        tmp_path / "bsd_clear",
        "bsd_demo",
        "https://example.org/bsd",
        ["dog"],
        terms="BSD-3-Clause-Clear",
    )
    b.subject("d1", "row:1")
    pkg = b.finish()
    assert export_croissant(pkg.root)["license"] == (
        "https://spdx.org/licenses/BSD-3-Clause-Clear.html"
    )

    # Fixed normative release_id test vector for protocol_version 0.1.1
    expected_release_id_011 = "61b8f4e2a8ee1f6f7c854f57d7fb7154727e1ced9d292fce5ebc089efd143516"
    vec_obj = {"protocol_version": "0.1.1", "source_namespace": "demo", "species_scope": ["cat"]}
    assert (
        hashlib.sha256(
            b'{"protocol_version":"0.1.1","source_namespace":"demo","species_scope":["cat"]}'
        ).hexdigest()
        == expected_release_id_011
    )
    assert fingerprint(vec_obj) == expected_release_id_011

    # Fixed normative signal_sha256 test vectors (8 zero bytes = 4 mono 16-bit PCM frames)
    expected_pcm = "bf2397da23ec5490fa7e142e2f62ce26e1fbf6b508a3283b46612aedbe5efc81"
    expected_int16 = "d991d72bf3e32f2eb5a865b07d1d41c7a6a548c2fe8c3f834030f41933e735f3"
    assert (
        hashlib.sha256(b"openpal-signal-v1|audio|8000|1|pcm_s16le|\x00" + b"\x00" * 8).hexdigest()
        == expected_pcm
    )
    assert signal_hash("audio", 8000, 1, "pcm_s16le", b"\x00" * 8) == expected_pcm
    assert (
        hashlib.sha256(b"openpal-signal-v1|audio|8000|1|int16|\x00" + b"\x00" * 8).hexdigest()
        == expected_int16
    )
    assert signal_hash("audio", 8000, 1, "int16", b"\x00" * 8) == expected_int16
    assert expected_pcm != expected_int16


def test_observed_minutes_validation(tmp_path):
    """Optional observed_minutes must be a non-negative integer bounded by interval duration."""
    from openpal_core import digest

    def _make_pkg(name, obs_val):
        b = Builder(
            tmp_path / name,
            "obs_demo",
            "https://example.org/obs",
            ["cat"],
            terms="CC0-1.0",
            access="public",
            rights_provenance="verified_primary",
        )
        b.meta.update(
            clock="day start",
            offset_unit="seconds",
            time_role="sampling",
            time_precision="minute",
        )
        b.subject("c1", "src:1", split="train")
        b.session("s1", "c1", "src:1")
        uri = "assets/raw/s1.parquet"
        raw_p = b.root / uri
        raw_p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"activity": [1.0] * 1440}), raw_p)
        b.add(
            "assets",
            "s1",
            "src:1",
            asset_id="s1",
            subject_id="c1",
            session_id="s1",
            uri=uri,
            sha256=digest(raw_p),
            modality="activity",
            frames=1440,
            sample_rate=1 / 60,
        )
        b.event(
            "s1", "c1", "s1", "src:1/d1", 0, 86400, "activity", "daily", observed_minutes=obs_val
        )
        return b.finish()

    for bad_val in (-1, 1441, True):
        pkg = _make_pkg(f"obs_bad_{bad_val}", bad_val)
        with pytest.raises(ValidationError) as exc:
            pkg.validate()
        assert exc.value.code == "INVALID_OBSERVED_MINUTES"

    pkg_ok = _make_pkg("obs_ok", 1440)
    assert pkg_ok.validate()["commercial_use"] == "PASS"


def test_dogmove_default_provenance_passes_commercial(tmp_path):
    """DogMove adapter emits verified_primary provenance by default so commercial checks PASS."""
    import io
    from zipfile import ZipFile

    from openpal_etl import build

    raw = tmp_path / "dm_raw"
    raw.mkdir()
    (raw / "DogInfo.csv").write_text(
        "DogID,Breed,Weight,AgeMonths,Gender\n1,Mix,20,36,M\n", encoding="utf-8"
    )
    csv_buf = io.StringIO()
    cols = [
        "DogID",
        "TestNum",
        "t_sec",
        "ABack_x",
        "ABack_y",
        "ABack_z",
        "ANeck_x",
        "ANeck_y",
        "ANeck_z",
        "GBack_x",
        "GBack_y",
        "GBack_z",
        "GNeck_x",
        "GNeck_y",
        "GNeck_z",
        "Task",
        "Behavior_1",
        "Behavior_2",
        "Behavior_3",
        "PointEvent",
    ]
    csv_buf.write(",".join(cols) + "\n")
    for i in range(250):
        vals = (
            ["1", "1", f"{i / 100:.2f}"]
            + ["0.1"] * 12
            + ["Task walk", "Walking", "<undefined>", "<undefined>", "<undefined>"]
        )
        csv_buf.write(",".join(vals) + "\n")
    with ZipFile(raw / "DogMoveData_csv_format.zip", "w") as z:
        z.writestr("DogMoveData.csv", csv_buf.getvalue())
    splits_p = tmp_path / "dm_splits.json"
    splits_p.write_text('{"splits":{"train":["1"]}}', encoding="utf-8")
    pkg = build("dogmove", raw, tmp_path / "dm_pkg", split_file=splits_p)
    rep = pkg.validate()
    assert rep["rights_provenance"] == "verified_primary"
    assert rep["commercial_use"] == "PASS"
