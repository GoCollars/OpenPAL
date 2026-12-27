import io
import json
import wave
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import yaml
from openpal_core import Builder, Package, inside
from openpal_core.cli import main
from openpal_core.union import merge, open_union
from openpal_core.validation import read_task
from openpal_etl import ADAPTERS, build
from openpal_loader import load_dataset

TASKS = Path(__file__).parents[1] / "tasks"
AUDIO = TASKS / "cat_context.yaml"
IMU = TASKS / "dog_behavior.yaml"


def wav(value):
    out = io.BytesIO()
    with wave.open(out, "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", ""))
        stream.writeframes(np.full(16, value, dtype="<i2").tobytes())
    return out.getvalue()


def cats(raw, duplicate=False, roster=True):
    raw.mkdir()
    with ZipFile(raw / "dataset.zip", "w") as z:
        z.writestr("B_01_EU_FN_A_101.wav", wav(42))
        z.writestr("I_02_EU_FN_B_101.wav", wav(42 if duplicate else 43))
        z.writestr("F_03_EU_FN_C_101.wav", wav(44))
    roster_path = raw / "splits.json"
    roster_path.write_text(json.dumps({"splits": {"train": ["01", "03"], "test": ["02"]}}))
    return build("catmeows", raw, raw / "pkg", split_file=roster_path if roster else None)


def test_cli_adapters(capsys):
    assert main(["adapters"]) == 0
    assert json.loads(capsys.readouterr().out) == sorted(ADAPTERS)


def test_cli_build_and_merge_through_link(tmp_path, capsys):
    storage = tmp_path / "drive" / "data"
    storage.mkdir(parents=True)
    link = tmp_path / "data"
    try:
        link.symlink_to(storage, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows runner cannot create symbolic links")
        raise
    raw = tmp_path / "raw"
    reference = cats(raw)
    out = link / "cats"
    args = ["build", "catmeows", "--raw", str(raw), "--out", str(out)]
    assert main([*args, "--splits", str(raw / "splits.json")]) == 0
    assert json.loads(capsys.readouterr().out) == reference.info()
    assert Package(out).manifest == reference.manifest
    assert main(["validate", str(out), "--task", str(AUDIO), "--strict"]) == 0
    union = link / "union.json"
    assert main(["merge", str(out), "--out", str(union)]) == 0
    assert json.loads(union.read_text())["members"][0]["path"] == "cats"
    assert main(["validate", str(storage / "union.json")]) == 0


def test_round_trip_and_corruption(tmp_path):
    p = cats(tmp_path / "raw")
    assert p.info()["rows"]["events"] == 3
    assert p.rows("entities")[0]["subject_id"] == "01"
    assert main(["validate", str(p.root), "--strict", "--task", str(AUDIO)]) == 0
    ds = load_dataset(p.root, AUDIO, "test")
    x, y = ds[0]
    assert y == 2 and x.shape == (1, 16) and x.dtype == np.float32
    np.testing.assert_array_equal(x, 43 / 32768)
    second = build(
        "catmeows", p.root.parent, tmp_path / "copy", split_file=p.root.parent / "splits.json"
    )
    assert p.manifest == second.manifest
    with pytest.raises(FileExistsError):
        build("catmeows", tmp_path, p.root)
    (p.root / p.rows("assets")[0]["uri"]).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Integrity"):
        p.validate()


def test_exclusions(tmp_path):
    p = cats(tmp_path / "raw", duplicate=True)
    report = p.validate(AUDIO)
    assert report["split_leakage"] == "FAIL" and report["label_conflict"] == "WARNING"
    assert len(report["excluded_assets"]) == 2
    assert report["task"] == "FAIL"
    with pytest.raises(ValueError, match="Strict task"):
        load_dataset(p.root, AUDIO, "test")
    assert len(p.rows("assets")) == 3


def test_unknown_and_commercial(tmp_path):
    p = cats(tmp_path / "raw", roster=False)
    assert main(["validate", str(p.root)]) == 0
    assert main(["validate", str(p.root), "--task", str(AUDIO), "--strict"]) == 1
    task = tmp_path / "commercial.yaml"
    task.write_text(AUDIO.read_text() + "\nuse: commercial\n")
    assert cats(tmp_path / "other").validate(task)["task"] == "FAIL"


def test_union(tmp_path):
    p = cats(tmp_path / "first")
    with ZipFile(tmp_path / "extras.zip", "w") as z:
        z.writestr("extra.wav", wav(42))
    q = build("catmeows_extras", tmp_path, tmp_path / "extra")
    dest = tmp_path / "union.json"
    result = merge([p.root, p.root, q.root], dest)
    assert result["members"] == 2 and result["groups"] == 2
    assert len(open_union(dest)) == 2
    r = cats(tmp_path / "changed", duplicate=True)
    with pytest.raises(ValueError, match="snapshot"):
        merge([p.root, r.root], tmp_path / "out")
    dest.write_text(dest.read_text().replace(p.manifest["release_id"], "wrong"))
    with pytest.raises(ValueError, match="membership"):
        open_union(dest)


def test_invalid_inputs(tmp_path):
    with pytest.raises(ValueError):
        inside(tmp_path, "../escape")
    bad = tmp_path / "task.yaml"
    bad.write_text(IMU.read_text().replace("fit_on: train", "fit_on: test"))
    with pytest.raises(ValueError, match="training-set"):
        read_task(bad)
    b = Builder(tmp_path / "build", "fixture", "test", ["dog"])
    b.subject("1", "row1", "test")
    with pytest.raises(ValueError):
        b.subject("1", "row2", "train")
    b.session("s", "1", "row1")
    with pytest.raises(ValueError):
        b.session("s", "2", "row2")
    p = b.finish()
    path = p.root / "metadata/manifest.json"
    path.write_text(path.read_text().replace('"fixture"', '"changed"'))
    with pytest.raises(ValueError, match="digest"):
        Package(p.root).validate()


def test_dogmove(tmp_path):
    task = tmp_path / "dog.yaml"
    spec = read_task(IMU)
    spec["target"]["classes"] = ["Walking", "Standing"]
    task.write_text(yaml.safe_dump(spec))
    (tmp_path / "DogInfo.csv").write_text("DogID,Breed\n01,X\n02,Y\n")
    roster = tmp_path / "splits.json"
    roster.write_text('{"splits":{"train":["01"],"test":["02"]}}')
    columns = [f"{sensor}{loc}_{a}" for sensor in "AG" for loc in ("Back", "Neck") for a in "xyz"]
    lines = [
        ",".join(
            [
                "DogID",
                "TestNum",
                "t_sec",
                *columns,
                "Task",
                "Behavior_1",
                "Behavior_2",
                "Behavior_3",
                "PointEvent",
            ]
        )
    ]
    for sid in ["01", "02"]:
        for i in range(400):
            v = i + int(sid) * 300
            other = "Standing" if i == 201 else "<undefined>"
            lines.append(
                ",".join(
                    [
                        sid,
                        "1",
                        str(i / 100),
                        *[str(v + k) for k in range(12)],
                        "task",
                        "Walking",
                        other,
                        "<undefined>",
                        "<undefined>",
                    ]
                )
            )
    with ZipFile(tmp_path / "DogMoveData_csv_format.zip", "w") as z:
        z.writestr("DogMoveData.csv", "\n".join(lines))
    dest = tmp_path / "pkg"
    args = ["build", "dogmove", "--raw", str(tmp_path), "--out", str(dest)]
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert not dest.exists()
    assert main([*args, "--splits", str(roster)]) == 0
    p = Package(dest)
    assert p.manifest["source_rows"] == 800
    train, test = (load_dataset(p.root, task, s) for s in ("train", "test"))
    assert test.stats == train.stats
    assert len(test) == len(train) == 1
    assert train[0][0].shape == (6, 96)
    np.testing.assert_allclose(train[0][0].mean(axis=1), 0, atol=1e-5)
    assert test[0][0].mean() > 3


def test_cross_package_exclusions(tmp_path):
    from openpal_etl.audio import audio, clip

    roots = []
    for name, values in [("one", [1, 2, 3]), ("two", [4, 5, 1])]:
        b = audio(tmp_path / name, name, "test", "unknown")
        for i, v in enumerate(values):
            sid = str(i)
            b.subject(sid, sid, "train" if i < 2 else "test")
            clip(b, sid, sid, wav(v), sid, labels={"context": "isolation"})
        roots.append(b.finish().root)
    # A duplicate across train/test would remove the only test sample for 'two'.
    union = tmp_path / "combined.json"
    merge(roots, union)
    task = tmp_path / "both.yaml"
    task.write_text(AUDIO.read_text().replace("[catmeows]", "[one,two]"))
    assert main(["validate", str(union), "--task", str(task), "--strict"]) == 1
    with pytest.raises(ValueError, match="Strict task"):
        load_dataset(union, task, "train")


def test_union_retains_auditable_examples(tmp_path):
    from openpal_etl.audio import audio, clip

    roots = []
    for name, values in [("one", [1, 2, 3, 4]), ("two", [5, 6, 7, 1])]:
        b = audio(tmp_path / name, name, "test", "unknown")
        for i, v in enumerate(values):
            sid = str(i)
            b.subject(sid, sid, "train" if i < 2 else "test")
            clip(b, sid, sid, wav(v), sid, labels={"context": "isolation"})
        roots.append(b.finish().root)
    path = tmp_path / "merged.json"
    merge(roots, path)
    task = tmp_path / "both.yaml"
    task.write_text(AUDIO.read_text().replace("[catmeows]", "[one,two]"))
    train = load_dataset(path, task, "train")
    assert len(train) == 3
    assert train.excluded_assets == ["one/0", "two/3"]
    assert train.ids == ["one/1", "two/0", "two/1"]


def test_cat_roster_conflict(tmp_path):
    p = cats(tmp_path / "raw")
    roster = p.root.parent / "splits.json"
    roster.write_text('{"splits":{"train":["01","02","03"],"val":["01"]}}')
    with pytest.raises(ValueError, match="Overlapping"):
        build("catmeows", p.root.parent, tmp_path / "bad", split_file=roster)
    assert not (tmp_path / "bad").exists()


def test_builtin_tasks_and_rosters(tmp_path, monkeypatch, capsys):
    from openpal_core.presets import TASKS as presets
    from openpal_core.presets import split_path, task_path

    monkeypatch.chdir(tmp_path)
    assert main(["tasks"]) == 0
    assert json.loads(capsys.readouterr().out) == presets
    for name, adapter in presets.items():
        assert read_task(name)["dataset"] == [adapter]
        for path in (task_path(name), split_path(adapter, adapter)):
            assert path.read_bytes() == (TASKS / path.name).read_bytes()
    with pytest.raises(ValueError, match="does not match"):
        build("dogmove", tmp_path, tmp_path / "wrong", split_file="catmeows")
    assert not (tmp_path / "wrong").exists()
    custom = Path("cat_context")
    custom.write_text("not a task")
    assert read_task("cat_context") == read_task(AUDIO)
    with pytest.raises(ValueError, match="Incomplete"):
        read_task(custom)


def test_install_entry_points(tmp_path, monkeypatch):
    import openpal

    monkeypatch.chdir(tmp_path)
    p = cats(tmp_path / "raw")
    assert openpal.build is build and openpal.Package is Package
    assert main(["validate", str(p.root), "--task", "cat_context", "--strict"]) == 0
    ds = openpal.load_dataset(p.root, "cat_context", "train")
    assert len(ds) == 2 and ds[0][0].shape == (1, 16)


def test_v02_event_conflicts_spdx_inferred_and_validation_errors(tmp_path):
    import pyarrow.parquet as pq
    from openpal_core import ValidationError, fingerprint, signal_hash
    from openpal_loader import load_splits

    # 1. Domain-separated signal_hash prevents sample-rate confusion
    raw_pcm = np.full(16, 42, dtype="<i2").tobytes()
    assert signal_hash("audio", 8000, 1, "pcm_s16le", raw_pcm) != signal_hash(
        "audio", 16000, 1, "pcm_s16le", raw_pcm
    )

    # 2. Event-level conflict detection (W1): identical IMU signal, different Walk/Trot event labels
    b = Builder(
        tmp_path / "imu_conf",
        "dunford_sim",
        "test",
        ["cat"],
        terms="CC0-1.0",
        access="public",
        rights_provenance="verified_primary",
    )
    b.meta.update(
        clock="sample", time_role="sampling", offset_unit="seconds", time_precision="sample"
    )
    b.subject("c1", "loc", "train")
    b.session("s1", "c1", "loc", relative_day=0.0, animal_age_days=365.0)
    b.session("s2", "c1", "loc", relative_day=1.0, animal_age_days=366.0)
    sig = signal_hash(
        "imu", 40, 3, "float64", np.zeros((40, 3), dtype="<f8").tobytes(), axes=["x", "y", "z"]
    )
    for aid, lbl in (("a1", "Walk"), ("a2", "Trot")):
        uri = f"assets/raw/{aid}.bin"
        dest = b.root / uri
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(lbl.encode())  # distinct file bytes, identical signal_sha256!
        from openpal_core import digest

        b.add(
            "assets",
            aid,
            "loc",
            asset_id=aid,
            subject_id="c1",
            session_id="s1" if aid == "a1" else "s2",
            uri=uri,
            modality="imu",
            sample_rate=40,
            frames=40,
            sha256=digest(dest),
            signal_sha256=sig,
        )
        b.event(aid, "c1", "s1" if aid == "a1" else "s2", "loc", 0.0, 1.0, "behavior", lbl)
    pkg_conf = b.finish()
    rep = pkg_conf.validate()
    assert rep["label_conflict"] == "WARNING"
    assert rep["commercial_use"] == "PASS"
    dups = json.loads((pkg_conf.root / "metadata/duplicates.json").read_text())
    assert (
        len(dups) == 1
        and dups[0]["kind"] == "signal_sha256"
        and dups[0]["conflicts"] == ["event:behavior"]
    )

    # 3. SPDX commercial gate x rights_provenance (M2):
    # verified_primary + CC-BY-4.0 -> PASS; declared_only + MIT -> WARNING (blocked unless overridden);
    # NC -> RESTRICTED (always blocked even with override).
    from openpal_etl.audio import audio, clip

    b_comm = audio(tmp_path / "comm_ok", "catmeows", "test", "CC-BY-4.0", "cat")
    b_comm.meta["rights_provenance"] = "verified_primary"
    for idx, (sid, sp, lbl, val) in enumerate(
        [
            ("01", "train", "brushing", 1),
            ("02", "val", "waiting for food", 2),
            ("03", "test", "isolation", 3),
        ]
    ):
        b_comm.subject(sid, "loc", sp)
        clip(b_comm, f"a{idx}", "loc", wav(val), sid, labels={"context": lbl})
    pkg_comm = b_comm.finish()
    comm_yaml = tmp_path / "comm.yaml"
    comm_yaml.write_text(AUDIO.read_text() + "\nuse: commercial\n")
    rep_comm = pkg_comm.validate(comm_yaml)
    assert rep_comm["commercial_use"] == "PASS" and rep_comm["task"] == "PASS"
    # Verify load_splits validates once and matches load_dataset
    split_map = load_splits(pkg_comm.root, comm_yaml, ("train", "val", "test"))
    assert (
        len(split_map["train"]) == 1 and len(split_map["val"]) == 1 and len(split_map["test"]) == 1
    )

    # declared_only permissive SPDX -> WARNING, blocked without override, allowed with explicit override
    b_decl = audio(tmp_path / "comm_decl", "catmeows", "test", "MIT", "cat")
    for idx, (sid, sp, lbl, val) in enumerate(
        [
            ("01", "train", "brushing", 1),
            ("02", "val", "waiting for food", 2),
            ("03", "test", "isolation", 3),
        ]
    ):
        b_decl.subject(sid, "loc", sp)
        clip(b_decl, f"a{idx}", "loc", wav(val), sid, labels={"context": lbl})
    pkg_decl = b_decl.finish()
    rep_decl_strict = pkg_decl.validate(comm_yaml)
    assert rep_decl_strict["commercial_use"] == "WARNING" and rep_decl_strict["task"] == "FAIL"
    comm_ovr_yaml = tmp_path / "comm_ovr.yaml"
    comm_ovr_yaml.write_text(
        AUDIO.read_text() + "\nuse: commercial\nallow_declared_only_rights: true\n"
    )
    rep_decl_ovr = pkg_decl.validate(comm_ovr_yaml)
    assert rep_decl_ovr["commercial_use"] == "WARNING" and rep_decl_ovr["task"] == "PASS"

    # NC stays RESTRICTED and fails even with override
    b_nc = audio(tmp_path / "comm_nc", "catmeows", "test", "CC-BY-NC-4.0", "cat")
    b_nc.meta["rights_provenance"] = "verified_primary"
    for idx, (sid, sp, lbl, val) in enumerate(
        [
            ("01", "train", "brushing", 1),
            ("02", "val", "waiting for food", 2),
            ("03", "test", "isolation", 3),
        ]
    ):
        b_nc.subject(sid, "loc", sp)
        clip(b_nc, f"a{idx}", "loc", wav(val), sid, labels={"context": lbl})
    pkg_nc = b_nc.finish()
    rep_nc = pkg_nc.validate(comm_ovr_yaml)
    assert rep_nc["commercial_use"] == "RESTRICTED" and rep_nc["task"] == "FAIL"

    # 4. Inferred link_status + min_link_status gate (W5)
    b_inf = audio(tmp_path / "inf_ok", "catmeows", "test", "CC0-1.0", "cat")
    for idx, (sid, sp, lbl, val) in enumerate(
        [
            ("01", "train", "brushing", 1),
            ("02", "val", "waiting for food", 2),
            ("03", "test", "isolation", 3),
        ]
    ):
        b_inf.subject(sid, "loc", sp, link_status="inferred", link_method="deterministic_rule")
        clip(b_inf, f"a{idx}", "loc", wav(val), sid, labels={"context": lbl})
    pkg_inf = b_inf.finish()
    assert pkg_inf.validate()["animal_identity"] == "INFERRED"
    assert pkg_inf.validate(AUDIO)["task"] == "FAIL"
    inf_yaml = tmp_path / "inf.yaml"
    inf_spec = read_task(AUDIO)
    inf_spec["split"]["min_link_status"] = "inferred"
    inf_yaml.write_text(yaml.safe_dump(inf_spec))
    assert pkg_inf.validate(inf_yaml)["task"] == "PASS"

    # 5. Sparse waveform-free clinical event (W3) + structured ValidationError (T1)
    b_clin = Builder(
        tmp_path / "clin", "clin_demo", "test", ["cat"], terms="CC-BY-4.0", access="public"
    )
    b_clin.subject("c1", "loc")
    b_clin.session("v1", "c1", "loc", session_start_utc="2025-01-10", animal_age_days=730.0)
    b_clin.event(None, "c1", "v1", "loc", None, None, "diagnosis", "djd")
    pkg_clin = b_clin.finish()
    assert pkg_clin.validate()["schema"] == "PASS"

    # Missing warnings key raises structured ValidationError (not bare KeyError)
    man_path = pkg_clin.root / "metadata/manifest.json"
    m = json.loads(man_path.read_text())
    m.pop("warnings")
    m["release_id"] = fingerprint({k: v for k, v in m.items() if k != "release_id"})
    man_path.write_text(json.dumps(m))
    with pytest.raises(ValidationError) as ei:
        Package(pkg_clin.root).validate()
    assert ei.value.code == "MISSING_WARNINGS"

    # Zero-row table file rejected even with consistent digests (T1)
    b_zero = Builder(
        tmp_path / "zero", "zero_demo", "test", ["cat"], terms="CC0-1.0", access="public"
    )
    b_zero.subject("c1", "loc")
    pkg_z = b_zero.finish()
    ent_path = pkg_z.root / "data/entities.parquet"
    empty_t = pq.read_table(ent_path).slice(0, 0)
    pq.write_table(empty_t, ent_path)
    from openpal_core import digest

    mz = json.loads((pkg_z.root / "metadata/manifest.json").read_text())
    mz["tables"]["entities"]["rows"] = 0
    mz["files"]["data/entities.parquet"] = digest(ent_path)
    mz["release_id"] = fingerprint({k: v for k, v in mz.items() if k != "release_id"})
    (pkg_z.root / "metadata/manifest.json").write_text(json.dumps(mz))
    with pytest.raises(ValidationError) as ei2:
        Package(pkg_z.root).validate()
    assert ei2.value.code == "EMPTY_TABLE"
