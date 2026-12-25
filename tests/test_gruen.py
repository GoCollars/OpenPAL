"""Synthetic cohort, with no upstream names, identifiers or private mapping files."""

import json
from collections import Counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import rdata
from openpal_core import Package, digest
from openpal_core.cli import main
from openpal_etl import _gruen, build


def tables():
    raw, transformed = {}, {}
    minutes = np.arange(10080)
    for cohort, first, size in (("normal", 1, 15), ("fmpi", 16, 24), ("lowdose", 39, 57)):
        ids = np.arange(first, first + size)
        study = np.arange(1, size + 1)
        demo = pd.DataFrame(
            {
                "Cat.Number..MR.": ids,
                "Cat.number..from.study.": study,
                "Owner.surname": [f"private-owner-{max(2, i)}" for i in ids],
                "Age": 4,
                "Cat.Name": [f"private-cat-{i}" for i in ids],
                "TDJD.score": 0 if cohort == "normal" else 5,
            }
        )
        if cohort == "lowdose":
            demo.columns = [
                "cat.id",
                "cat.number",
                "owner.name",
                "cat.age",
                "cat.name",
                "TDJD.score",
            ]
            demo.loc[0, ["cat.age", "TDJD.score", "cat.name"]] = [7, 9, " PRIVATE-CAT-39 "]
        raw["demo_" + cohort] = demo
        transformed[cohort] = [None, None, None, demo.copy()]
        raw["data_" + cohort] = pd.DataFrame(
            {
                "Cat_Number": np.repeat(study, 10080),
                "Period_Day": np.tile(minutes // 1440 + 8, size),
                "Hour_of_Day": np.tile(minutes // 60 % 24 + 1, size),
                "Minute_of_Hour": np.tile(minutes % 60 + 1, size),
                "Activity_Data_": np.repeat(ids.astype(float), 10080),
            }
        )
    return raw, transformed


def test_gruen_from_zip_only(tmp_path, monkeypatch, capsys):
    raw, trans = tables()
    source = tmp_path / "raw"
    source.mkdir()
    archive = source / "CatActivity.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("DataSub.RData", b"raw")
        z.writestr("TransData.RData", b"trans")
    monkeypatch.setattr(rdata, "read_rda", lambda buf: {b"raw": raw, b"trans": trans}[buf.read()])
    monkeypatch.setattr(_gruen, "SHA256", digest(archive))
    records = _gruen.make_split(raw, trans)
    monkeypatch.setattr(_gruen, "ROSTER_SHA256", _gruen.roster_digest(records))
    p = build("gruen", source, tmp_path / "api")
    assert list(source.iterdir()) == [archive]
    assert not list(p.root.rglob("splits_v2.json"))
    rep = p.validate()
    assert rep["split_leakage"] == "PASS"
    assert rep["animal_identity"] == "INFERRED"
    assert rep["rights_provenance"] == "declared_only"
    assert rep["commercial_use"] == "WARNING"
    assert len(p.rows("entities")) == 95 and len(p.rows("events")) == 768
    assert all(e["link_status"] == "inferred" for e in p.rows("entities"))
    sessions = p.rows("sessions")
    assert len(sessions) == 96 and sum(s["primary"] for s in sessions) == 95
    assert all(s["animal_age_days"] >= 0 for s in sessions)
    assert [(s["cohort"], s["primary"]) for s in sessions if s["subject_id"] == "cat_039"] == [
        ("fmpi", True),
        ("lowdose", False),
    ]
    assert next(s for s in p.rows("entities") if s["subject_id"] == "cat_039")["tdjd_score"] == 5
    splits = {s["subject_id"]: s["split"] for s in p.rows("splits")}
    assert Counter(splits.values()) == {"train": 77, "val": 9, "test": 9}
    assert splits["cat_001"] == splits["cat_002"]
    assert "private-" not in json.dumps([p.rows(t) for t in p.manifest["tables"]])
    assert main(["build", "gruen", "--raw", str(source), "--out", str(tmp_path / "cli")]) == 0
    assert json.loads(capsys.readouterr().out) == p.info()
    assert Package(tmp_path / "cli").manifest == p.manifest
    (source / "splits_v2.json").write_text("{}")
    with pytest.raises(ValueError, match="Existing splits"):
        build("gruen", source, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_gruen_mismatch_and_conflict(tmp_path):
    (tmp_path / "CatActivity.zip").write_bytes(b"wrong version")
    with pytest.raises(ValueError, match="Dryad v1"):
        build("gruen", tmp_path, tmp_path / "bad")
    raw, trans = tables()
    raw["demo_lowdose"].loc[0, "owner.name"] = "conflicting"
    with pytest.raises(ValueError, match="Demographic tables"):
        _gruen.make_split(raw, trans)
    trans["lowdose"][3] = raw["demo_lowdose"].copy()
    with pytest.raises(ValueError, match="Discordant"):
        _gruen.make_split(raw, trans)
