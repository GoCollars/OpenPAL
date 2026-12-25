"""Clinical data. Never export source names or use case status as an input signal."""

import io
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from openpal_core import Builder, digest, signal_hash


def ataxia(raw, out):
    from openpyxl import load_workbook

    f = raw / "Data_Sheet_2.xlsx"
    b = Builder(
        out,
        "ataxia",
        "https://doi.org/10.3389/fvets.2022.912253",
        ["dog"],
        terms="CC-BY-4.0",
        access="public",
        rights_provenance="verified_primary",
    )
    b.source(f)
    b.meta.update(
        coverage="clinical baseline entities, sessions, and sparse diagnostic events; no raw gait signals",
        units={"age": "years", "weight": "kg"},
    )
    wb = load_workbook(f, read_only=True, data_only=True)
    try:
        for n, values in enumerate(wb.active.iter_rows(min_row=2, max_col=8, values_only=True), 2):
            number, group, disease, location, breed, sex, age, weight = values
            if not str(number).isdigit():
                continue
            sid = str(number)
            if sid in b.subjects:
                raise ValueError("Duplicate participant")
            loc = f"sheet1:{n}"
            b.subject(
                sid,
                loc,
                group=group,
                disease=disease,
                localization=location,
                breed=breed,
                sex=sex,
                age=str(age) if age is not None else None,
                weight=str(weight) if weight is not None else None,
            )
            try:
                age_days = round(float(age) * 365.25, 1) if age is not None else None
            except (TypeError, ValueError):
                age_days = None
            sess = f"{sid}-baseline"
            b.session(sess, sid, loc, relative_day=0.0, animal_age_days=age_days)
            if group is not None and str(group).strip():
                b.event(
                    None,
                    sid,
                    sess,
                    f"{loc}:group",
                    None,
                    None,
                    "clinical_group",
                    str(group).strip(),
                    event_time="day_0",
                )
            if disease is not None and str(disease).strip():
                b.event(
                    None,
                    sid,
                    sess,
                    f"{loc}:disease",
                    None,
                    None,
                    "disease",
                    str(disease).strip(),
                    event_time="day_0",
                )
    finally:
        wb.close()
    if not b.subjects:
        raise ValueError("No participants")
    return b.finish()


def gruen(raw, out):
    try:
        import rdata

        from . import _gruen
    except ModuleNotFoundError as exc:
        raise ImportError("Install openpal[clinical] or openpal-etl[clinical] for Gruen") from exc

    f = raw / "CatActivity.zip"
    b = Builder(
        out,
        "gruen",
        "https://doi.org/10.5061/dryad.v1c16",
        ["cat"],
        terms="CC0-1.0",
        access="public",
        rights_provenance="verified_primary",
    )
    b.source(f)
    if b.meta["inputs"][f.name] != _gruen.SHA256:
        raise ValueError("Expected the original CatActivity.zip from Dryad v1")
    roster = raw / "splits_v2.json"
    if roster.exists() and digest(roster) != _gruen.ROSTER_SHA256:
        raise ValueError("Existing splits_v2.json differs from the reference roster")
    with ZipFile(f) as z:
        data = rdata.read_rda(io.BytesIO(z.read("DataSub.RData")))
        transformed = rdata.read_rda(io.BytesIO(z.read("TransData.RData")))
    records = _gruen.make_split(data, transformed)
    checksum = _gruen.roster_digest(records)
    if checksum != _gruen.ROSTER_SHA256:
        raise ValueError("Generated Gruen mapping differs from v2. Check clinical dependencies.")
    b.meta["inputs"]["splits_v2.json"] = checksum
    b.meta.update(
        split_rule="primary animal roster, v2",
        coverage="clinical baseline events and 96 activity enrolments",
        clock="relative study week",
        time_role="activity",
        time_precision="minute",
        offset_unit="seconds",
    )
    for row in sorted(records, key=lambda r: not r["primary"]):
        cohort, n, sid = row["cohort"], row["study_number"], row["cat_id"]
        key = f"{cohort}-{n}"
        loc = "DataSub.RData#" + key
        demo = data[f"demo_{cohort}"]
        field = "cat.number" if cohort == "lowdose" else "Cat.number..from.study."
        age_col = "cat.age" if cohort == "lowdose" else "Age"
        score = demo.loc[demo[field] == n, "TDJD.score"].item()
        age_days = float(demo.loc[demo[field] == n, age_col].item())
        tdjd = None if np.isnan(score) else float(score)
        b.subject(
            sid,
            loc,
            row["split"].replace("validation", "val"),
            link_status="inferred",
            link_method="deterministic_mr_name_owner",
            djd=row["djd"],
            tdjd_score=tdjd,
        )
        b.session(
            key,
            sid,
            loc,
            relative_day=8.0,
            animal_age_days=age_days,
            primary=row["primary"],
            cohort=cohort,
        )
        # Sparse clinical enrolment event (no waveform anchor)
        b.event(
            None,
            sid,
            key,
            f"{loc}/baseline",
            None,
            None,
            "clinical",
            "djd_case" if row["djd"] else "control",
            observed_minutes=None,
            mean_count=None,
            numeric_value=tdjd,
        )
        a = data[f"data_{cohort}"]
        a = a.loc[a.Cat_Number == n]
        if cohort == "normal":
            a = a.loc[a.Period_Day.between(8, 14)]
        order = (
            (a.Hour_of_Day.to_numpy(dtype=int) - 1) * 60 + a.Minute_of_Hour.to_numpy(dtype=int) - 1
        )
        if not np.array_equal(order, np.tile(np.arange(1440), 7)):
            raise ValueError("Unverified minute order")
        values = a.Activity_Data_.to_numpy(dtype=float, na_value=np.nan)
        uri = "assets/raw/" + key + ".parquet"
        dest = out / uri
        dest.parent.mkdir(exist_ok=True, parents=True)
        pq.write_table(
            pa.table(
                {"minute": np.arange(len(values)), "activity": pa.array(values, from_pandas=True)}
            ),
            dest,
        )
        b.add(
            "assets",
            key,
            loc,
            asset_id=key,
            subject_id=sid,
            session_id=key,
            uri=uri,
            sha256=digest(dest),
            signal_sha256=signal_hash(
                "activity",
                1 / 60,
                1,
                "float64",
                values.astype("<f8", copy=False).tobytes(),
                axes=["activity"],
            ),
            modality="activity",
            frames=len(values),
            sample_rate=1 / 60,
        )
        for day, samples in enumerate(values.reshape(7, 1440)):
            seen = samples[np.isfinite(samples)]
            b.event(
                key,
                sid,
                key,
                f"{loc}/day/{day + 1}",
                day * 86400,
                (day + 1) * 86400,
                "activity",
                "daily",
                observed_minutes=len(seen),
                mean_count=float(seen.mean()) if len(seen) else None,
                numeric_value=None,
            )
    return b.finish()
