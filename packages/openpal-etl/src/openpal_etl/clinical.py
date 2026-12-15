"""Clinical data. Never export source names or use case status as an input signal."""

import io
import json
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from openpal_core import Builder, digest


def ataxia(raw, out):
    from openpyxl import load_workbook

    f = raw / "Data_Sheet_2.xlsx"
    b = Builder(
        out, "ataxia", "https://doi.org/10.3389/fvets.2022.912253", ["dog"], access="public"
    )
    b.source(f)
    b.meta.update(
        coverage="clinical table only, no raw gait signals", units={"age": "years", "weight": "kg"}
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
            b.subject(
                sid,
                f"sheet1:{n}",
                group=group,
                disease=disease,
                localization=location,
                breed=breed,
                sex=sex,
                age=str(age) if age is not None else None,
                weight=str(weight) if weight is not None else None,
            )
    finally:
        wb.close()
    if not b.subjects:
        raise ValueError("No participants")
    return b.finish()


def gruen(raw, out):
    import rdata

    f = raw / "CatActivity.zip"
    roster = raw / "splits_v2.json"
    b = Builder(out, "gruen", "https://doi.org/10.5061/dryad.v1c16", ["cat"], access="public")
    b.source(f)
    b.source(roster)
    rule = json.loads(roster.read_text(encoding="utf-8"))
    if rule["archive_sha256"] != digest(f):
        raise ValueError("Clinical crosswalk mismatch")
    b.meta.update(
        split_rule="primary animal roster, v2",
        coverage="clinical baseline and 96 activity enrolments",
        clock="relative study week",
        time_role="activity",
        time_precision="minute",
        offset_unit="seconds",
    )
    with ZipFile(f) as z:
        data = rdata.read_rda(io.BytesIO(z.read("DataSub.RData")))
    for row in sorted(rule["records"], key=lambda r: not r["primary"]):
        cohort, n, sid = row["cohort"], row["study_number"], row["cat_id"]
        key = f"{cohort}-{n}"
        loc = "DataSub.RData#" + key
        demo = data[f"demo_{cohort}"]
        field = "cat.number" if cohort == "lowdose" else "Cat.number..from.study."
        score = demo.loc[demo[field] == n, "TDJD.score"].item()
        b.subject(
            sid,
            loc,
            row["split"].replace("validation", "val"),
            djd=row["djd"],
            tdjd_score=None if np.isnan(score) else float(score),
        )
        b.session(key, sid, loc, primary=row["primary"], cohort=cohort)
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
            )
    return b.finish()
