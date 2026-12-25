"""Reconstruct the Gruen v2 subject mapping locally. Never persist identifying fields."""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

ROSTER_SHA256 = "c463b9212678adec34024c4683e91b7fbffc8d80c43256471eda94cff0737a50"
SHA256 = "106a50e9e83d7b363307323340eaf7f7e30542122774779e7463287f7a56b26c"
COHORTS = ("normal", "fmpi", "lowdose")
# One repeated enrolment is excluded from the primary Low-Dose cohort.
QUOTAS = np.array([[3, 3, 3, 3, 3], [5, 5, 5, 5, 4], [11, 11, 11, 11, 12]])


def assign_groups(groups, quotas):
    width = quotas.shape[1]
    owner_constraint = np.kron(np.eye(len(groups)), np.ones((1, width)))
    cohort_constraint = np.kron(groups.to_numpy().T, np.eye(width))
    matrix = np.vstack([owner_constraint, cohort_constraint])
    targets = np.concatenate([np.ones(len(groups)), quotas.ravel()])
    costs = np.random.default_rng(0).random(matrix.shape[1])
    solution = milp(
        costs,
        integrality=np.ones_like(costs),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, targets, targets),
    )
    if not solution.success:
        raise ValueError("No feasible Gruen group assignment")
    assignment = np.rint(solution.x).astype(int)
    if not np.array_equal(matrix @ assignment, targets):
        raise ValueError("Gruen group quotas not satisfied")
    return dict(zip(groups.index, assignment.reshape(-1, width).argmax(axis=1)))


def make_split(raw, transformed):
    """Link by medical identifier and reject conflicting or incomplete evidence."""
    frames = []
    for cohort in COHORTS:
        columns = ["Cat.Number..MR.", "Cat.number..from.study.", "Owner.surname", "Age", "Cat.Name"]
        if cohort == "lowdose":
            columns = ["cat.id", "cat.number", "owner.name", "cat.age", "cat.name"]
        demo = transformed[cohort][3]
        if not demo.equals(raw["demo_" + cohort]):
            raise ValueError("Demographic tables differ")
        frame = demo[columns].copy()
        activity = raw["data_" + cohort]
        ids = frame[columns[1]]
        if ids.duplicated().any() or set(ids) != set(activity.Cat_Number):
            raise ValueError("Study numbers do not agree with the activity table")
        if cohort == "normal":
            activity = activity.loc[activity.Period_Day.between(8, 14)]
        counts = activity.groupby("Cat_Number").size()
        if set(counts.index) != set(ids) or not counts.eq(7 * 1440).all():
            raise ValueError("Unexpected number of minute slots")
        frame.columns = ["medical_id", "study_number", "owner", "age", "name"]
        if frame.isna().any().any():
            raise ValueError("Missing linkage fields.")
        frame["owner"] = frame.owner.astype(str).str.casefold().str.strip()
        frame["name"] = frame.name.astype(str).str.casefold().str.strip()
        if frame[["name", "owner"]].eq("").any().any():
            raise ValueError("Blank linkage fields")
        frames.append(frame.assign(cohort=cohort))
    visits = pd.concat(frames, ignore_index=True).sort_values(["age", "cohort", "study_number"])
    if visits.groupby("medical_id")[["name", "owner"]].nunique().max().max() != 1:
        raise ValueError("Discordant identity fields.")
    visits["primary"] = ~visits.medical_id.duplicated()
    cats = visits.loc[visits.primary].copy()
    if len(cats) != 95 or len(visits) != 96:
        raise ValueError("Unexpected cohort size.")

    repeated = visits[visits.medical_id.duplicated(keep=False)]
    if list(repeated.cohort) != ["fmpi", "lowdose"] or repeated.age.iloc[0] >= repeated.age.iloc[1]:
        raise ValueError("Repeated enrollment or age ordering differs")
    # Assign each owner group to one fold while meeting all three cohort quotas.
    groups = pd.crosstab(cats.owner, cats.cohort)[list(COHORTS)]
    folds = assign_groups(groups, QUOTAS)
    primary_roles = dict.fromkeys(groups.index, "train")
    for fold, role in ((0, "test"), (1, "validation")):
        candidates = groups.loc[[owner for owner in groups.index if folds[owner] == fold]]
        held_out = np.array([2, 2, 5])  # controls, FMPI, Low-Dose
        quotas = np.column_stack((candidates.sum().to_numpy() - held_out, held_out))
        selected = assign_groups(candidates, quotas)
        primary_roles.update({owner: role for owner, keep in selected.items() if keep})
    cat_ids = {v: f"cat_{i:03d}" for i, v in enumerate(sorted(cats.medical_id), 1)}
    records = []
    for row in visits.sort_values(["cohort", "study_number"]).itertuples():
        fold = int(folds[row.owner])
        records.append(
            {
                "cohort": row.cohort,
                "study_number": int(row.study_number),
                "cat_id": cat_ids[row.medical_id],
                "djd": int(row.cohort != "normal"),
                "primary": bool(row.primary),
                "fold": fold,
                "split": primary_roles[row.owner],
            }
        )
    return records


def roster_digest(records):
    """Recreate the canonical v2 JSON in memory, including the final newline."""
    rule = {
        "archive_sha256": SHA256,
        "seed": 0,
        "version": 2,
        "primary_roles": "Use split for fixed 77/9/9; use fold only for supplementary rotation.",
        "rotation": "For outer fold k, test=k, validation=(k+1)%5, train=remaining folds.",
        "records": records,
    }

    # Preserve the historical manifest input digest without materialising the roster.
    payload = (json.dumps(rule, indent=2) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
