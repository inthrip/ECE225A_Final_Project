"""
Build the subject metadata CSV used by run_analysis.py --meta.

Reads PhysioNet's subject-description.txt (tab-separated, one row per subject)
and writes one row per subject that is present in the cleaned data:

    subject, group, age, height_m, weight_kg, gender, gait_speed, duration_severity

'MISSING' entries become blank (NaN), so confound_analysis() simply drops those
subjects from the covariate-adjusted analyses. Subjects removed during cleaning
(e.g. hunt20) are dropped because they are not in the cleaned data.

Usage (from the code/ folder):
    python make_meta.py
    python make_meta.py --desc <subject-description.txt> --data <cleaned_data.csv> --out <subject_info.csv>
"""
import argparse
from pathlib import Path

import pandas as pd

from data import subject_group

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DESC = REPO / "data" / "gait-in-neurodegenerative-disease-database-1.0.0" / "subject-description.txt"
DEFAULT_DATA = REPO / "data" / "cleaned_data.csv"
DEFAULT_OUT = REPO / "data" / "subject_info.csv"

COLUMNS = ["subject", "group_raw", "age", "height_m", "weight_kg",
           "gender", "gait_speed", "duration_severity"]
NUMERIC = ["age", "height_m", "weight_kg", "gait_speed", "duration_severity"]


def read_description(path):
    rows = []
    with open(path) as f:
        next(f)                                    # header line
        for line in f:
            fields = line.rstrip("\n").split("\t")
            # skip blank lines and the stray wrapped fragment that follows hunt20
            if not fields[0].strip():
                continue
            fields = (fields + [""] * len(COLUMNS))[:len(COLUMNS)]
            rows.append(dict(zip(COLUMNS, (x.strip() for x in fields))))
    meta = pd.DataFrame(rows)
    for c in NUMERIC:
        meta[c] = pd.to_numeric(meta[c].replace("MISSING", pd.NA), errors="coerce")
    meta["gender"] = meta["gender"].str.lower().replace({"": pd.NA})
    meta["group"] = meta["subject"].map(subject_group)
    return meta.drop(columns="group_raw")[["subject", "group"] + COLUMNS[2:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", default=DEFAULT_DESC)
    ap.add_argument("--data", default=DEFAULT_DATA, help="cleaned data, used to keep only retained subjects")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()

    meta = read_description(a.desc)
    kept = set(pd.read_csv(a.data, usecols=["subject"])["subject"])
    dropped = sorted(set(meta["subject"]) - kept)
    meta = meta[meta["subject"].isin(kept)].reset_index(drop=True)
    missing = sorted(kept - set(meta["subject"]))
    if missing:
        raise SystemExit(f"No metadata found for subjects: {missing}")

    meta.to_csv(a.out, index=False)
    print(f"Wrote {len(meta)} subjects to {a.out}")
    if dropped:
        print(f"Dropped (not in cleaned data): {dropped}")
    print("Missing values per column:")
    print(meta.isna().sum()[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
