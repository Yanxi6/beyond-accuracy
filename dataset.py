"""Rebuild one row per approximate match key from the UCI student tables."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
DIGEST = "82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177"
# The 13 columns come from the R merge example distributed by UCI.
KEY = "school sex age address famsize Pstatus Medu Fedu Mjob Fjob reason nursery internet".split()
FORBIDDEN = {"dalc", "walc", "week_alc", "risk_level", "student_id", "group_id"}


def source_tables(path=Path("data/student-performance.zip")):
    """Download only on first use and check the archive before reading it."""
    path = Path(path)
    if path.exists():
        blob = path.read_bytes()
    else:
        with urlopen(URL, timeout=40) as response:
            blob = response.read()
    if sha256(blob).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI archive. Check the source and version before using it.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
    with ZipFile(BytesIO(blob)) as outer, ZipFile(BytesIO(outer.read("student.zip"))) as inner:
        frames = []
        for subject in ("mat", "por"):
            with inner.open(f"student-{subject}.csv") as file:
                frames.append(pd.read_csv(file, sep=";").assign(subject=subject))
    return pd.concat(frames, ignore_index=True)


def bands(scores):
    """Averaging across subjects may make a score fractional."""
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 2) | (values > 10)):
        raise ValueError("A combined rating must be between 2 and 10")
    return np.select([values <= 4, values <= 7], [0, 1], default=2)


def check_features(X):
    if X.empty or not X.columns.is_unique or X.isna().any().any():
        raise ValueError("Empty table, duplicate columns or missing values")
    if FORBIDDEN.intersection(str(c).strip().lower() for c in X.columns):
        raise ValueError("Remove target components, labels and identifiers before fitting")


def prepare(raw):
    """Average numeric fields and take the first categorical value in source order."""
    if raw.isna().any().any() or set(raw.subject) != {"mat", "por"}:
        raise ValueError("Expected complete mathematics and Portuguese tables")
    if not raw[["Dalc", "Walc"]].isin([1, 2, 3, 4, 5]).all().all():
        raise ValueError("Unexpected survey rating")
    groups = raw.groupby(KEY, sort=True)
    # A key with two records from one subject may join distinct students.
    ambiguous = (groups.size() > groups.subject.nunique()).to_numpy()
    aggregation = {
        c: ("mean" if pd.api.types.is_numeric_dtype(raw[c]) else "first")
        for c in raw if c not in KEY + ["subject"]
    }
    table = groups.agg(aggregation).reset_index()
    table["subject"] = np.where(groups.subject.nunique() > 1, "both", groups.subject.first())
    y = bands(table.pop("Dalc") + table.pop("Walc"))
    check_features(table)
    return table, y, ambiguous
