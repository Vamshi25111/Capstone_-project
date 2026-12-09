"""Load and clean the open job postings snapshot used by the project.

Source: https://github.com/ConorsCode/open-jobs-data (MIT licence, see data/).
Each row is one open posting at one of ~90 tech companies, pulled from public
applicant-tracking-system feeds.

Note: the snapshot has job titles, departments and locations but NO free-text
job descriptions, so the NLP work is done on titles and company/location text.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "jobs.json"


def normalise_department(value: str) -> str:
    """Lower-case and unify spelling variants such as 'Go To Market' / 'Go to Market'."""
    text = (value or "").strip().lower()
    return text.replace("go to market", "go-to-market")


def _join_locations(locations) -> str:
    if isinstance(locations, list):
        return "; ".join(str(x) for x in locations if x)
    return "" if locations is None else str(locations)


def load_jobs(path: Path = DATA_PATH) -> pd.DataFrame:
    """Return a cleaned DataFrame with one row per unique (company, jobId) posting.

    Columns added for the NLP pipeline:
      search_text  - text the retrieval model indexes: title, company, location.
                     Department is intentionally excluded because it is the
                     ground-truth label used in the evaluation.
      dept_norm    - normalised department label (empty string if unknown).
    """
    with open(path, encoding="utf-8") as handle:
        records = json.load(handle)

    df = pd.DataFrame(records)
    df["locations"] = df["locations"].apply(_join_locations)
    for col in ("title", "company", "department", "applyUrl", "postedAt"):
        df[col] = df[col].fillna("").astype(str).str.strip()

    df = df.drop_duplicates(subset=["company", "jobId"]).reset_index(drop=True)
    df = df[df["title"] != ""].reset_index(drop=True)

    df["dept_norm"] = df["department"].map(normalise_department)
    df["search_text"] = df["title"] + " | " + df["company"] + " | " + df["locations"]
    return df
