"""Held-out evaluation of the job search pipeline.

Setup
-----
* Labelled postings = postings whose department is known and belongs to a
  department with at least MIN_DEPT_COUNT postings.
* 20% of labelled postings (seeded split) become TEST QUERIES. Each query is
  the posting's job title.
* The search INDEX is every posting that is not a test query (so a query never
  retrieves itself).
* A retrieved posting is RELEVANT when its normalised department equals the
  query's department. Department is never part of the indexed text.

Metrics
-------
* Precision@10 - share of the top 10 results that are relevant.
* MRR@10       - mean reciprocal rank of the first relevant result in the top 10.

Approaches compared: a random-ranking baseline, TF-IDF words, TF-IDF words+chars.

Run:  python -m src.evaluate
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import PROJECT_ROOT, load_jobs
from src.search import VARIANTS, JobSearchIndex

MIN_DEPT_COUNT = 5
TEST_FRACTION = 0.2
SEED = 42
K = 10
MAX_TEST_QUERIES = 3000
RESULTS_PATH = PROJECT_ROOT / "results" / "metrics.json"


def make_split(df: pd.DataFrame, seed: int = SEED):
    """Return (index_df, test_df) following the protocol in the module docstring."""
    labelled = df[df["dept_norm"] != ""]
    counts = labelled["dept_norm"].value_counts()
    eligible = labelled[labelled["dept_norm"].isin(counts[counts >= MIN_DEPT_COUNT].index)]

    test = eligible.sample(frac=TEST_FRACTION, random_state=seed)
    if len(test) > MAX_TEST_QUERIES:
        test = test.sample(n=MAX_TEST_QUERIES, random_state=seed)

    # Keep only queries whose department appears among the non-test postings.
    remainder = df.drop(test.index)
    available = set(remainder.loc[remainder["dept_norm"] != "", "dept_norm"])
    test = test[test["dept_norm"].isin(available)]

    # Every posting is either an index row or a test query, never both.
    index_df = df.drop(test.index).reset_index(drop=True)
    test = test.reset_index(drop=True)
    return index_df, test


def _score_ranking(ranked_depts: np.ndarray, query_dept: str):
    hits = ranked_depts == query_dept
    precision = hits.mean() if hits.size else 0.0
    first = np.flatnonzero(hits)
    rr = 1.0 / (first[0] + 1) if first.size else 0.0
    return precision, rr


def evaluate_index(index: JobSearchIndex, test: pd.DataFrame, k: int = K) -> dict:
    precisions, rrs = [], []
    depts = index.df["dept_norm"].to_numpy()
    for title, dept in zip(test["title"], test["dept_norm"]):
        idx = index.search_indices(title, k=k)
        ranked = depts[idx]
        if ranked.size < k:  # pad so missing results count as not relevant
            ranked = np.concatenate([ranked, np.full(k - ranked.size, "__none__")])
        p, rr = _score_ranking(ranked, dept)
        precisions.append(p)
        rrs.append(rr)
    return {"precision_at_10": float(np.mean(precisions)), "mrr_at_10": float(np.mean(rrs))}


def evaluate_random(index_df: pd.DataFrame, test: pd.DataFrame, k: int = K, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    depts = index_df["dept_norm"].to_numpy()
    precisions, rrs = [], []
    for dept in test["dept_norm"]:
        ranked = depts[rng.choice(len(depts), size=k, replace=False)]
        p, rr = _score_ranking(ranked, dept)
        precisions.append(p)
        rrs.append(rr)
    return {"precision_at_10": float(np.mean(precisions)), "mrr_at_10": float(np.mean(rrs))}


def run() -> dict:
    df = load_jobs()
    index_df, test = make_split(df)
    print(f"postings total={len(df):,}  index={len(index_df):,}  test queries={len(test):,}")
    print(f"departments in test: {test['dept_norm'].nunique()}")

    results = {
        "protocol": {
            "dataset": "ConorsCode/open-jobs-data (snapshot in data/jobs.json)",
            "postings_total": int(len(df)),
            "index_size": int(len(index_df)),
            "test_queries": int(len(test)),
            "min_department_count": MIN_DEPT_COUNT,
            "test_fraction": TEST_FRACTION,
            "seed": SEED,
            "k": K,
        },
        "random_baseline": evaluate_random(index_df, test),
    }
    for variant in VARIANTS:
        index = JobSearchIndex(index_df, variant=variant)
        results[variant] = evaluate_index(index, test)

    print(f"{'approach':<20}{'P@10':>10}{'MRR@10':>10}")
    for name in ("random_baseline", *VARIANTS):
        m = results[name]
        print(f"{name:<20}{m['precision_at_10']:>10.4f}{m['mrr_at_10']:>10.4f}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {RESULTS_PATH.relative_to(PROJECT_ROOT)}")
    return results


if __name__ == "__main__":
    run()
