"""Tests run on the real snapshot in data/jobs.json (no synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from src.data import load_jobs, normalise_department
from src.evaluate import make_split
from src.search import JobSearchIndex


@pytest.fixture(scope="module")
def jobs():
    return load_jobs()


@pytest.fixture(scope="module")
def index(jobs):
    return JobSearchIndex(jobs, variant="word+char")


def test_no_duplicate_postings(jobs):
    assert not jobs.duplicated(subset=["company", "jobId"]).any()


def test_every_row_has_title_and_search_text(jobs):
    assert (jobs["title"] != "").all()
    assert (jobs["search_text"].str.len() > 0).all()


def test_search_text_is_title_company_location(jobs):
    # Department is the evaluation label, so it must not be part of the indexed text.
    row = jobs.iloc[0]
    expected = f"{row['title']} | {row['company']} | {row['locations']}"
    assert row["search_text"] == expected


def test_normalise_department_unifies_variants():
    assert normalise_department("Go To Market") == normalise_department("Go to Market")
    assert normalise_department("  Engineering ") == "engineering"


def test_search_returns_sorted_scores(index):
    results = index.search("data engineer", k=10)
    assert len(results) > 0
    assert results["score"].is_monotonic_decreasing
    assert (results["score"] > 0).all()


def test_location_filter_is_respected(index, jobs):
    results = index.search("engineer", k=20, location="london")
    assert len(results) > 0
    assert results["locations"].str.lower().str.contains("london").all()


def test_unknown_location_returns_no_results(index):
    results = index.search("engineer", k=10, location="zz-no-such-place-zz")
    assert results.empty


def test_split_partitions_postings_without_overlap(jobs):
    index_df, test = make_split(jobs)
    # Every posting is either indexed or a test query, never both.
    assert len(index_df) + len(test) == len(jobs)
    assert (test["dept_norm"] != "").all()
    assert set(test["dept_norm"]) <= set(index_df.loc[index_df["dept_norm"] != "", "dept_norm"])
    assert len(test) > 100
