"""TF-IDF retrieval over job postings.

Two variants are provided so the evaluation can compare approaches:
  * "word"       - word unigrams + bigrams, sublinear TF.
  * "word+char"  - the same word features plus character 3-5-grams (char_wb),
                   which tolerates typos, plurals and partial words
                   (e.g. "engr" or "data sci").
Both L2-normalise their vectors, so the dot product is cosine similarity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

VARIANTS = ("word", "word+char")


def _build_vectorizer(variant: str):
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")
    if variant == "word":
        return word
    if variant == "word+char":
        char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=2,
            strip_accents="unicode",
        )
        return FeatureUnion([("word", word), ("char", char)])
    raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")


class JobSearchIndex:
    """Index over a DataFrame with a `search_text` column."""

    def __init__(self, df: pd.DataFrame, variant: str = "word+char"):
        self.df = df.reset_index(drop=True)
        self.variant = variant
        self.vectorizer = _build_vectorizer(variant)
        self.matrix = normalize(self.vectorizer.fit_transform(self.df["search_text"]))
        self._locations_lower = self.df["locations"].str.lower().to_numpy()

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity between the query and every posting."""
        q = normalize(self.vectorizer.transform([query]))
        return (self.matrix @ q.T).toarray().ravel()

    def search_indices(self, query: str, k: int = 10, location: str | None = None) -> np.ndarray:
        """Return row positions of the top-k postings (highest score first).

        Postings with zero similarity are dropped. If `location` is given, only
        postings whose location text contains it (case-insensitive) are kept.
        """
        scores = self.scores(query)
        if location:
            mask = np.char.find(self._locations_lower.astype(str), location.lower()) >= 0
            scores = np.where(mask, scores, -1.0)
        candidates = np.flatnonzero(scores > 0)
        if candidates.size == 0:
            return candidates
        top = candidates[np.argsort(-scores[candidates], kind="stable")][:k]
        return top

    def search(self, query: str, k: int = 10, location: str | None = None) -> pd.DataFrame:
        idx = self.search_indices(query, k=k, location=location)
        out = self.df.iloc[idx].copy()
        out.insert(0, "score", self.scores(query)[idx] if idx.size else [])
        return out.reset_index(drop=True)
