# NLP capstone: tech job search

A working web app that searches open job postings from about 90 tech companies. A user types a job title or skill, and the app returns ranked postings with company, location, posting date and an apply link. The ranking is a TF-IDF retrieval pipeline (word and character n-grams, cosine similarity), and it is evaluated on a held-out split with a metric and a random baseline.

Solo project.

## 1. Problem and data

- **Problem:** finding relevant postings across many career sites is slow. Keyword filters miss synonyms, plurals and typos, so a ranked text search over titles is a better fit.
- **Data:** [ConorsCode/open-jobs-data](https://github.com/ConorsCode/open-jobs-data), a public daily-updated snapshot of postings pulled from public applicant-tracking-system feeds (MIT licence, copy in `data/SOURCE_LICENSE_open-jobs-data.txt`). The snapshot used here has 33,789 unique postings.
- **Limitation:** the snapshot has job titles, companies, locations and departments, but **no free-text job descriptions**. The search therefore works on titles, company and location text. This limits how much semantic depth the retrieval can show.

## 2. NLP pipeline

1. **Cleaning** (`src/data.py`): de-duplicate on (company, jobId), join location lists, normalise department spelling (e.g. "Go To Market" / "Go to Market").
2. **Representation** (`src/search.py`): TF-IDF over the text `title | company | location`.
   - `word`: word unigrams and bigrams, sublinear term frequency.
   - `word+char`: the same word features plus character 3–5-grams (`char_wb`), which tolerate typos, partial words and plural forms.
   - Vectors are L2-normalised, so the dot product is cosine similarity.
3. **Retrieval:** rank all postings by cosine similarity to the query. An optional location filter keeps only postings whose location text contains the given string.

Department is **not** part of the indexed text. It is the ground-truth label for the evaluation, so including it would leak the answer.

## 3. Evaluation

Protocol (`src/evaluate.py`):

- Labelled postings are those with a known department that belongs to a department with at least 5 postings.
- A seeded random 20% of them become **test queries** (the query is the posting's title; 1,544 queries across 170 departments).
- The **index** is every other posting (32,245 postings), so a query never retrieves itself.
- A result is **relevant** when its normalised department equals the query's department.

Metrics at k = 10:

- **Precision@10:** share of the top 10 results that are relevant.
- **MRR@10:** mean reciprocal rank of the first relevant result.

| Approach | Precision@10 | MRR@10 |
|---|---|---|
| Random ranking (baseline) | 0.0069 | 0.0220 |
| TF-IDF, words | 0.2496 | 0.4786 |
| TF-IDF, words + characters | **0.2591** | **0.4982** |

Both TF-IDF variants are far above the random baseline. Adding character n-grams gives a small improvement (about +0.01 in Precision@10). I did not run a significance test on that gap, so I only claim it is a small improvement on this split.

Reproduce with `python -m src.evaluate` (writes `results/metrics.json`).

**Caveat:** department is a proxy for "relevant". Two postings in the same department are not always similar jobs, and the labels come from each company's own taxonomy. The metric measures agreement with these labels, not human judgement of result quality.

## 4. Application

`app.py` is a Gradio app with a query box, an optional location filter and a result-count slider. It uses the `word+char` index built from all postings.

## 5. How to run

```bash
pip install -r requirements.txt
python -m pytest -q tests        # 8 tests on the real snapshot
python -m src.evaluate           # held-out evaluation
python app.py                    # opens http://127.0.0.1:7860
```

No API keys are needed. The app runs entirely offline after install.

## 6. Project layout

```
app.py              Gradio web app
src/data.py         loading and cleaning
src/search.py       TF-IDF index and retrieval
src/evaluate.py     held-out split, metrics, baseline
tests/              tests on the real data
data/jobs.json      job postings snapshot (15.7 MB)
results/metrics.json  evaluation output
```

## 7. Team

Solo project: all parts (data pipeline, retrieval, evaluation, app, README) by the author. AI assistants were used during development. The author can explain and modify every part.
