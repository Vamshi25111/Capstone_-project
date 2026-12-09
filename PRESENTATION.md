# Presentation outline (10 minutes, live demo)

Timing uses the 10-minute slot from the course slide. Check the README text (8 minutes plus questions) if it conflicts.

1. **Context and problem (1 min):** finding relevant tech job postings across many career sites.
2. **Data (1 min):** open-jobs-data snapshot, 33,789 postings, ~90 companies. Titles and locations only, no descriptions.
3. **NLP pipeline (2 min):** cleaning, TF-IDF words, character n-grams for typos, cosine ranking, location filter. Explain why department is excluded from the index.
4. **Evaluation (2 min):** held-out 20% split, Precision@10 and MRR@10, random baseline versus two TF-IDF variants (table in README). State the caveat that department is a proxy for relevance.
5. **Live demo (3 min):** `python app.py`. Search "machine learning engineer", then add a location filter such as "London".
6. **Limitations and next steps (1 min):** no descriptions, so no real semantic understanding. Next: sentence embeddings for semantic matching, and a description source.

Questions: each part should be explainable by the author (course rule).
