"""Gradio web app: search open tech-company job postings by free-text query.

Run locally:  python app.py          (opens on http://127.0.0.1:7860)
"""

from __future__ import annotations

import gradio as gr
import pandas as pd

from src.data import load_jobs
from src.search import JobSearchIndex

JOBS = load_jobs()
INDEX = JobSearchIndex(JOBS, variant="word+char")

COLUMNS = ["score", "company", "title", "locations", "postedAt", "applyUrl"]
HEADERS = ["Match score", "Company", "Title", "Location", "Posted", "Apply link"]


def run_search(query: str, location: str, top_k: int) -> tuple[pd.DataFrame, str]:
    query = (query or "").strip()
    if not query:
        return pd.DataFrame(columns=HEADERS), "Enter a job title or skill, for example 'data scientist' or 'sales engineer'."

    results = INDEX.search(query, k=int(top_k), location=(location or "").strip() or None)
    if results.empty:
        return pd.DataFrame(columns=HEADERS), "No matching postings. Try broader words or remove the location filter."

    table = results[COLUMNS].copy()
    table["score"] = table["score"].round(3)
    table.columns = HEADERS
    summary = f"{len(results)} postings shown from {len(JOBS):,} open postings."
    return table, summary


with gr.Blocks(title="Tech job search") as demo:
    gr.Markdown(
        "# Tech job search\n"
        "Search open postings from about 90 tech companies (public applicant-tracking feeds). "
        "Ranking uses TF-IDF word and character n-grams with cosine similarity."
    )
    with gr.Row():
        query = gr.Textbox(label="Job title or skill", placeholder="e.g. machine learning engineer")
        location = gr.Textbox(label="Location contains (optional)", placeholder="e.g. London, Remote, Paris")
        top_k = gr.Slider(label="Results", minimum=5, maximum=50, step=5, value=10)
    button = gr.Button("Search", variant="primary")
    status = gr.Markdown()
    output = gr.Dataframe(headers=HEADERS, wrap=True, interactive=False)

    button.click(run_search, inputs=[query, location, top_k], outputs=[output, status])
    query.submit(run_search, inputs=[query, location, top_k], outputs=[output, status])


if __name__ == "__main__":
    demo.launch()
