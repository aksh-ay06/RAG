"""Hourly: make the full text of waiting papers searchable.

The daily DAG parses its newest papers with Docling, which is thorough but slow. This one
works through all the others with the quick parser, at the rate arXiv allows (one request
every 3 seconds, about 1,000 papers per run), and then indexes them.
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from arxiv_ingestion.fetching import drain_pdf_backlog
from arxiv_ingestion.indexing import index_papers_hybrid

with DAG(
    "arxiv_pdf_backlog",
    description="Read the PDFs the daily run had no time for, and index them",
    schedule="@hourly",
    start_date=datetime(2025, 8, 8),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "arxiv-curator", "retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["arxiv", "papers", "pdf"],
) as dag:
    drain = PythonOperator(task_id="drain_pdf_backlog", python_callable=drain_pdf_backlog, pool="arxiv_requests")
    index = PythonOperator(task_id="index_papers_hybrid", python_callable=index_papers_hybrid, pool="search_index_writer")
    drain >> index
