"""Manually triggered: rebuild the search index from PostgreSQL.

Trigger from the Airflow UI ("Trigger DAG w/ config") or CLI:
    airflow dags trigger arxiv_reindex_all
    airflow dags trigger arxiv_reindex_all --conf '{"recreate_index": true}'

Search keeps working in both modes. By default documents are replaced in place.
recreate_index (needed for mapping or index-setting changes) builds a new index
alongside the live one and swaps the alias atomically when it is complete; if
more than 1% of papers fail, the swap is aborted and the old index stays live.
"""

from datetime import datetime

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.python import PythonOperator
from arxiv_ingestion.reindex import rebuild_search_index

with DAG(
    "arxiv_reindex_all",
    description="Rebuild the OpenSearch index from PostgreSQL (manual trigger only)",
    schedule=None,
    start_date=datetime(2025, 8, 8),
    catchup=False,
    max_active_runs=1,
    params={
        "recreate_index": Param(
            False, type="boolean", description="Build a new index side by side and swap it in (for mapping changes)"
        )
    },
    tags=["arxiv", "maintenance", "hybrid-search"],
) as dag:
    # Same single-slot pool as the daily indexing task: one index writer at a time.
    PythonOperator(task_id="rebuild_search_index", python_callable=rebuild_search_index, pool="search_index_writer")
