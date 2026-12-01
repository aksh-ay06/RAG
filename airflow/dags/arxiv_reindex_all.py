"""Manually triggered: rebuild the search index from PostgreSQL.

Trigger from the Airflow UI ("Trigger DAG w/ config") or CLI:
    airflow dags trigger arxiv_reindex_all
    airflow dags trigger arxiv_reindex_all --conf '{"recreate_index": true}'

recreate_index drops and recreates the index (needed only for mapping changes);
search is unavailable until the rebuild completes. Without it, documents are
replaced in place and search keeps working.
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
    params={"recreate_index": Param(False, type="boolean", description="Drop and recreate the index first")},
    tags=["arxiv", "maintenance", "hybrid-search"],
) as dag:
    PythonOperator(task_id="rebuild_search_index", python_callable=rebuild_search_index)
