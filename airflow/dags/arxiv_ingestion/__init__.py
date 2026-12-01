"""Airflow task code for arXiv ingestion.

The application code is mounted at /opt/airflow/src and imported as the ``src``
package, so /opt/airflow must be on sys.path. compose sets PYTHONPATH for that;
this fallback runs before any module of the package, so every DAG can import
``src`` whatever it imports first (a per-module path fix only worked when that
module happened to be imported first).
"""

import sys
from pathlib import Path

# .../dags/arxiv_ingestion/__init__.py -> the directory holding dags/ and src/
_APP_ROOT = str(Path(__file__).resolve().parents[2])
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)
