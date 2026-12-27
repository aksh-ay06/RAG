#!/bin/bash
set -e

# Airflow keeps its metadata in its own Postgres database (see compose.yml).
# Create it on first start; the server's init scripts only run on an empty volume.
echo "Ensuring the Airflow metadata database exists..."
python - <<'PY'
import os
from urllib.parse import unquote, urlparse

import psycopg2

url = urlparse(os.environ["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"].replace("postgresql+psycopg2://", "postgresql://"))
name = url.path.lstrip("/")
conn = psycopg2.connect(
    host=url.hostname, port=url.port or 5432, user=unquote(url.username), password=unquote(url.password or ""), dbname="postgres"
)
conn.autocommit = True  # CREATE DATABASE cannot run inside a transaction
with conn.cursor() as cur:
    cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,))
    if cur.fetchone() is None:
        cur.execute(f'CREATE DATABASE "{name}"')
        print(f"Created database {name}")
conn.close()
PY

# Create or upgrade the Airflow schema (idempotent)
echo "Migrating Airflow database..."
airflow db migrate

# One slot: the daily indexing task and the full rebuild never write the search
# index at the same time (idempotent, safe to re-run on every start).
airflow pools set search_index_writer 1 "Serializes writes to the OpenSearch index"
airflow pools set arxiv_requests 1 "One job at a time talks to arXiv, to respect its rate limit"

# Create the admin user. Set AIRFLOW_ADMIN_PASSWORD in .env; the "admin"
# fallback is for local development only.
if [ -z "${AIRFLOW_ADMIN_PASSWORD}" ]; then
    echo "WARNING: AIRFLOW_ADMIN_PASSWORD is not set; using the development default. Do not expose this instance."
fi
echo "Creating admin user..."
airflow users create \
    --username admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@example.com \
    --password "${AIRFLOW_ADMIN_PASSWORD:-admin}" || echo "Admin user already exists"

# Start webserver in background without --daemon so logs go to stdout
# and there are no PID file conflicts on container restart
echo "Starting Airflow webserver..."
airflow webserver --port 8080 &

# Start scheduler as the main process (exec replaces the shell so Docker
# signals are delivered directly to the scheduler)
echo "Starting Airflow scheduler..."
exec airflow scheduler
