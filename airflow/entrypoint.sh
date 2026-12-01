#!/bin/bash
set -e

# Initialize Airflow database
echo "Initializing Airflow database..."
airflow db init

# One slot: the daily indexing task and the full rebuild never write the search
# index at the same time (idempotent, safe to re-run on every start).
airflow pools set search_index_writer 1 "Serializes writes to the OpenSearch index"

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
