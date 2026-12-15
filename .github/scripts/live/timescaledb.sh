#!/usr/bin/env bash
# Pseudo-leg: TimescaleDB is PostgreSQL with an extension, so its container
# exercises the shared PostgresDialect over the stock PostgreSQL ADBC
# driver (see the redshift leg for the same pattern).
set -euo pipefail
source "$(dirname "$0")/_lib.sh"

docker run -d --name db \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=ggsql \
  -p 5432:5432 timescale/timescaledb-ha:pg17
wait_for timescaledb docker exec db pg_isready -U postgres
export_uri timescaledb "timescaledb://postgres:postgres@localhost:5432/ggsql"
