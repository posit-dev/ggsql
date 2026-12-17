#!/usr/bin/env bash
# YugabyteDB's YSQL API speaks the Postgres wire protocol; the leg runs the
# battery through the stock PostgreSQL ADBC driver with the shared
# PostgresDialect.
set -euo pipefail
source "$(dirname "$0")/_lib.sh"

docker run -d --name db \
  -p 5433:5433 \
  yugabytedb/yugabyte:latest bin/yugabyted start --background=false
# The image ships no usable client for probing from the runner; a
# throwaway postgres container's psql is the reliable readiness check.
wait_for yugabytedb docker run --rm --network host postgres:17 \
  psql postgres://yugabyte@localhost:5433/yugabyte -c "SELECT 1"
# ODBC-only backend (see the registry note): no reader= forcing needed,
# dispatch falls through to psqlODBC on its own.
export_uri yugabytedb "yugabytedb://yugabyte@localhost:5433/yugabyte?Driver={PostgreSQL Unicode}"
