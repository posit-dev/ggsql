#!/usr/bin/env bash
# QuestDB speaks the Postgres wire protocol (pgwire, port 8812); the leg
# runs the battery through the stock PostgreSQL ADBC driver with the shared
# PostgresDialect. Readiness polls the HTTP console port instead — pgwire
# accepts TCP before the server finishes bootstrapping.
set -euo pipefail
source "$(dirname "$0")/_lib.sh"

docker run -d --name db \
  -p 8812:8812 -p 9000:9000 \
  questdb/questdb:latest
wait_for questdb curl -sf http://localhost:9000
# Over ODBC: the pgx-based ADBC driver's startup type-introspection query
# fails on QuestDB's pgwire implementation (see the workflow matrix note).
export_uri questdb "questdb://admin:quest@localhost:8812/qdb?reader=odbc&Driver={PostgreSQL Unicode}"
