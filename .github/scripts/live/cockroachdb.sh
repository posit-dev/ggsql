#!/usr/bin/env bash
# CockroachDB speaks the Postgres wire protocol; the leg runs the battery
# through the stock PostgreSQL ADBC driver with the shared PostgresDialect.
set -euo pipefail
source "$(dirname "$0")/_lib.sh"

docker run -d --name db \
  -p 26257:26257 \
  cockroachdb/cockroach:latest start-single-node --insecure
wait_for cockroachdb docker exec db ./cockroach sql --insecure -e "SELECT 1"
# Over ODBC: the pgx-based ADBC driver reads results via binary COPY TO,
# which CockroachDB doesn't implement (see the workflow matrix note).
export_uri cockroachdb "cockroachdb://root@localhost:26257/defaultdb?reader=odbc&Driver={PostgreSQL Unicode}"
