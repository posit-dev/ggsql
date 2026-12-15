#!/usr/bin/env bash
# YugabyteDB's YSQL API speaks the Postgres wire protocol; the leg runs the
# battery through the stock PostgreSQL ADBC driver with the shared
# PostgresDialect.
set -euo pipefail
source "$(dirname "$0")/_lib.sh"

docker run -d --name db \
  -p 5433:5433 \
  yugabytedb/yugabyte:latest bin/yugabyted start --background=false
wait_for yugabytedb docker exec db /home/yugabyte/bin/ysqlsh -h localhost -U yugabyte -d yugabyte -c "SELECT 1"
export_uri yugabytedb "yugabytedb://yugabyte@localhost:5433/yugabyte"
