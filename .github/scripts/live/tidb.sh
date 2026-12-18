#!/usr/bin/env bash
# TiDB speaks the MySQL wire protocol; the leg runs the battery through the
# stock MySQL ADBC driver with the shared MySqlDialect. The container ships
# no client binary, so readiness probes the protocol handshake instead.
set -euo pipefail
source "$(dirname "$0")/_lib.sh"

docker run -d --name db \
  -p 4000:4000 \
  pingcap/tidb:v8.5.7
wait_for tidb mysql_handshake_ready 4000
export_uri tidb "tidb://root@localhost:4000/test"
