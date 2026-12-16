#!/usr/bin/env bash
# Apache Doris speaks the MySQL wire protocol; the leg runs the battery
# through the stock MySQL ADBC driver with the shared MySqlDialect — whose
# backtick quoting is what Doris needs (#628). The all-in-one image boots
# FE and BE together; readiness probes the MySQL-protocol handshake (the
# image ships no client binary).
set -euo pipefail
source "$(dirname "$0")/_lib.sh"

docker run -d --name db \
  -p 9030:9030 \
  apache/doris:all-in-one-4.1.5
# The FE answers the MySQL handshake before any backend is alive, and DDL
# issued in that window fails with "Failed to find enough backend" — so
# readiness requires SHOW BACKENDS to report a live one. No client binary
# ships in the image, so probing goes through a throwaway mysql container.
doris_ready() {
  mysql_handshake_ready 9030 || return 1
  docker run --rm --network host mysql:8.4 \
    mysql -h127.0.0.1 -P9030 -uroot -e "SHOW BACKENDS" 2>/dev/null | grep -q "true"
}
wait_for doris doris_ready
# Create the database the battery lands in.
docker run --rm --network host mysql:8.4 \
  mysql -h127.0.0.1 -P9030 -uroot -e "CREATE DATABASE IF NOT EXISTS ggsql"
export_uri doris "doris://root@localhost:9030/ggsql"
