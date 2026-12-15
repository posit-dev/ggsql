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
wait_for doris mysql_handshake_ready 9030
# No client binary ships in the image; a throwaway mysql container creates
# the database the battery lands in.
docker run --rm --network host mysql:8.4 \
  mysql -h127.0.0.1 -P9030 -uroot -e "CREATE DATABASE IF NOT EXISTS ggsql"
export_uri doris "doris://root@localhost:9030/ggsql"
