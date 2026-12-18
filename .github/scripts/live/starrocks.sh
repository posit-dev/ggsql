#!/usr/bin/env bash
# StarRocks speaks the MySQL wire protocol; the leg runs the battery
# through the stock MySQL ADBC driver with the shared MySqlDialect. The
# all-in-one image boots FE and BE together and takes a while; readiness
# probes the MySQL-protocol handshake (the image ships no client binary).
set -euo pipefail
source "$(dirname "$0")/_lib.sh"

docker run -d --name db \
  -p 9030:9030 \
  starrocks/allin1-ubuntu:4.1-latest
wait_for starrocks mysql_handshake_ready 9030
# No client binary ships in the image; a throwaway mysql container creates
# the database the battery lands in.
docker run --rm --network host mysql:8.4 \
  mysql -h127.0.0.1 -P9030 -uroot -e "CREATE DATABASE IF NOT EXISTS ggsql"
export_uri starrocks "starrocks://root@localhost:9030/ggsql"
