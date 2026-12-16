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
# The FE answers the MySQL handshake (and even SHOW BACKENDS' Alive flag)
# before a backend can actually host tablets, and DDL issued in that
# window fails with "replication num ... available backend num is 0" — so
# readiness is defined as a probe table round-trip succeeding. No client
# binary ships in the image, so probing goes through a throwaway mysql
# container.
doris_ready() {
  mysql_handshake_ready 9030 || return 1
  docker run --rm --network host mysql:8.4 \
    mysql -h127.0.0.1 -P9030 -uroot -e "
      CREATE DATABASE IF NOT EXISTS ggsql;
      CREATE TABLE IF NOT EXISTS ggsql.__probe (id INT)
        DUPLICATE KEY(id) DISTRIBUTED BY HASH(id) BUCKETS 1
        PROPERTIES ('replication_num' = '1');
      DROP TABLE IF EXISTS ggsql.__probe" 2>/dev/null
}
wait_for doris doris_ready
export_uri doris "doris://root@localhost:9030/ggsql"
