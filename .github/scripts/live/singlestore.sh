#!/usr/bin/env bash
# SingleStore speaks the MySQL wire protocol; the leg runs the battery
# through the Foundry singlestore ADBC driver with the shared MySqlDialect.
# The dev image ships no client binary, so readiness probes the
# MySQL-protocol handshake.
set -euo pipefail
source "$(dirname "$0")/_lib.sh"

docker run -d --name db \
  -e ROOT_PASSWORD=singlestore \
  -p 3306:3306 \
  ghcr.io/singlestore-labs/singlestoredb-dev:latest
wait_for singlestore mysql_handshake_ready 3306
# The dev image creates no databases. Its bundled client fails auth as
# 'root'@'localhost' (ROOT_PASSWORD applies over TCP), so a throwaway mysql
# container creates the one the battery lands in.
docker run --rm --network host mysql:8.4 \
  mysql -h127.0.0.1 -P3306 -uroot -psinglestore -e "CREATE DATABASE IF NOT EXISTS ggsql"
export_uri singlestore "singlestore://root:singlestore@localhost:3306/ggsql"
