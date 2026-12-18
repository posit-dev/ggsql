#!/usr/bin/env bash
# Presto shares its engine family with Trino, so the readiness probe is the
# same two-stage check (see trino.sh): /v1/info no longer starting, then a
# statement followed to completion through its nextUri pages — with
# X-Presto-User in place of Trino's header, which Presto ignores (the
# statement POST would 401 forever).
set -euo pipefail
source "$(dirname "$0")/_lib.sh"

docker run -d --name db -p 8080:8080 prestodb/presto:latest
presto_ready() {
  curl -sf http://localhost:8080/v1/info | grep -q '"starting":false' || return 1
  local resp next
  resp=$(curl -sf -X POST -H "X-Presto-User: test" -d "SELECT 1" \
    http://localhost:8080/v1/statement) || return 1
  for _ in $(seq 1 60); do
    grep -q '"error"' <<<"$resp" && return 1
    next=$(jq -r '.nextUri // empty' <<<"$resp")
    [ -z "$next" ] && return 0
    sleep 1
    resp=$(curl -sf -H "X-Presto-User: test" "$next") || return 1
  done
  return 1
}
wait_for presto presto_ready
# The driver picks TLS from the URI scheme; ggsql rewrites presto:// to
# http:// for plaintext servers (see DriverUri::SchemeAsHttp).
export_uri presto "presto://test@localhost:8080/memory/default"
