#!/usr/bin/env bash
# In-process through the Foundry chdb driver (installed by the workflow's
# dbc step) — no server, no container, like the datafusion leg. The test
# builds its own chdb:// reader and is gated on this flag rather than a URI.
set -euo pipefail

echo "GGSQL_TEST_CHDB=1" >> "$GITHUB_ENV"
echo "exported GGSQL_TEST_CHDB"
