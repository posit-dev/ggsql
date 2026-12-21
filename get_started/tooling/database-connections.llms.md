# Database connections

ggsql connects to databases through a connection URI. The same URI syntax is accepted by the [CLI](cli.llms.md), by the `-- @connect:` comment in the [Jupyter kernel and Quarto](jupyter-quarto.llms.md), and by the [Positron / VS Code extension](positron-vscode.llms.md). When no connection is given, ggsql uses an empty in-memory DuckDB database, equivalent to `duckdb://memory`.

## Supported databases

Beyond `duckdb://` and `sqlite://`, ggsql speaks directly to the databases below through backend-specific schemes. Each scheme carries a SQL dialect so generated queries use the backend’s own type names, functions, and quoting.

| Scheme | Aliases | Notes |
|----|----|----|
| `adbc://` |  | `adbc://<driver-name-or-path>?uri=…` for any ADBC driver |
| `aurora://` |  | Uses the PostgreSQL dialect and ADBC driver; untested against a live server |
| `azuresql://` |  | Uses the SQL Server dialect and ADBC driver; untested against a live server |
| `bigquery://` |  | Geography is WGS84-only; reprojection fails server-side |
| `chdb://` |  | Embedded ClickHouse engine, in-process via `dbc install chdb`; spatial not supported |
| `clickhouse://` |  | Spatial not supported |
| `cockroachdb://` |  | Uses the PostgreSQL dialect; ODBC only (the PostgreSQL ADBC driver’s binary-COPY reads are unimplemented) |
| `databricks://` |  |  |
| `datafusion://` |  | Spatial not supported; in-memory cache added automatically |
| `doris://` |  | Uses the MySQL dialect and ADBC driver. Same stat-layer limitations as StarRocks, plus no temporal smooths (interval arithmetic stops at SECOND) |
| `drill://` |  | Spatial not supported; in-memory cache added automatically |
| `druid://` |  | No date/time/boolean types; in-memory cache added automatically |
| `exasol://` |  |  |
| `fabric://` |  | Uses the SQL Server dialect and ADBC driver; untested against a live server |
| `flightsql://` |  | ADBC Flight SQL endpoint |
| `greenplum://` |  | Uses the PostgreSQL dialect and ADBC driver; untested against a live server |
| `mariadb://` |  | Uses the MariaDB ADBC driver (`dbc install mariadb`) |
| `monetdb://` |  |  |
| `mssql://` | `sqlserver://` | Spatial not supported |
| `mysql://` |  |  |
| `odbc://` |  | Raw ODBC connection string, e.g. `odbc://Driver=…;Server=…`; the dialect is detected from the driver or DBMS name |
| `oracle://` |  | Spatial not supported |
| `planetscale://` |  | Uses the MySQL dialect and ADBC driver; untested against a live server |
| `postgres://` | `postgresql://` | PostGIS used for spatial features |
| `presto://` |  | Uses the Trino dialect; Presto ADBC driver (`dbc install --pre presto`, prerelease). Plaintext connections only — TLS parameters are rejected (the driver picks TLS from the URI scheme, and ggsql rewrites `presto://` to `http://`; use `adbc://presto?uri=presto://…:8443/…&ssl_ca=…` for TLS) |
| `questdb://` |  | Uses the PostgreSQL dialect; ODBC only (the PostgreSQL ADBC driver’s startup introspection fails) |
| `redshift://` |  |  |
| `singlestore://` |  | Uses the MySQL dialect; SingleStore ADBC driver (`dbc install --pre singlestore`, prerelease). No density/violin layers (recursive CTEs unsupported) |
| `snowflake://` |  |  |
| `spark://` |  | Uses the Databricks dialect; Spark ADBC driver (`dbc install spark`); untested against a live server |
| `starrocks://` |  | Uses the MySQL dialect and ADBC driver. No boxplot/density/violin layers, percentile aggregates, or kernel smooths (correlated subqueries and recursive CTEs unsupported) |
| `synapse://` |  | Uses the SQL Server dialect and ADBC driver; untested against a live server |
| `tidb://` |  | Uses the MySQL dialect and ADBC driver |
| `timescaledb://` | `timescale://` | Uses the PostgreSQL dialect and ADBC driver |
| `trino://` |  | In-memory cache added automatically (no temp tables) |
| `vitess://` |  | Uses the MySQL dialect and ADBC driver; untested against a live server |
| `yugabytedb://` | `yugabyte://` | Uses the PostgreSQL dialect; ODBC only (same binary-COPY limitation as CockroachDB) |

Two caveats on the table above. *Untested against a live server* means the scheme, dialect and driver wiring are verified but no live backend runs in CI — expect rough edges and please report them. Where a backend is noted as lacking certain layers (StarRocks, Doris, SingleStore), the limitation is the server’s SQL, not ggsql’s: those layers need correlated subqueries, recursive CTEs, or sub-second interval arithmetic the server rejects, so affected queries fail with a server error rather than returning wrong results. Everything else — filtering, grouping, ordering, temporal handling, aggregates — works fully.

### Reader selection: ADBC first, ODBC fallback

For the schemes above, ggsql first tries to load an ADBC driver library. If none is found, it falls back to ODBC automatically when the connection can be described — no flag required:

    # ADBC: loads libadbc_driver_postgresql from the ADBC driver paths
    postgres://user:secret@db.internal:5432/sales

    # ODBC fallback, DSN-based
    postgres://db.internal/sales?DSN=pg-warehouse

    # ODBC fallback, explicit driver
    mysql://u@db.internal/shop?Driver={MySQL ODBC 9.0}

ADBC drivers are never bundled. The easiest way to install them is [dbc](https://docs.columnar.tech/dbc/), the ADBC driver manager CLI — e.g. `dbc install postgresql` installs the PostgreSQL driver into the standard user driver directory where ggsql will find it. Otherwise ggsql discovers drivers via the `ADBC_DRIVER_PATH` environment variable and the usual system/user ADBC driver directories. To point at a specific driver build, set a per-scheme override, e.g. `GGSQL_POSTGRES_ADBC_DRIVER=/opt/drivers/libadbc_driver_postgresql.so`. The ODBC driver can likewise be named with `GGSQL_POSTGRES_ODBC_DRIVER=PostgreSQL Unicode`.

To force the ODBC path even when an ADBC driver is installed, add `reader=odbc` to the URI’s query string:

    postgres://user@db.internal/sales?Driver={PostgreSQL Unicode}&reader=odbc

If the ADBC driver loads but the connection itself fails (bad credentials, unreachable host), ggsql reports that error rather than silently falling back — use `reader=odbc` to bypass ADBC in that situation.

### Automatic caching

ggsql stages intermediate results (materialized CTEs, stat transforms) in temporary tables. When a backend cannot host them, the connection is wrapped in an in-memory DuckDB (or SQLite) caching reader automatically — you do not need the CLI’s `--cache` flag or the `<cache>+<primary>://` form:

- Some backends never support temp tables (Trino, Druid, Drill, DataFusion); their dialects say so and the cache is always added.
- Every other backend is probed once on connect with a `CREATE TEMP TABLE` roundtrip. A failure — typically a read-only account — wraps the connection in a cache, and only your own queries hit the server.

To opt out (for example while debugging), add `cache=off` to the URI’s query string; queries that need temp tables will then fail with the backend’s own error.
