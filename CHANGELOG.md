## Unreleased

### Added

- New connection backends riding existing dialects (#570): the PostgreSQL
  wire family (`aurora://`, `timescaledb://`, `greenplum://`,
  `cockroachdb://`, `yugabytedb://`, `questdb://`), the MySQL wire family
  (`tidb://`, `singlestore://`, `starrocks://`, `doris://`, `planetscale://`,
  `vitess://` — the Doris mapping also fixes its double-quoted-identifier
  failures from #628), the SQL Server family (`azuresql://`, `fabric://`,
  `synapse://`), `presto://` (Trino dialect, own ADBC driver), `spark://`
  (Databricks dialect, own ADBC driver — previously a `databricks://` alias),
  and `chdb://` (the embedded ClickHouse engine, in-process via
  `dbc install chdb`). Each resolves to its family's dialect and ADBC driver
  with no extra configuration, except CockroachDB, YugabyteDB and QuestDB,
  which are ODBC-only: the PostgreSQL ADBC driver's binary-COPY result reads
  (unimplemented on the former two) and startup introspection (rejected by
  QuestDB) would fail at query time after a successful connect, so dispatch
  falls through to ODBC directly. Live CI legs cover the container-available
  members.
- The line, path, area, ribbon and polygon layers accept an
  `interpolate` setting selecting how their vertices are connected:
  `'linear'` (the default, straight segments), `'bspline'` (an approximating
  B-spline), `'s9'`, or `'catmull-rom'` (splines passing through every
  point). The plot renderer fits each family with its own spline geom; the
  Vega-Lite writer maps them onto its closest mark interpolations.
- `SCALE` settings `breaks` and `minor_breaks` now reject invalid temporal
  interval strings (e.g. `'2 moths'`) with a validation error, instead of
  silently falling back to default breaks (#596).
- Scales gained a `missing` setting, the equivalent of ggplot2's `na.value`:
  `SCALE color SETTING missing => 'gray'` maps missing (`null`) data to a
  fixed output value instead of leaving it unmapped (continuous/binned) or
  giving the null level a range slot (discrete/ordinal). Available on
  continuous, binned, discrete and ordinal scales for non-position
  aesthetics (#605).
- Bundled DuckDB connections now load the ICU extension on open, installing
  it once per machine when missing (cached in the user's DuckDB extension
  directory; failures are ignored, so offline machines keep working). This
  enables timestamptz arithmetic and casts, `AT TIME ZONE` and locale-aware
  collations out of the box, matching DuckDB's own documentation which
  describes ICU as built in (#591).

### Changed

- The Jupyter kernel now reports parse and validation failures with their
  line/column location, matching the cell's lines (meta-command lines
  included), and a query with several errors is reported as `MultipleError`,
  listing each with its own kind and location.
- **Breaking** `GgsqlError` gained a `Multiple` variant for reporting several
  errors as one value, each keeping its own kind and location; validation no
  longer flattens a failing query's errors into one message.
- The histogram's `density` computed variable now divides the bin fraction
  by the binwidth, so the histogram's total area is 1 and it aligns with
  the density layer when both are remapped to density (#289). The previous
  behaviour — the plain per-group fraction of the total count — is still
  available under the new `fraction` computed variable.
- **Breaking** query validation has been reworked to only parse the full query
  once. Generally, it has become more strict and no longer muffles errors
  about misspecified aesthetics.
    - `validate()` now returns `ResolvedQuery` instead of `Result<Validated>`.
      Validity, errors and warnings live on its `diagnostics`; the parse tree
      and specs are behind `outcome` (`QueryOutcome`)
    - The `Validated` struct is removed (`sql()`, `visual()`, `has_spec()`,
      `tree()`, `invalid_reason()`); `SourceTree::extract_sql()` /
      `extract_spec()` replace `sql()` / `visual()`
    - `prepare_data_with_reader()`, `resolve_plot_with_reader()` and
      `resolve_table_with_reader()` are no longer public API
    - `SourceTree` no longer borrows the query string; `SourceTree::new`
      takes `impl Into<String>`
    - `Coord::map()` returns `Result<Self, String>` instead of `Self`
    - Facet `resolve_properties()` no longer returns a `Result`
    - `VISUALISE` without layers is now an error
- Parse errors have been rewritten to be diagnostically useful: they carry a
  source location (`Parse error: ... (at line 2, column 5)`) and name what
  belongs at the error position, with targeted messages for common mistakes —
  a missing comma, a misspelled geom, scale type or transform (with a
  suggestion), a malformed `LABEL` assignment, a misplaced `FACET BY` —
  instead of a generic "Parse tree contains errors".
    - **Breaking** `GgsqlError::ParseError` now carries an `ErrorContext`
      (holding the source `Location`) alongside the message; construct errors
      via `GgsqlError::parse` / `validation` / `reader` / `writer` /
      `internal`, and read the message via `message()`
    - **Breaking** `Diagnostics::errors()` returns `&[GgsqlError]`; the
      `ValidationError` struct is removed and `ValidationWarning` no longer
      has a `location` field
    - **Breaking** `Location`'s `line` and `column` are now `Range<usize>`
      spans (byte-based columns); `SourceTree::validate()` returns
      `Vec<GgsqlError>` instead of `Result<()>`
- The plot renderer dependency (the backend of the `png`, `jpeg`, `tiff`,
  `webp`, `svg`, `pdf` and `hep` writers) has been updated to hephaestus
  0.6.1. Rendered output is unchanged except that Cartesian axis titles now
  stand ~2.75pt further off the axis chrome, an upstream fix.
- `mariadb://` connection URIs now resolve to the dedicated MariaDB ADBC
  driver (`dbc install mariadb`) instead of the MySQL driver. The Foundry
  dropped MariaDB support from the MySQL driver in 0.9.0 (its server-side
  query cancellation probes `@@server_uuid`, a MySQL-only variable), so
  MariaDB connections through the MySQL driver now fail at connect time.
- The VS Code / Positron extension has moved to its own repository,
  [posit-dev/ggsql-vscode](https://github.com/posit-dev/ggsql-vscode), and now
  releases on its own schedule. The kernel bundled into its VSIX builds comes
  from the `ggsql-jupyter` PyPI release.

### Fixed

- A trailing semicolon on a plain SQL statement is now stripped before the
  statement is sent to the backend. Backends that reject a terminator inside
  the statement text, such as Presto/Trino over ODBC, no longer fail with a
  syntax error on `SELECT ...;` (#648).
- The Jupyter kernel's statement-completeness check (what decides whether the
  console executes or waits on the continuation prompt) now ignores `--` and
  `/* */` comments. A comment mentioning `VISUALISE` or containing an
  unmatched quote no longer leaves a runnable statement stuck on `...` (#648).
- The ODBC reader now speaks the wide (UTF-16) ODBC API for all text —
  connection strings, SQL statements, bound parameters, column names,
  diagnostics and fetched text values — instead of passing UTF-8 bytes
  through the narrow ("ANSI") entry points. Non-ASCII string literals in
  queries against MS SQL Server (and other drivers that convert narrow text
  via the client locale) were corrupted to mojibake, so filters on values
  like `Framkvæmdir` matched nothing (#650).
- `TIME` columns from DuckDB and ADBC connections now work with binned scales.
  These backends send microsecond times, which the Vega-Lite writer rejected
  with "Expected Time64(Nanosecond) array, got Time64(Microsecond)" (#635).
- `DRAW path` and `DRAW polygon` with a clause-level `ORDER BY` now preserve
  the original row order within ties (#304). SQL's `ORDER BY` leaves the
  order of equal keys unspecified, which could scramble the vertex sequence
  of these order-sensitive layers (e.g. `DRAW path ORDER BY "group"`). The
  executor now captures the pre-sort row sequence and appends it as an
  `ORDER BY` tiebreaker.

## 0.6.0 - 2026-12-07

### Added

- The smooth, density and violin layers now accept date, datetime and time
  value axes (#250). The computation runs on epoch-microsecond numbers and
  the result is converted back to timestamps, so a date axis stays a
  temporal axis (rendered as datetimes, with labels falling back to plain
  dates at midnight). Datetime labels at exact midnight now render as plain
  dates everywhere.
- Bar and histogram layers now support the `linewidth` and `linetype`
  aesthetics.
- New `TABULATE` clause renders a query result as a table instead of a
  plot. Tables are rendered via new `html` writer. `TABULATE` supports the
  following clauses:
  - `LABEL` sets (sub)titles, captions and overrides the display of column
    labels.
  - `SPAN` groups columns under a shared header cell (spanner).
  - `FORMAT` configures how a column's cells are displayed.
  - `FACET` sets row groups.
  - `SUMMARISE` computes aggregates over rows.
- `Writer::write_table` renders a resolved table, taking the new public
  `TableLayout` — the table's cells bundled with their column and row
  metadata.
- Text layers now have text boxes. The presence of the `background` aesthetic
determines whether text boxes get drawn and additional settings `padding`,
`radius` and `linewidth` style the box.
- Many layers now support `linecap` and `linejoin` settings for styling lines.
- The Positron extension now registers a ggsql data importer, so dragging a
  csv/tsv/parquet/json file into Positron offers to generate the ggsql code
  that loads it into a table, including any filters and sorts shown in the
  Data Explorer (#536).
- The Positron extension now registers a bundled agent skill, so agents
  automatically discover how to write and run ggsql queries (#536).
- In a Positron console, a query result can be opened in the Data Explorer
  from an "Open in Data Explorer" link under its table, with sorting,
  filtering, profiles, export and Convert to Code. The kernel serves this
  through a frontend-neutral results API, reached with `call_method` on the
  UI comm and turned on by the frontend (`--keep-results`), which keeps
  results in an in-memory cache of its own within one byte budget
  (`--results-max-bytes`, default 1 GB, or the `ggsql.resultsMemory`
  setting) and never changes the session's reader or dialect (#595).
- ODBC connections to Databricks now pick up Posit Workbench managed
  credentials, as Snowflake ones already did: when a connection string names
  the Workbench workspace in `Host=` and has no credentials of its own, the
  Workbench OAuth token is added.
  These tokens last about an hour; when a statement, a catalog lookup for the
  Connections pane, or registering or unregistering a table fails because its
  token has expired, ggsql reconnects with the current Workbench token and
  tries once more. Tables registered before the reconnect are gone after it.

### Changed

- Automatic break counts (`SCALE ... SETTING breaks => n`, and the default of
  5) now name the desired number of *visible* ticks: the break algorithm's
  grid brackets the data, and the terminal ticks that fall outside the domain
  used to be dropped with no replacement — a continuous scale over
  `[11000, 1.412e9]` kept only 2 of its 5 ticks. Resolution now re-asks with
  a larger count until the clipped set reaches the target, so axes and
  colorbars show the number of ticks asked for. Explicit break positions are
  unaffected.
- **Breaking**: The `SCALE ... RENAMING` sub clause is renamed to
  `SCALE ... LABEL`.
- **Breaking**: The `LABEL` clause is renamed to `TITLE`. The keyword `title`
  is now `main` and the `subtitle` keyword is now `sub`.
- On Posit Workbench, ODBC connections to Snowflake get the Workbench OAuth
  token only when `Server=` names the Workbench account (its public or
  PrivateLink hostname, or the host Workbench names) and the string sets no
  `Token=`, `UID=` with `PWD=`, or `Authenticator=` other than `oauth`. A
  string for another account no longer receives the token.
- ODBC connection strings are read with braced values (`{...}`) kept whole
  and keys matched exactly, so `ProxyUID=` is no longer read as `UID=`.
- Registering a DataFrame of more than 2,048 rows with the DuckDB reader
  appends it with DuckDB's Arrow appender rather than one `INSERT` per
  2,048-row chunk, about twice as fast on large frames (#617).
- **Breaking**: `TABULATE` is now a reserved word after `VISUALISE`/`TABULATE`,
  like `VISUALISE`. Reference a column named `tabulate` there quoted
  (`'tabulate'`); the SQL part of a query is unaffected.
- The reader/dialect layer was refactored around a central dialect registry with
  per-database dialect implementations (#569). As part of this, some
  previously-public items changed: the `CacheBackend` trait moved to a
  test-support module, `CachingReader::new` is now test-only, and
  `Spec::layer_sql`/`Spec::stat_sql` were removed.
- Scale resolution now detects and converts temporal-unit mismatches and errors
  on unrepresentable ranges instead of producing silently wrong scales (#569).
- `Plot.labels` field is no longer `Option<Labels>` but plain `Labels`.
- Scale internals now build on the `zygos` crate: numeric transform math,
  break/tick selection, color ramps, the named palette tables,
  shape/linetype lookups, and out-of-bounds policies live there and are
  delegated to. Break and tick selection comes from zygos wholesale, so tick
  positions and counts may differ from previous releases:
  - the default `breaks` count is 5 (was 7), which also changes the default
    number of bins on binned scales;
  - pretty breaks use zygos's Wilkinson Extended weights, favouring steps of 2
    and ticks that stay within the data (e.g. 0–100 gives 0, 20, …, 100);
    `square` and `exp*` scales use them too, in data space;
  - log breaks follow the 1-2-5 pattern on every decade rather than being
    thinned to the requested count (3 and 7 join it over narrow spans when
    more breaks are asked for; very wide spans keep only powers);
    `pretty => false` no longer switches log scales to powers only;
  - `asinh`/`pseudo_log*` breaks reach closer to zero on each side, and
    `pseudo_log2`/`pseudo_ln` place them at powers of their own base;
  - log-family minor breaks are the whole-number multiples between powers
    (2, 3, …, 9 for base 10) rather than even steps in log space; a
    `minor_breaks` count only switches them on or off;
  - temporal breaks, automatic or from an interval, start from a calendar grid
    sized to the interval (e.g. "3 months" from Feb 15 → Jan, Apr, Jul), and
    `TIME` interval breaks step across minute/hour boundaries; automatic
    temporal minor breaks fall on the calendar sub-interval (quarters under
    years, weeks under months, …) instead of three evenly spaced per interval.
- The built-in SVG/PDF/HEP and raster writers moved to hephaestus 0.5.0.
  Consequences:
  - axis tick labels that would overlap are now culled (the outermost labels
    always survive), instead of being drawn on top of each other;
  - dashed linetypes in those writers now measure dash lengths in multiples of
    the line width, as documented and as the Vega-Lite writer does — dashed
    lines render with visibly different (correct) proportions, and a dashed
    line whose width varies within a layer now keeps its pattern instead of
    falling back to a uniform stroke;
  - log-scale breaks on exotic bases (e.g. `ln`, base 2) no longer collide,
    and a base-2 scale gets minor breaks at the geometric midpoint.
- Break labels are rendered by `zygos`'s label engine: the `RENAMING` clause
  (explicit renames, `NULL` suppressions, and the `* => '...'` template) is
  kept as a value-keyed `zygos::LabelSpec` on `Scale` and re-rendered against
  the current breaks on every read instead of being folded into a static
  string map at resolution time. Consequences:
  - shared `{}` decimal precision is derived from the un-renamed breaks only;
  - negative numbers render with U+2212 MINUS SIGN everywhere;
  - `{:time}` and `{:num}` use zygos's hand-rolled strftime/printf subsets
    (the `sprintf` dependency is gone); `%c %x %X %v` and the timezone tokens
    `%z %Z` are unsupported, as before;
  - new template extensions: `{:num %S}` for SI-prefixed notation
    (`{:num %.2S}` → `1.2M`), the `!` flag for Unicode scientific notation
    (`{:num %!.2e}` → `1.23 × 10³`), and further placeholders (`{:abbr N}`,
    `{:bytes}`, `{:duration}`, `{:ordinal}`); placeholder keywords are now
    ASCII-case-insensitive;
  - unquoted numeric RENAMING keys are typed (`RENAMING 10 => 'ten'` matches
    the string category `"10"`); quoted keys keep matching breaks by their
    text form as before.
- **Breaking (library API):** `Scale::label_mapping` and `Scale::label_template`
  are replaced by a single `label_spec: zygos::LabelSpec` field; the folded
  string map is available on demand via the `Scale::label_mapping()` method,
  and `format::apply_label_template` is gone (`format::label_elements` takes
  its place).
- **Breaking (library API):** the scale module's public surface shrank with
  the move to `zygos`. Removed: the `plot::scale::shape` module including
  `shape_to_svg_path`; the ~85 named palette table constants in
  `plot::scale::palettes` (`GGSQL10`, `VIRIDIS`, … — the `get_*_palette`
  lookups remain); the hand-rolled break functions `wilkinson_extended`,
  `pretty_breaks`, `log_breaks`, `exp_pretty_breaks`, `minor_breaks_log`,
  `minor_breaks_sqrt`, `minor_breaks_symlog`, `trim_breaks`,
  `trim_temporal_breaks` and `derive_minor_interval` (their zygos
  counterparts are re-exported where ggsql still uses them);
  `colour::ColorSpace` is now a re-export of zygos's, whose linear-RGB
  variant is named `Srgb` rather than `LinearRgb`.
- The CLI now always prints query warnings (e.g. extra `VISUALISE`/`TABULATE`
  statements being ignored) to stderr, not only with `-v`.
- The Jupyter kernel's transport moved from the `zeromq` crate to `omq-tokio`
  (#618). Replies to clients that disconnect while a request is in flight are
  now discarded by the ROUTER sockets instead of erroring, and on shutdown the
  control and IOPub sockets drain with a one-second linger so the shutdown
  reply and the final idle status reach the client. The standalone kernel now
  requires Rust 1.93; the library keeps its existing toolchain.
- Replaced `CLAUDE.md` files with `AGENTS.md` files.
- A Positron console now shows a long query result that can be opened in the
  Data Explorer as its first 10 rows, followed by a count of the rest, rather
  than up to 100; a result of up to 20 rows is still shown whole, and one that
  could not be kept still shows up to 100. The number is set by the
  `ggsql.consoleRows` setting (#595).

### Fixed

- Map projections handle non-finite projected coordinates: positions behind
  an orthographic horizon are culled rather than poisoning extents and break
  generation, and a full-globe frame (e.g. `PROJECT TO robinson` over the
  whole world) takes its graticule extent from the visible area rather than
  the frame's inverse-projected corners.
- A log scale whose domain spans less than a decade now gets tick marks and
  labels again. The 1-2-5 break stops can all fall outside such a domain
  (e.g. `Temp` in the airquality dataset spans 56–97, which holds none), which
  previously left the axis bare; the breaks now fall back to the whole-number
  multiples between powers (60, 70, 80, 90).
- Density and violin layers now return their rows ordered along the value
  axis. Grouped densities previously came back unordered, which renderers
  that draw in row order turned into zigzagging fills.
- A timestamp with a time zone is now written as a timestamp in UTC
  (`2024-01-02T03:04:05Z`) wherever ggsql shows a value as text, rather than
  as the name of its Arrow type (#595).
- `duckdb://` URIs now apply their `key=value` query parameters as DuckDB
  config options when opening the database, so
  `duckdb://file.duckdb?access_mode=read_only` opens the file read-only and
  can share it with other read-only processes. Previously the file always
  opened read-write, and in 0.5.2 the query string became part of the file
  path, creating an empty `file.duckdb?access_mode=read_only` database.
- A scale whose transform has a restricted domain (e.g. `log`, `sqrt`) now
  infers its data range from in-domain values only, so non-positive data on a
  log scale no longer drags the lower limit to the transform's minimum bound
  and produces an unreadable axis.
- `SCALE DISCRETE` now accepts integer columns, matching the documented ability
  to force numeric data into a discrete scale. Integer columns mapped to
  grouping aesthetics (e.g. `fill` in `DRAW bar`) can now be declared discrete
  instead of being rejected with a validation error (#239).
- Mapped columns dropped by a stat transform (e.g. a non-discrete `fill` on
  `DRAW bar`) now produce a validation error naming the mapping, explaining
  the drop, and suggesting `SCALE DISCRETE` — in both the Vega-Lite writer and
  the renderer-backed writers, which previously failed with a generic
  "column does not exist" message or an internal error (#239).

- Free facet dimensions now resolve their domain, breaks, labels, and minor
  breaks per panel in core (`Scale::panels`, indexed by the canonical panel
  order shared by both writers). The Vega-Lite writer no longer pins the
  globally resolved break set as `axis.values` on a free dimension — which had
  left most panels showing a single tick — and the hephaestus writer consumes
  the core-resolved per-panel scales instead of deriving panel extents itself
  (#516).
- Fixed a bug in the Vega-Lite writer that could rescale timestamps twice when
  the data carried microsecond timestamps (#569).
- Extent queries are now merged and ordered portably, fixing schema resolution
  on MySQL and ClickHouse (#569).
- Fixed a parser bug that interpreted comment characters inside string literals
  as initializing a comment (#555).
- Fixed a bug in stat_aggregate prevented transposed layers from properly
  aggregating in certain situations (#561)
- Fixed schema-less `validate()` rejecting spatial layers that omit an explicit
  `geometry` mapping, even though execution auto-detects the geometry column
  (#587)
- Log axes carry decade ticks again (#512). Position scales now expand their
  domain in transformed space (via zygos) rather than in data space, so the
  pad can no longer push a log or sqrt scale's lower bound below zero and
  get clipped to the smallest positive float — a 1–100 `log` axis now spans
  roughly 0.79–126 instead of 5e-308–105. As a consequence the `expand`
  setting is measured in transformed units on transformed scales: the
  multiplier is a share of the transformed span, and the additive part is in
  transformed units too (`add = 0.1` on a `log` scale is a tenth of a decade).
  A zero-width range pads as if it spanned one transformed unit (previously
  its own absolute value). Where a pad would land outside a transform's image
  (the lower end of a `sqrt`, `square` or `exp*` scale near zero), that end is
  left unpadded rather than folding back inside the data range. Identity
  scales are unaffected.

## 0.5.2 - 2026-09-11

### Changed

- Update GitHub Actions to deal with issues publishing Windows installers.

## 0.5.1 - 2026-09-11

### Changed

- Update GitHub Actions to deal with issues publishing Windows installers and
  cargo packages.

## 0.5.0 - 2026-09-10

### Added
- Seven new writers render a plot directly, through
  [hephaestus](https://github.com/posit-dev/hephaestus): `svg`, `pdf` and `hep`
  as default features, and `png`, `jpeg`, `tiff` and `webp` off by default and
  needing a GPU adapter at render time. Each takes the canvas settings `width`,
  `height`, `units` (`px`, `in`, `cm`, `mm`, `pt`), `dpi` and `background`,
  plus what its own format offers: `compression` for `png` and `tiff`,
  `quality` for `jpeg`, `text`, `embed-fonts` and `id-prefix` for `svg`,
  `compress` and `links` for `pdf`, `lossy` and `embed-fonts` for `hep`.
  `webp` has none — it is lossless with no rate control.
- `LABEL caption` is honored by the new writers. It has no Vega-Lite equivalent
  and is ignored there.
- New `ggsql view` subcommand shows a query's plot in a native window, blocking
  until it is closed. Resizing re-lays-out the plot rather than stretching it.
  `-D` (`--viewer-option`) takes `width`, `height`, `background` and `title`;
  `units` and `dpi` are refused, since a window is sized in logical pixels and
  its resolution belongs to the display. Behind a new off-by-default `window`
  feature, and needs a GPU adapter; the subcommand exists either way and says
  what would enable it.
- New `equal_earth` map projection (`+proj=eqearth`).
- New caching layer that wraps any `Reader` with an in-memory, writeable cache
  backend (currently duckdb or sqlite), making write-constrained databases
  usable and avoiding repeated remote reads during interactive iteration.
  Memoized reads are bounded by a TTL and an LRU byte budget, configurable per
  connection. Selected by the composite connection scheme
  `<cache>+<primary>://…` (e.g. `duckdb+odbc://…`) or, in the CLI, by
  `--cache <duckdb|sqlite>` on `exec`, `run` and `view`. The cache can be
  cleared mid-session with the `-- @uncache` meta-command.
- Writers can be configured from key–value options: `Writer::from_options` takes
  a `WriterOptions` set, and the CLI collects them from a repeatable
  `--writer-option key=value` flag on `exec` and `run` (short `-D`, also
  spellable `--writer-options`). Several settings can be collapsed into one flag
  separated by `;` — `-D 'width=1600;dpi=150'`, quoted because shells read `;`
  themselves — and the two forms mix. An unknown key or unusable value is an
  error naming the option, not a silently ignored setting.
- `--reader`, `--writer`, and `--output` gained the short forms `-r`, `-w`, and
  `-o` on `exec` and `run`; `validate --reader` also takes `-r`.
- `--output`'s extension picks the writer when `--writer` is omitted: `svg`,
  `pdf`, `hep`, `png`, `jpg`/`jpeg`, `tif`/`tiff`, `webp` and `json`/`vl.json`
  each name their own. An explicit `--writer` still wins, warning on stderr if
  it disagrees with the extension. An unrecognised extension falls back to
  Vega-Lite; an extension naming a writer the build lacks is an error.
- New `ggsql::fonts::{register_font, registered_font_families,
  set_generic_family}` let a host register font faces itself, for a platform
  with no font database to enumerate. A browser is the case that needs it: it
  enumerates nothing, so the wasm package ships four Roboto faces and registers
  them before drawing — without them a plot has no text at all, and, since text
  is what sets the layout, the wrong margins with it. A page wanting its own
  typography calls `registerFontFromUrl(url, { genericFor })` instead, which
  registers the face and points a generic at whatever family name the file
  turned out to carry — the one place that name exists.
- New off-by-default `webfonts` feature: `fonts::register_font` also accepts the
  WOFF and WOFF2 containers a font CDN serves a browser, unwrapping them to the
  sfnt inside. That is how a font arrives at a web page, so `ggsql-wasm` turns
  it on. Without the feature such a container is refused by name rather than
  reaching the shaper and registering nothing, which would draw a plot with no
  text and no indication why.
- Text is rendered as rich text (markdown) by the new writers. A text layer's
  `label` is parsed for `**bold**`, `*italic*`, `_underline_`, `~~strike~~`,
  `` `code` `` and marquee-style `{selector body}` spans that set a colour or
  size (`{.red hot}`, `{#0072B2 blue}`, `{.20 big}`), and so are the plot title,
  subtitle, caption, axis titles, legend titles and break labels. The new
  `parse` setting on the text layer turns it off for that layer
  (`SETTING parse => false`), drawing the label exactly as given; it defaults to
  `true`. Chrome text has no switch yet. The Vega-Lite writer has no rich-text
  equivalent and ignores `parse`, always drawing text literally.
- New `minor_breaks` setting on continuous scales, controlling the unlabelled
  subdivisions between breaks: a whole number of minor breaks *per interval between
  two breaks* (`0` removes them), an array of exact positions, or — for temporal
  scales — an interval such as `'week'`. Defaults to a value chosen by the
  transformation. This has no Vega-Lite equivalent and is ignored by that writer.

- The VS Code / Positron extension now ships the `ggsql-jupyter` kernel, so
  installing the extension is all that is needed to run queries. It is offered
  alongside every ggsql kernel found on the machine — a Jupyter kernelspec, a
  native install, one on `PATH`, or the path in `ggsql.kernelPath` — each named
  for the version it reports, so the New Console Session picker shows which is
  which. A kernel too old to report one is still offered, named without a
  version. The bundled kernel is the default.

- `ggsql-jupyter` accepts `--version`.

### Changed
- The wasm bundle draws plots with ggsql's own renderer instead of emitting
  Vega-Lite. A query is executed in the browser and drawn straight to SVG, so
  the playground and the live examples on the docs site look like every other
  ggsql output rather than like a second implementation, and `vega`,
  `vega-lite` and `vega-embed` are gone from the page — about 1.8 MB less
  JavaScript. A plot re-solves its layout when its box changes size, so a wider
  pane gets more tick labels rather than stretched ones. **Breaking:**
  `GgsqlContext.execute` returns a `GgsqlPlot` to draw rather than a Vega-Lite
  JSON string; the npm package is entered through a new TypeScript client that
  adds `PlotView` and `registerDefaultFonts` beside it. `init()` — and a new
  `initSync()` — wire the extension loader and the CSV/Parquet converters
  themselves, so `initExtensionLoader` is gone and entering through the package
  rather than the generated glue is now required.
- Plots in a Positron console now open a `positron.plot` comm, so the Plots pane
  renders them at its own size, re-renders sharp when resized, and its save,
  copy and zoom affordances work on them. A new `--max-plots` (default 32) caps
  the retained history, closing the oldest first. Once the pane has reported a
  size, a new plot arrives already rendered at it.
- Plots in notebooks and documents are now rendered by the kernel and no longer
  need network access. A `VISUALISE` query in JupyterLab, a Positron notebook or
  a Quarto render previously emitted HTML that fetched vega, vega-lite and
  vega-embed from a CDN on every render; it now emits a rendered image.
- Quarto's figure settings are honoured: `QUARTO_FIG_FORMAT` selects the writer
  (`png`, `jpeg`, `svg`, `pdf`) and `QUARTO_FIG_WIDTH`/`_HEIGHT` are read as
  inches at `QUARTO_FIG_DPI`, so `fig-width: 6` means six inches and a PDF
  document gets a vector figure.
- Kernel plots render as SVG wherever raster output is unavailable — no GPU
  adapter, or a build with the new `raster-plots` feature turned off — so a GPU
  is needed for raster output, not to see a plot.
- An unknown writer, a writer whose feature is off, and an unusable writer
  setting are now reported **before** the query runs rather than after.
  `--writer` and `-D` list every writer and its settings in their long help,
  marking the ones this build does not have and naming the feature that would
  add each.
- A `FROM` on the `VISUALISE` clause now takes exactly one bare source. It
  previously reused the SQL `FROM` grammar while only ever reading the first
  source, so `VISUALISE FROM a, b` silently plotted `a` alone and
  `VISUALISE FROM a JOIN b ON …` silently dropped the join. Both are now parse
  errors, as is an alias (`VISUALISE FROM tbl AS t`), which parsed before but
  had no effect. Join two tables in a `SELECT` and visualise its result.
- Dodging now only takes effect where groups actually meet on a position. A
  layer whose grouping gives every group a position of its own — `colour` mapped
  to the same column as the discrete axis, say — is drawn at its full width
  instead of being squeezed into `1/n` of the band and shifted off its own
  category, which made a coloured ridgeline plot (`DRAW violin SETTING side =>
  'top'`) land its violins between the axis ticks or outside the panel
  altogether. Groups in different facet panels don't meet either. Where any
  position does hold several groups the whole layer still dodges, so an element
  keeps the same slot in every position. Jitter, which dodges before jittering,
  follows the same rule.
- Categorical `y` axes now run bottom-up, so the first level sits at the bottom
  of the panel as it does in ggplot2. This affects every plot with a discrete or
  ordinal `y` — horizontal bars, boxplots and violins by category, points and
  2D jitter — and brings the Vega-Lite writer in line with the new writers,
  which already read this way.
- Banded marks now measure against the full step in the Vega-Lite writer. A band
  fraction (a bar's `width`, a dodge displacement, a jitter spread, a violin or
  boxplot half-width, a discrete tile's extent) is a fraction of the whole
  category step, so `width => 0.9` leaves a 10% gap — ggplot2's convention.
  Vega-Lite previously subtracted its own default band padding first, and a
  further 20% of every step for dodged, jittered and half-sided layers, so
  their marks were narrower, their displacements smaller and their category
  ticks pulled toward the middle of the panel.
- Position scales like `SCALE lon` and `SCALE lat` transfer their limits to
  map projections, and transfer their `breaks` setting to the graticule (#492).

### Fixed
- Positron no longer offers a ggsql runtime on a machine that has no kernel.
- A dodged violin or half-boxplot on a categorical `y` axis is no longer flipped
  in the Vega-Lite writer. Both took their band displacement from an encoding of
  their own that read a ggsql offset as pointing down the screen, so their groups
  came out in the opposite order to every other mark — a violin put the first
  group above the second where a boxplot of the same data put it below, and a
  half-boxplot's box parted company with its own whiskers once dodged. Violins
  are also clipped to the panel now, as every other mark is.
- An identity-scaled column is now read exactly like the equivalent literal.
  `SCALE IDENTITY <aes>` hands its values straight to the aesthetic, so they mean
  what the same value written with `SETTING` means, but several were passed to the
  renderer unconverted: a `size` column was read as a symbol area in pixels²
  rather than the radius in points `SETTING size => 3` gives (markers far too
  small), a `shape` column of names such as `'star'` made Vega-Lite fail to render
  at all, and a `linetype` column of names such as `'dashed'` drew a solid line in
  both writers. `size`, `linewidth`, `fontsize`, `shape` and `linetype` identity
  columns now convert per row, so an identity column and a setting produce the
  same drawing. A value the aesthetic already understands still passes through
  untouched.
- `DRAW bar MAPPING <category> AS y` produced a single bar against a synthetic
  axis instead of horizontal bars. A layer whose geom synthesises its primary
  position (bar, boxplot) now transposes when the user maps a *discrete* `y`, and
  stays put when they map a continuous one — that being the value axis, where a
  lone `DRAW boxplot MAPPING <value> AS y` already belongs.
- `RENAMING` was ignored on a discrete or ordinal scale over a non-string domain
  (`SCALE ORDINAL color RENAMING 6 => 'June'` on a numeric month), because the
  break label was formatted as `6.0` while the rename was keyed on `6`.
- A temporal axis given a calendar interval (`SETTING breaks => '2 months'`) no
  longer draws ticks outside its own domain. The generator steps a whole interval
  past each end, and the filter that trims them back compared only plain numbers,
  so a date break was never constrained at all.
- Minor breaks are no longer extrapolated beyond the outermost major break when
  the majors are unevenly spaced, as they are when set by hand
  (`SETTING breaks => (37, 42, 55)`). Their spacing was taken from the first
  interval alone, so they matched no part of the axis. Evenly spaced majors still
  extend to the edge of the range.
- `Scale::break_labels()` — what a writer reads to label an axis, colorbar or
  legend tick — labels a temporal break with its own date (`1973-04-23`) instead
  of the epoch number its position projects to (`1208`), and keys `RENAMING`
  overrides by that same string, so a rename on a temporal scale is found rather
  than missed. Numeric and categorical labels are unchanged.
- A scale with an explicit input range that no layer trains — `SCALE x FROM (0, 10)`
  alongside a diagonal `rule`, whose position is deliberately kept out of scale
  training — takes its type from that range (numeric or temporal → continuous,
  string or boolean → discrete) instead of staying untyped, so consumers get a
  fully resolved scale.
- The VS Code / Positron extension now offers its "Source Current File" button
  and code cells in plain `.sql` files, so existing SQL can be run against a
  ggsql kernel without renaming it. `.sql` files keep their usual SQL syntax
  highlighting; to get ggsql highlighting as well, map them to the `ggsql`
  language type with `files.associations`, which the extension points out the
  first time a `.sql` file is opened. The new `ggsql.enableSqlFiles` setting
  turns the whole behaviour off.
- The VS Code / Positron extension contributes a "ggsql File" entry to the
  New File dialog.
- The VS Code / Positron extension now ships a language icon that renders in the
  session picker, editor tabs and the Explorer. It previously pointed at a file
  that did not exist, which left the icon blank.
- In plain VS Code, the extension no longer offers run buttons, keybindings or
  Command Palette entries for commands that need the Positron runtime and so
  had no handler there.
- ggsql interpreter sessions in Positron now come back after an extension host
  restart as well as after a window reload. A session the user renamed also
  keeps its name across the restore, and ggsql runtimes are rediscovered on
  every window open rather than risking a stale cache hit.

## 0.4.1 - 2026-06-22

### Changed

- Pinned the Windows image for GitHub Actions runners to Windows Server 2022.

## 0.4.0 - 2026-06-22

### Added
- New `AdbcReader<D: Driver>` for connecting to data sources via
  [ADBC](https://arrow.apache.org/adbc/) (Arrow Database Connectivity), behind
  a new off-by-default `adbc` feature flag. Generic over any concrete
  `adbc_core::sync::Driver`, so concrete drivers (Flight SQL, Snowflake, etc.)
  compose at the call site. Tested against `adbc_datafusion` for in-process
  unit coverage.
- New `aggregate` SETTING on Identity-stat layers (point, line, area, bar, ribbon,
  range, segment, arrow, rule, text). By default it collapses each group to a
  single row by replacing every numeric mapping in place with its aggregated
  value. See the `DRAW` documentation for details (#384).
- Added panel decorations (grid lines, axes, background) for polar coordinates (#156).
- Added `radar` setting to polar coordinates for making radar plots (#418).
- New `side` SETTING on the `boxplot` layer and the `jitter` position, mirroring
  the existing `violin` setting (#439).
- New `hinge` SETTING on the `boxplot` layer, mirroring the existing `range`
  setting (#438)
- New `DRAW spatial` layer for rendering simple features (WKT/WKB) for drawing
  maps and choropleths (#370).
- New builtin dataset `ggsql:world` for showcasing spatial examples. Data is
  a subset of columns from the [Natural Earth](https://www.naturalearthdata.com/)
  country data at 1:110m resolution (#370).
- New `PROJECT TO <map>` family of spatial map projections. For general
  projections, one can use `PROJECT TO crs SETTING target => '+proj=...'`.
  Several named projections have explicit support using e.g.
  `PROJECT TO mollweide`. Works for a subset of layers, notably `spatial`,
  `point`, `text`, `path`, `polygon` and `tile`. Requires a spatial backend
  like PostGIS, SpatiaLite, or DuckDB spatial extension (#455).

### Fixed

- Quoted SQL identifiers (e.g. `"variable.dotted"`) in `VISUALISE` column
  references are now unquoted at parse time, so they correctly match the
  underlying Arrow schema during validation.
- Dodging of horizontal violin plots were broken due to a bad orientation
  assumption in the VegaLite writer. We now correctly use the orientation to
  dodge in the correct dimension (#439).
- Fixed misbehaviour of numeric scale's `RENAMING` clause due to pre-formatting
  issues (#461)

### Changed

- `boxplot`, `violin`, and `range` now support omitting the categorical
  aesthetic, matching `bar`. `point` now treats both position aesthetics as
  optional.
- Upgraded dependencies: duckdb-rs v1.10502, arrow v58 (#447).
- Renamed the `width` setting in the `range` layer to `hinge`. This prevents
  it from clashing with `width` needed by `position => 'dodge'` (#437).
- Pinned the minimum supported Rust version to 1.86 (the maximum Rust version
  CRAN ships) so the crate keeps building for the R bindings.

## 0.3.3 - 2026-05-27

### Fixed

- Add CASE expression support to tree-sitter grammar (#432)
- Fix Vega-Lite spec emitted for boxplot (#449)
- Support predicates in function arguments (#457)

## 0.3.2 - 2026-05-05

### Fixed

- Side effects like `CREATE TEMP TABLE` before the `VISUALISE` statement are now
  separated from directly feeding into the visualisation data (#415)
- Fixed bug where panel axes were unintentionally anchored to zero when using
  `FACET ... SETTING free => 'x'/'y'` (#410).
- Fixed bug where faceted data were matched to the incorrect panels (#409)

### Changed

- Restructured how ggsql integrates with ODBC drivers to use the system ODBC,
rather than bundling unixodbc as part of binary releases. This fixes several
issues on Linux and macOS caused by relative paths to dynamic libraries.

## 0.3.1 - 2026-04-30

### Fixed

- Fixed stacking in faceted plots (#403)

## 0.3.0 - 2026-04-29

### Added

- Add cell delimiters and code lens actions to the Positron extension (#366)
- ODBC is now turned on for the CLI as well (#344)
- `FROM` can now come before `VISUALIZE`, mirroring the DuckDB style. This means
that `FROM table VISUALIZE x, y` and `VISUALIZE x, y FROM table` are equivalent
queries (#369)
- CLI now has built-in documentation through the `docs` command as well as a
skill for llms through the `skill` command (#361)
- The ggsql wasm package is now published on GitHub Releases and NPM (#367)

### Fixed

- Rendering of inline plots in Positron had a bad interaction with how we
handled auto-resizing in the plot pane. We now have a per-output-location path
in the Jupyter kernel (#360)
- Passing the shape aesthetic via `SETTING` now correctly translates named
shapes (#368)
- Asterisk shape now has lines 60 degrees apart, giving an even shape
- `validate()` now reports an actionable error when a SQL expression (e.g.
`CAST(...)` or a function call) appears inside a `VISUALISE` mapping, instead
of silently treating the entire query as SQL (#389)
- Error messages no longer leak internal aesthetic names. Validation, scale,
and writer errors now report user-facing aesthetic names (`x`, `y`, `panel`,
`row`, …) instead of internal forms (`pos1`, `pos2`, `facet1`, …), translated
based on the active coordinate system and facet layout (#388).
- Fixed opacity calculation in point layers with Vega-Lite (#393)
- Fixed an issue with case-sensitive column references in mappings (#374)
- Fixed SQL function set quantifiers in the ggsql grammar (#395)
- Fixed loading of dynamic libraries in PyPI build of `ggsql-jupyter` (#355, #392)
- Fixed an issue with OOB null-filtering, leading to missing median lines in boxplots (#394)

### Changed

- Reverted an earlier decision to materialize CTEs and the global query in Rust
before registering them back to the backend. We now keep the data purely on the
backend until the layer query as was always intended (#363)
- Relieved some grammatical constraints on the SQL-portion before the VISUALISE
portion (#364).
- Simplified internal approach to DataFrame with DuckDB reader (#365)
- Moved the CLI to its own module rather than be part of the main crate (#379)
- Restructured CLAUDE.md to better deal with the rising complexity of the project (#382)
- Renamed the `errorbar` layer to `range`. The geom was never error-specific and is generally useful for displaying intervals (min/max ranges, candlestick wicks, percentile bands, etc.).
- The `segment` layer now requires both `xend` and `yend` (rather than auto-filling a missing endpoint from the start position). For axis-aligned 1D intervals — lollipops, candlestick wicks, etc. — use the `range` layer instead.

### Removed

- Removed polars from dependency list along with all its transient dependencies. Rewrote DataFrame struct on top of arrow (#350)
- Moved ggsql-python to its own repo (posit-dev/ggsql-python) and cleaned up any additional references to it
- Moved ggsql-r to its own repo (posit-dev/ggsql-r)

## [2.7.0] - 2026-04-20

- First alpha release. No changes tracked before this
