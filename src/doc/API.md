# ggsql API Reference

This document provides a comprehensive reference for the ggsql public API.

## Overview

- **Stage 1: `reader.execute()`** - Parse query, execute SQL, resolve mappings, create a ResolvedSpec (a resolved Plot or Table)
- **Stage 2: `writer.render()`** - Generate output (Vega-Lite JSON, SVG, PDF, PNG, …)

### API Functions

| Function           | Use Case                                             |
| ------------------ | ---------------------------------------------------- |
| `reader.execute()` | Main entry point - full visualization pipeline       |
| `writer.render()`  | Generate output from a ResolvedSpec (Plot or Table)  |
| `validate()`       | Validate syntax + semantics, inspect query structure |

---

## Core Functions

### `Reader::execute`

```rust
fn execute(&self, query: &str) -> Result<ResolvedSpec>
```

Execute a ggsql query for visualization or tabulation. This is the main entry point - a required method on the Reader trait. `ResolvedSpec` is `Plot(Box<ResolvedPlot>)` or `Table(Box<ResolvedTable>)`, depending on whether the query used `VISUALISE` or `TABULATE`; `.as_plot()` / `.as_table()` (or the consuming `.into_plot()` / `.into_table()`) narrow it.

**What happens during execution:**

1. Parses the query (SQL + VISUALISE portions)
2. Executes the main SQL query using the reader
3. Resolves wildcards (`VISUALISE *`) against actual columns
4. Merges global mappings into each layer
5. Executes layer-specific queries (filters, stats)
6. Injects constant values as synthetic columns
7. Computes aesthetic labels from column names

**Arguments:**

- `query` - The full ggsql query string

**Returns:**

- `Ok(ResolvedSpec)` - Ready for rendering
- `Err(GgsqlError)` - Parse, validation, or execution error

**Example:**

```rust
use ggsql::reader::{DuckDBReader, Reader};
use ggsql::writer::{VegaLiteWriter, Writer};

let reader = DuckDBReader::from_connection_string("duckdb://memory")?;
let spec = reader.execute(
    "SELECT x, y FROM data VISUALISE x, y DRAW point"
)?;

// Access metadata (Plot-specific)
if let Some(plot) = spec.as_plot() {
    println!("Rows: {}", plot.metadata().rows);
    println!("Columns: {:?}", plot.metadata().columns);
}

// Render to Vega-Lite — dispatches to write_plot/write_table based on
// which variant `spec` is
let writer = VegaLiteWriter::new();
let result = writer.render(&spec)?;
```

**Error Conditions:**

- Parse error in SQL or VISUALISE portion
- SQL execution failure
- Missing required aesthetics
- Invalid geom type
- Multiple VISUALISE statements (not yet supported)

---

### `validate`

```rust
pub fn validate(query: &str) -> ResolvedQuery
```

Validate query syntax and semantics without executing SQL. Infallible: parse and build failures are reported through the returned diagnostics, alongside the tree/specs that did get built.

**What is validated:**

- Syntax (parsing)
- Required aesthetics for each geom type
- Valid scale types (linear, log10, date, etc.)
- Valid project types and properties
- Valid geom types
- Valid aesthetic names
- Valid SETTING parameters

**Arguments:**

- `query` - The full ggsql query string (SQL + VISUALISE)

**Returns:**

- `ResolvedQuery` - the parse tree, built specs, and diagnostics

**Example:**

```rust
use ggsql::validate;

let resolved = validate("SELECT x, y FROM data VISUALISE x, y DRAW point");

// Check validity
if !resolved.valid() {
    for error in resolved.errors() {
        eprintln!("Error: {}", error.message);
    }
}

// Inspect query structure
if let Some(specs) = &resolved.specs {
    println!("Statements: {}", specs.len());
}
```

**Notes:**

- Does not execute SQL
- Does not resolve wildcards or global mappings
- Cannot validate column existence (requires data)
- Returns all errors, not just the first one

**Composable steps:** `validate()` is the composition of four public steps, for callers that need only part of the pipeline:

| Function | Signature | Role |
| -------- | --------- | ---- |
| `resolve_query` | `fn resolve_query(query: &str) -> (Option<SourceTree>, Diagnostics)` | Parse the query string (step 1) |
| `resolve_specs` | `fn resolve_specs(tree: &SourceTree) -> (Option<Vec<Spec>>, Diagnostics)` | Build the AST (step 2) |
| `validate_plot` | `fn validate_plot(tree: &SourceTree, plot: &Plot) -> Diagnostics` | Plot semantics (step 3) |
| `validate_table` | `fn validate_table(tree: &SourceTree, table: &Table) -> Diagnostics` | Table semantics (step 3) |

The semantic checks also exist as struct methods — `Plot::validate()`, `Layer::validate()`, `Facet::validate()`, `Table::validate()` — which return raw per-problem messages; the step functions add locations and aggregation.

---

### `resolve_plot_with_reader` / `resolve_table_with_reader`

```rust
pub fn resolve_plot_with_reader(reader: &dyn Reader, resolved: ResolvedQuery) -> Result<ResolvedPlot>
pub fn resolve_table_with_reader(resolved: ResolvedQuery, reader: &dyn Reader) -> Result<ResolvedTable>
```

Execute an already-`validate()`d query against a reader without re-parsing it. These are the halves of `Reader::execute()`, which is `validate()` plus a dispatch on the first spec's kind. `ResolvedPlot` and `ResolvedTable` are the same types `Reader::execute()` returns inside `ResolvedSpec`.

They live in their respective modules: `ggsql::reader::resolve_plot_with_reader` and `ggsql::execute::resolve_table_with_reader`.

**Example:**

```rust
use ggsql::{execute::resolve_table_with_reader, reader::resolve_plot_with_reader, Spec};

let resolved = ggsql::validate(query);
let spec = match resolved.specs.as_ref().and_then(|s| s.first()) {
    Some(Spec::Plot(_)) => resolve_plot_with_reader(&reader, resolved)?,
    Some(Spec::Table(_)) => resolve_table_with_reader(resolved, &reader)?,
    None => return Err(/* no VISUALISE or TABULATE */),
};
```

---

## Type Reference

### `ResolvedQuery`

Result of `validate()` — query inspection and validation without SQL execution.

```rust
pub struct ResolvedQuery {
    pub tree: Option<SourceTree>,      // None only when parsing failed entirely
    pub specs: Option<Vec<Spec>>,      // None when the AST could not be built
    pub diagnostics: Diagnostics,
}
```

**Methods:**

| Method     | Signature                                    | Description           |
| ---------- | -------------------------------------------- | --------------------- |
| `valid`    | `fn valid(&self) -> bool`                    | Whether query is valid (no errors) |
| `errors`   | `fn errors(&self) -> &[ValidationError]`     | Validation errors     |
| `warnings` | `fn warnings(&self) -> &[ValidationWarning]` | Validation warnings   |

**Example:**

```rust
let resolved = ggsql::validate("SELECT 1 as x VISUALISE DRAW point MAPPING x AS x, y AS y");

assert!(resolved.valid());
assert!(resolved.tree.is_some());
assert_eq!(resolved.specs.as_ref().map(Vec::len), Some(1));
```

---

### `Diagnostics`

Errors and warnings produced by a resolution or validation step.

```rust
pub struct Diagnostics {
    // All fields private
}
```

**Methods:**

| Method     | Signature                                    | Description           |
| ---------- | -------------------------------------------- | --------------------- |
| `new`      | `fn new() -> Self`                           | Empty diagnostics     |
| `valid`    | `fn valid(&self) -> bool`                    | Whether there are no errors |
| `errors`   | `fn errors(&self) -> &[ValidationError]`     | Validation errors     |
| `warnings` | `fn warnings(&self) -> &[ValidationWarning]` | Validation warnings   |
| `check`    | `fn check(&self) -> Result<(), GgsqlError>`  | `Err` with the joined messages when invalid |
| `extend`   | `fn extend(&mut self, other: Diagnostics)`   | Merge another step's diagnostics into this one |

---

### `ResolvedPlot`

Result of executing a `VISUALISE` query, ready for rendering. `reader.execute()`
returns this wrapped in `ResolvedSpec::Plot(Box<ResolvedPlot>)`; get here via
`spec.as_plot()` (or the consuming `spec.into_plot()`).

#### Rendering

Pass the `ResolvedSpec` itself to `writer.render()` — it dispatches to
`write_plot`/`write_table` depending on which variant it is.

**Example:**

```rust
let writer = VegaLiteWriter::new();
let json = writer.render(&spec)?;
println!("{}", json);
```

#### Plot Access Methods

| Method        | Signature                        | Description                     |
| ------------- | -------------------------------- | ------------------------------- |
| `plot`        | `fn plot(&self) -> &Plot`        | Get resolved plot specification |
| `layer_count` | `fn layer_count(&self) -> usize` | Number of layers                |

**Example:**

```rust
println!("Layers: {}", spec.layer_count());

let plot = spec.plot();
for (i, layer) in plot.layers.iter().enumerate() {
    println!("Layer {}: {:?}", i, layer.geom);
}
```

#### Metadata Methods

| Method     | Signature                         | Description                |
| ---------- | --------------------------------- | -------------------------- |
| `metadata` | `fn metadata(&self) -> &Metadata` | Get visualization metadata |

**Example:**

```rust
let meta = spec.metadata();
println!("Rows: {}", meta.rows);
println!("Columns: {:?}", meta.columns);
println!("Layer count: {}", meta.layer_count);
```

#### Data Access Methods

| Method       | Signature                                              | Description                     |
| ------------ | ------------------------------------------------------ | ------------------------------- |
| `layer_data` | `fn layer_data(&self, i: usize) -> Option<&DataFrame>` | Layer-specific data             |
| `stat_data`  | `fn stat_data(&self, i: usize) -> Option<&DataFrame>`  | Stat transform results          |
| `data`       | `fn data(&self) -> &HashMap<String, DataFrame>`        | Raw data map access             |

**Example:**

```rust
// Layer data (first layer)
if let Some(df) = spec.layer_data(0) {
    println!("Layer 0 data: {} rows", df.height());
}

// Layer-specific data (from FILTER or FROM clause)
if let Some(df) = spec.layer_data(0) {
    println!("Layer 0 has filtered data: {} rows", df.height());
}

// Stat data (histogram bins, density estimates, etc.)
if let Some(df) = spec.stat_data(1) {
    println!("Layer 1 stat data: {} rows", df.height());
}
```

#### Query Introspection Methods

| Method      | Signature                                       | Description                      |
| ----------- | ----------------------------------------------- | -------------------------------- |
| `sql`       | `fn sql(&self) -> &str`                         | Main SQL query that was executed |
| `visual`    | `fn visual(&self) -> &str`                      | Raw VISUALISE text               |

**Example:**

```rust
// Main query
println!("SQL: {}", spec.sql());
println!("Visual: {}", spec.visual());
```

#### Warnings Method

| Method     | Signature                                    | Description                        |
| ---------- | -------------------------------------------- | ---------------------------------- |
| `warnings` | `fn warnings(&self) -> &[ValidationWarning]` | Validation warnings from execution |

**Example:**

```rust
let spec = reader.execute(query)?;

// Check for warnings (Plot-specific)
if let Some(plot) = spec.as_plot() {
    for warning in plot.warnings() {
        eprintln!("Warning: {}", warning.message);
    }
}

// Continue with rendering
let writer = VegaLiteWriter::new();
let json = writer.render(&spec)?;
```

---

### `Metadata`

Information about the prepared visualization.

```rust
pub struct Metadata {
    pub rows: usize,           // Rows in primary data source
    pub columns: Vec<String>,  // Column names
    pub layer_count: usize,    // Number of layers in the plot
}
```

---

### `ValidationError`

A validation error (fatal issue).

```rust
pub struct ValidationError {
    pub message: String,
    pub location: Option<Location>,
}
```

---

### `ValidationWarning`

A validation warning (non-fatal issue).

```rust
pub struct ValidationWarning {
    pub message: String,
    pub location: Option<Location>,
}
```

---

### `Location`

Location within a query string.

```rust
pub struct Location {
    pub line: usize,    // 0-based line number
    pub column: usize,  // 0-based column number
}
```

---

## Reader Trait & Implementations

### `Reader` Trait

```rust
pub trait Reader {
    /// Execute a SQL query and return a DataFrame
    fn execute_sql(&self, sql: &str) -> Result<DataFrame>;

    /// Register a DataFrame as a queryable table
    fn register(&self, name: &str, df: DataFrame, replace: bool) -> Result<()>;

    /// Unregister a previously registered table
    fn unregister(&self, name: &str) -> Result<()>;
}
```

---

## Writer Trait & Implementations

### `Writer` Trait

```rust
pub trait Writer {
    /// What this writer produces — `String` for Vega-Lite JSON and SVG,
    /// `Vec<u8>` for the binary formats
    type Output;

    /// Build the writer from key–value options (see `WriterOptions`)
    fn from_options(options: &WriterOptions) -> Result<Self> where Self: Sized;

    /// Render a plot specification and its data to the output format
    fn write_plot(&self, spec: &Plot, data: &HashMap<String, DataFrame>) -> Result<Self::Output>;

    /// Check whether a plot can be rendered by this writer, without rendering it
    fn validate_plot(&self, spec: &Plot) -> Result<()>;

    /// Render a resolved table's layout — its cells bundled with their
    /// column and row metadata. Defaults to an "unsupported" error;
    /// only `HtmlWriter` overrides it as of this writing.
    fn write_table(&self, layout: &TableLayout) -> Result<Self::Output> { .. }

    /// Render a `ResolvedSpec` from `reader.execute()` — the usual entry point.
    /// Dispatches to `write_plot`/`write_table` depending on the variant.
    fn render(&self, spec: &ResolvedSpec) -> Result<Self::Output>;
}
```

---

### `WriterOptions`

Free-form key–value configuration for a writer, for callers that collect settings
from a user rather than in code (the CLI's repeatable `--writer-option
key=value`). Keys are normalised: trimmed, lowercased, `-` folded to `_`.

```rust
let options = WriterOptions::parse(["width=1600", "height=1200", "units=px"])?;
let svg = SvgWriter::from_options(&options)?.render(&spec)?;

// One string may carry several options, separated by `;`. Equivalent to the above:
let options = WriterOptions::parse(["width=1600;height=1200;units=px"])?;

// Or in code, without going through strings:
let options = WriterOptions::new().set("dpi", "150");
```

`;` is the only separator — `,` is not, since values contain commas
(`background=rgba(0,0,0,0)`).

| Method | Purpose |
| --- | --- |
| `parse(pairs)` | Build from `key=value` strings, `;`-separated within a string; errors on a missing `=` |
| `new()` / `set(key, value)` | Build programmatically |
| `get(key)` | Raw value, if supplied |
| `number(key)` | Value as a finite `f64`, erroring with the option's name |
| `boolean(key)` | Value as a `bool`, accepting `true`/`false`/`1`/`0`/`yes`/`no`/`on`/`off` |
| `one_of(key, allowed)` | Value checked against a closed set |
| `reject_unknown(known)` | Error naming keys the writer doesn't understand |
| `is_empty()` | Whether any option was supplied |

Which keys a writer accepts is the writer's own business:
`VegaLiteWriter` takes none, `PngWriter` takes `width`, `height`, `units`,
`dpi`, and `background`.

