/*!
# ggsql - SQL Visualization Grammar

A SQL extension for declarative data visualization based on the Grammar of Graphics.

ggsql allows you to write queries that combine SQL data retrieval with visualization
specifications in a single, composable syntax.

## Example

```sql
SELECT date, revenue, region
FROM sales
WHERE year = 2024
VISUALISE date AS x, revenue AS y, region AS color
DRAW line
TITLE main => 'Sales by Region'
```

## Architecture

ggsql splits queries at the `VISUALISE` boundary:
- **SQL portion** → passed to pluggable readers (DuckDB, PostgreSQL, CSV, etc.)
- **VISUALISE portion** → parsed and compiled into visualization specifications
- **Output** → rendered via pluggable writers (Vega-Lite JSON, SVG, PDF, PNG, etc.)

## Core Components

- [`parser`] - Query parsing and AST generation
- [`engine`] - Core execution engine
- [`readers`] - Data source abstraction layer
- [`writers`] - Output format abstraction layer
*/

// Allow complex types in test code (e.g., test case tuples with many elements)
#![cfg_attr(test, allow(clippy::type_complexity))]

pub mod array_util;
pub mod compute;
pub mod dataframe;
pub mod format;
pub mod naming;
pub mod params;
pub mod parser;
pub mod plot;
pub mod spec;
pub mod sql;
pub mod table;
pub mod titles;
pub mod util;

pub mod reader;

// Shaping a plot's text needs fonts, and a browser supplies none of its own.
// Gated with the composition layer, which is what does the shaping.
#[cfg(feature = "graphics")]
pub mod fonts;

// Ungated, because `Writer` and `WriterOptions` name nothing a writer feature
// brings in: a frontend can accept writer settings, or be generic over the
// trait, before it knows which writer it will get. Each writer inside is gated
// on its own format, and the renderer-backed ones share `graphics` — so an
// `svg`-only build reaches `SvgWriter` without dragging the Vega-Lite one in.
pub mod writer;

pub mod execute;

pub mod validate;

// Re-export key types for convenience
pub use plot::{
    AestheticValue, DataSource, Facet, FacetLayout, Geom, Layer, Mappings, Parameters, Plot, Scale,
    SqlExpression,
};

// Re-export the parse-time Plot/Table result and the Table stub
pub use spec::Spec;
pub use table::{ColumnSection, Format, SelectionItem, Spanner, Summary, Table};

// Re-export aesthetic classification utilities
pub use plot::aesthetic::{
    is_position_aesthetic, AestheticContext, MATERIAL_AESTHETICS, POSITION_SUFFIXES,
};

// Re-export string formatting utilities
pub use util::{and_list, and_list_quoted, or_list, or_list_quoted};

// Future modules - not yet implemented
// #[cfg(feature = "engine")]
// pub mod engine;

// DataFrame abstraction (wraps Arrow RecordBatch)
pub use dataframe::DataFrame;

// Re-export the resolved table layout Writer::write_table needs — the
// Table-side counterpart to DataFrame, not to the plot:: AST vocabulary
// above, since Table has no specification vocabulary of its own yet.
pub use table::{TableCell, TableCellKind, TableClass, TableColumn, TableLayout, TableRow};

/// Main library error type
#[derive(thiserror::Error, Debug)]
pub enum GgsqlError {
    #[error("Parse error: {0}")]
    ParseError(String),

    #[error("Validation error: {0}")]
    ValidationError(String),

    #[error("Data source error: {0}")]
    ReaderError(String),

    #[error("Output generation error: {0}")]
    WriterError(String),

    #[error("Internal error: {0}")]
    InternalError(String),
}

impl GgsqlError {
    /// The error message, without the variant's display prefix.
    pub fn message(&self) -> &str {
        match self {
            GgsqlError::ParseError(m)
            | GgsqlError::ValidationError(m)
            | GgsqlError::ReaderError(m)
            | GgsqlError::WriterError(m)
            | GgsqlError::InternalError(m) => m,
        }
    }
}

pub type Result<T> = std::result::Result<T, GgsqlError>;

/// Version information
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[cfg(all(feature = "duckdb", feature = "vegalite"))]
mod integration_tests {
    use super::*;
    use crate::plot::{AestheticValue, Geom, Layer};
    use crate::reader::{DuckDBReader, Reader};
    use crate::writer::{VegaLiteWriter, Writer};
    use std::collections::HashMap;

    /// Helper to wrap a DataFrame in a data map for testing (uses layer 0 key)
    fn wrap_data(df: DataFrame) -> HashMap<String, DataFrame> {
        let mut data_map = HashMap::new();
        data_map.insert(naming::layer_key(0), df);
        data_map
    }

    #[test]
    fn test_end_to_end_date_type_preservation() {
        // Test complete pipeline: DuckDB → DataFrame (Date type) → VegaLite (temporal)

        // Create in-memory DuckDB with date data
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // Execute SQL with DATE type
        let sql = r#"
            SELECT
                DATE '2024-01-01' + INTERVAL (n) DAY as date,
                n * 10 as revenue
            FROM generate_series(0, 4) as t(n)
        "#;

        let df = reader.execute_sql(sql).unwrap();

        // Verify DataFrame has temporal type (DuckDB returns Datetime for DATE + INTERVAL)
        assert_eq!(df.get_column_names(), vec!["date", "revenue"]);
        let date_col = df.column("date").unwrap();
        use arrow::array::Array;
        // DATE + INTERVAL returns Timestamp in DuckDB (arrow), which is still temporal
        assert!(matches!(
            date_col.data_type(),
            arrow::datatypes::DataType::Date32 | arrow::datatypes::DataType::Timestamp(_, _)
        ));

        // Create visualization spec
        let mut spec = Plot::new();
        let layer = Layer::new(Geom::line())
            .with_aesthetic(
                "x".to_string(),
                AestheticValue::standard_column("date".to_string()),
            )
            .with_aesthetic(
                "y".to_string(),
                AestheticValue::standard_column("revenue".to_string()),
            );
        spec.layers.push(layer);

        // Transform aesthetics from user-facing (x, y) to internal (pos1, pos2)
        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        // Generate Vega-Lite JSON
        let writer = VegaLiteWriter::new();
        let json_str = writer.write_plot(&spec, &wrap_data(df)).unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // CRITICAL ASSERTION: x-axis should be automatically inferred as "temporal"
        assert_eq!(vl_spec["layer"][0]["encoding"]["x"]["type"], "temporal");
        assert_eq!(vl_spec["layer"][0]["encoding"]["y"]["type"], "quantitative");

        // Data values should be ISO temporal strings
        // (DuckDB returns Datetime for DATE + INTERVAL, so we get ISO datetime format)
        let data_values = vl_spec["data"]["values"].as_array().unwrap();
        let date_str = data_values[0]["date"].as_str().unwrap();
        assert!(
            date_str.starts_with("2024-01-01"),
            "Expected date starting with 2024-01-01, got {}",
            date_str
        );
    }

    #[test]
    fn test_end_to_end_datetime_type_preservation() {
        // Test complete pipeline: DuckDB → DataFrame (Datetime type) → VegaLite (temporal)

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // Execute SQL with TIMESTAMP type
        let sql = r#"
            SELECT
                TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (n) HOUR as timestamp,
                n * 5 as value
            FROM generate_series(0, 3) as t(n)
        "#;

        let df = reader.execute_sql(sql).unwrap();

        // Verify DataFrame has Timestamp type
        let timestamp_col = df.column("timestamp").unwrap();
        assert!(matches!(
            timestamp_col.data_type(),
            arrow::datatypes::DataType::Timestamp(_, _)
        ));

        // Create visualization spec
        let mut spec = Plot::new();
        let layer = Layer::new(Geom::area())
            .with_aesthetic(
                "x".to_string(),
                AestheticValue::standard_column("timestamp".to_string()),
            )
            .with_aesthetic(
                "y".to_string(),
                AestheticValue::standard_column("value".to_string()),
            );
        spec.layers.push(layer);

        // Transform aesthetics from user-facing (x, y) to internal (pos1, pos2)
        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        // Generate Vega-Lite JSON
        let writer = VegaLiteWriter::new();
        let json_str = writer.write_plot(&spec, &wrap_data(df)).unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // x-axis should be automatically inferred as "temporal"
        assert_eq!(vl_spec["layer"][0]["encoding"]["x"]["type"], "temporal");

        // Data values should be ISO datetime strings
        let data_values = vl_spec["data"]["values"].as_array().unwrap();
        assert!(data_values[0]["timestamp"]
            .as_str()
            .unwrap()
            .starts_with("2024-01-01T"));
    }

    #[test]
    fn test_end_to_end_numeric_type_preservation() {
        // Test that numeric types are preserved (not converted to strings)

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // Real SQL that users would write
        let sql = "SELECT 1 as int_col, 2.5 as float_col, true as bool_col";
        let df = reader.execute_sql(sql).unwrap();

        // Verify types are preserved
        // DuckDB treats numeric literals as DECIMAL, which we convert to Float64
        assert!(matches!(
            df.column("int_col").unwrap().data_type(),
            arrow::datatypes::DataType::Int32
        ));
        assert!(matches!(
            df.column("float_col").unwrap().data_type(),
            arrow::datatypes::DataType::Float64
        ));
        assert!(matches!(
            df.column("bool_col").unwrap().data_type(),
            arrow::datatypes::DataType::Boolean
        ));

        // Create visualization spec
        let mut spec = Plot::new();
        let layer = Layer::new(Geom::point())
            .with_aesthetic(
                "x".to_string(),
                AestheticValue::standard_column("int_col".to_string()),
            )
            .with_aesthetic(
                "y".to_string(),
                AestheticValue::standard_column("float_col".to_string()),
            );
        spec.layers.push(layer);

        // Transform aesthetics from user-facing (x, y) to internal (pos1, pos2)
        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        // Generate Vega-Lite JSON
        let writer = VegaLiteWriter::new();
        let json_str = writer.write_plot(&spec, &wrap_data(df)).unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // Types should be inferred as quantitative
        assert_eq!(vl_spec["layer"][0]["encoding"]["x"]["type"], "quantitative");
        assert_eq!(vl_spec["layer"][0]["encoding"]["y"]["type"], "quantitative");

        // Data values should be numbers (not strings!)
        let data_values = vl_spec["data"]["values"].as_array().unwrap();
        assert_eq!(data_values[0]["int_col"], 1);
        assert_eq!(data_values[0]["float_col"], 2.5);
        assert_eq!(data_values[0]["bool_col"], true);
    }

    #[test]
    fn test_end_to_end_mixed_types_with_nulls() {
        // Test that NULLs are handled correctly across different types

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let sql = "SELECT * FROM (VALUES (1, 2.5, 'a'), (2, NULL, 'b'), (NULL, 3.5, NULL)) AS t(int_col, float_col, str_col)";
        let df = reader.execute_sql(sql).unwrap();

        // Verify types
        assert!(matches!(
            df.column("int_col").unwrap().data_type(),
            arrow::datatypes::DataType::Int32
        ));
        assert!(matches!(
            df.column("float_col").unwrap().data_type(),
            arrow::datatypes::DataType::Float64
        ));
        assert!(matches!(
            df.column("str_col").unwrap().data_type(),
            arrow::datatypes::DataType::Utf8
        ));

        // Create viz spec
        let mut spec = Plot::new();
        let layer = Layer::new(Geom::point())
            .with_aesthetic(
                "x".to_string(),
                AestheticValue::standard_column("int_col".to_string()),
            )
            .with_aesthetic(
                "y".to_string(),
                AestheticValue::standard_column("float_col".to_string()),
            );
        spec.layers.push(layer);

        // Transform aesthetics from user-facing (x, y) to internal (pos1, pos2)
        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        let writer = VegaLiteWriter::new();
        let json_str = writer.write_plot(&spec, &wrap_data(df)).unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // Check null handling in JSON
        let data_values = vl_spec["data"]["values"].as_array().unwrap();
        assert_eq!(data_values[0]["int_col"], 1);
        assert_eq!(data_values[0]["float_col"], 2.5);
        assert_eq!(data_values[1]["float_col"], serde_json::Value::Null);
        assert_eq!(data_values[2]["int_col"], serde_json::Value::Null);
    }

    #[test]
    fn test_end_to_end_string_vs_categorical() {
        // Test that string columns are inferred as nominal type

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let sql = "SELECT * FROM (VALUES ('A', 10), ('B', 20), ('A', 15), ('C', 30)) AS t(category, value)";
        let df = reader.execute_sql(sql).unwrap();

        let mut spec = Plot::new();
        let layer = Layer::new(Geom::bar())
            .with_aesthetic(
                "x".to_string(),
                AestheticValue::standard_column("category".to_string()),
            )
            .with_aesthetic(
                "y".to_string(),
                AestheticValue::standard_column("value".to_string()),
            );
        spec.layers.push(layer);

        // Transform aesthetics from user-facing (x, y) to internal (pos1, pos2)
        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        let writer = VegaLiteWriter::new();
        let json_str = writer.write_plot(&spec, &wrap_data(df)).unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // String columns should be inferred as nominal
        assert_eq!(vl_spec["layer"][0]["encoding"]["x"]["type"], "nominal");
        assert_eq!(vl_spec["layer"][0]["encoding"]["y"]["type"], "quantitative");
    }

    #[test]
    fn test_end_to_end_time_series_aggregation() {
        // Test realistic time series query with aggregation

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // Create sample sales data and aggregate by day
        let sql = r#"
            WITH sales AS (
                SELECT
                    TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (n) HOUR as sale_time,
                    (n % 3) as product_id,
                    10 + (n % 5) as amount
                FROM generate_series(0, 23) as t(n)
            )
            SELECT
                DATE_TRUNC('day', sale_time) as day,
                SUM(amount) as total_sales,
                COUNT(*) as num_sales
            FROM sales
            GROUP BY day
        "#;

        let df = reader.execute_sql(sql).unwrap();

        // Verify temporal type is preserved through aggregation
        // DATE_TRUNC returns Date type (not Datetime)
        let day_col = df.column("day").unwrap();
        assert!(matches!(
            day_col.data_type(),
            arrow::datatypes::DataType::Date32 | arrow::datatypes::DataType::Timestamp(_, _)
        ));

        let mut spec = Plot::new();
        let layer = Layer::new(Geom::line())
            .with_aesthetic(
                "x".to_string(),
                AestheticValue::standard_column("day".to_string()),
            )
            .with_aesthetic(
                "y".to_string(),
                AestheticValue::standard_column("total_sales".to_string()),
            );
        spec.layers.push(layer);

        // Transform aesthetics from user-facing (x, y) to internal (pos1, pos2)
        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        let writer = VegaLiteWriter::new();
        let json_str = writer.write_plot(&spec, &wrap_data(df)).unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // x-axis should be temporal
        assert_eq!(vl_spec["layer"][0]["encoding"]["x"]["type"], "temporal");
        assert_eq!(vl_spec["layer"][0]["encoding"]["y"]["type"], "quantitative");
    }

    #[test]
    fn test_end_to_end_decimal_precision() {
        // Test that DECIMAL values with various precisions are correctly converted

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let sql = "SELECT 0.1 as small, 123.456 as medium, 999999.999999 as large";
        let df = reader.execute_sql(sql).unwrap();

        // All should be Float64
        assert!(matches!(
            df.column("small").unwrap().data_type(),
            arrow::datatypes::DataType::Float64
        ));
        assert!(matches!(
            df.column("medium").unwrap().data_type(),
            arrow::datatypes::DataType::Float64
        ));
        assert!(matches!(
            df.column("large").unwrap().data_type(),
            arrow::datatypes::DataType::Float64
        ));

        let mut spec = Plot::new();
        let layer = Layer::new(Geom::point())
            .with_aesthetic(
                "x".to_string(),
                AestheticValue::standard_column("small".to_string()),
            )
            .with_aesthetic(
                "y".to_string(),
                AestheticValue::standard_column("medium".to_string()),
            );
        spec.layers.push(layer);

        // Transform aesthetics from user-facing (x, y) to internal (pos1, pos2)
        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        let writer = VegaLiteWriter::new();
        let json_str = writer.write_plot(&spec, &wrap_data(df)).unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // Check values are preserved
        let data_values = vl_spec["data"]["values"].as_array().unwrap();
        let small_val = data_values[0]["small"].as_f64().unwrap();
        let medium_val = data_values[0]["medium"].as_f64().unwrap();
        let large_val = data_values[0]["large"].as_f64().unwrap();

        assert!((small_val - 0.1).abs() < 0.001);
        assert!((medium_val - 123.456).abs() < 0.001);
        assert!((large_val - 999999.999999).abs() < 0.001);
    }

    #[test]
    fn test_end_to_end_integer_types() {
        // Test that different integer types are preserved

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let sql = "SELECT CAST(1 AS TINYINT) as tiny, CAST(1000 AS SMALLINT) as small, CAST(1000000 AS INTEGER) as int, CAST(1000000000000 AS BIGINT) as big";
        let df = reader.execute_sql(sql).unwrap();

        // Verify types
        assert!(matches!(
            df.column("tiny").unwrap().data_type(),
            arrow::datatypes::DataType::Int8
        ));
        assert!(matches!(
            df.column("small").unwrap().data_type(),
            arrow::datatypes::DataType::Int16
        ));
        assert!(matches!(
            df.column("int").unwrap().data_type(),
            arrow::datatypes::DataType::Int32
        ));
        assert!(matches!(
            df.column("big").unwrap().data_type(),
            arrow::datatypes::DataType::Int64
        ));

        let mut spec = Plot::new();
        let layer = Layer::new(Geom::bar())
            .with_aesthetic(
                "x".to_string(),
                AestheticValue::standard_column("int".to_string()),
            )
            .with_aesthetic(
                "y".to_string(),
                AestheticValue::standard_column("big".to_string()),
            );
        spec.layers.push(layer);

        // Transform aesthetics from user-facing (x, y) to internal (pos1, pos2)
        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        let writer = VegaLiteWriter::new();
        let json_str = writer.write_plot(&spec, &wrap_data(df)).unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // All integer types should be quantitative
        assert_eq!(vl_spec["layer"][0]["encoding"]["x"]["type"], "quantitative");
        assert_eq!(vl_spec["layer"][0]["encoding"]["y"]["type"], "quantitative");

        // Check values
        let data_values = vl_spec["data"]["values"].as_array().unwrap();
        assert_eq!(data_values[0]["tiny"], 1);
        assert_eq!(data_values[0]["small"], 1000);
        assert_eq!(data_values[0]["int"], 1000000);
        assert_eq!(data_values[0]["big"], 1000000000000i64);
    }

    #[test]
    fn test_end_to_end_constant_mappings() {
        // Test that constant values in MAPPING clauses work correctly
        // Constants are injected as aesthetic-named columns in each layer's data
        // With unified data approach, all layers are merged into one dataset with source filtering

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // Query with layer-level constants
        let query = r#"
            SELECT 1 as x, 10 as y
            VISUALISE x, y
            DRAW line MAPPING 'value' AS linetype
            DRAW point MAPPING 'value2' AS shape
        "#;

        // Prepare data - this parses and processes the query
        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();

        // Each layer has its own data (different constants = different queries)
        assert_eq!(prepared.specs.len(), 1);

        // Layer 0 should have linetype column
        let layer0_key = prepared.specs[0].layers[0]
            .data_key
            .as_ref()
            .expect("Layer 0 should have data_key");
        let layer0_df = prepared.data.get(layer0_key).unwrap();
        let linetype_col = naming::aesthetic_column("linetype");
        let layer0_cols = layer0_df.get_column_names();
        assert!(
            layer0_cols.iter().any(|c| c.as_str() == linetype_col),
            "Layer 0 should have linetype column '{}': {:?}",
            linetype_col,
            layer0_cols
        );

        // Layer 1 should have shape column
        let layer1_key = prepared.specs[0].layers[1]
            .data_key
            .as_ref()
            .expect("Layer 1 should have data_key");
        let layer1_df = prepared.data.get(layer1_key).unwrap();
        let shape_col = naming::aesthetic_column("shape");
        let layer1_cols = layer1_df.get_column_names();
        assert!(
            layer1_cols.iter().any(|c| c.as_str() == shape_col),
            "Layer 1 should have shape column '{}': {:?}",
            shape_col,
            layer1_cols
        );

        // Generate Vega-Lite
        let writer = VegaLiteWriter::new();
        let json_str = writer
            .write_plot(&prepared.specs[0], &prepared.data)
            .unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // Verify we have two layers
        assert_eq!(vl_spec["layer"].as_array().unwrap().len(), 2);

        // Verify the aesthetic is mapped to prefixed aesthetic-named columns
        // Note: linetype is mapped to Vega-Lite's strokeDash channel
        let layer0_linetype = &vl_spec["layer"][0]["encoding"]["strokeDash"];
        let layer1_shape = &vl_spec["layer"][1]["encoding"]["shape"];

        assert_eq!(
            layer0_linetype["field"].as_str().unwrap(),
            linetype_col,
            "Layer 0 linetype should map to prefixed aesthetic-named column"
        );
        assert_eq!(
            layer1_shape["field"].as_str().unwrap(),
            shape_col,
            "Layer 1 shape should map to prefixed aesthetic-named column"
        );

        // With unified data approach, all data is in a single dataset
        // Each row has __ggsql_source__ identifying which layer's data it belongs to
        let global_data = &vl_spec["data"]["values"];
        assert!(
            global_data.is_array(),
            "Should have unified global data array"
        );
        let global_rows = global_data.as_array().unwrap();

        // Find rows for each layer by their source field
        let layer0_rows: Vec<_> = global_rows
            .iter()
            .filter(|r| r[naming::SOURCE_COLUMN] == layer0_key.as_str())
            .collect();
        let layer1_rows: Vec<_> = global_rows
            .iter()
            .filter(|r| r[naming::SOURCE_COLUMN] == layer1_key.as_str())
            .collect();

        assert!(!layer0_rows.is_empty(), "Should have layer 0 rows");
        assert!(!layer1_rows.is_empty(), "Should have layer 1 rows");

        // Verify constant values
        assert_eq!(
            layer0_rows[0][&linetype_col], "value",
            "Layer 0 linetype constant should be 'value'"
        );
        assert_eq!(
            layer1_rows[0][&shape_col], "value2",
            "Layer 1 shape constant should be 'value2'"
        );
    }

    #[test]
    fn test_end_to_end_facet_with_constant_strokes() {
        // Test faceting with multiple layers that have constant stroke mappings
        // This verifies the fix for faceting compatibility with constants

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // Create test data with multiple groups for faceting
        reader
            .connection()
            .execute(
                "CREATE TABLE facet_test AS SELECT * FROM (VALUES
                    ('2023-01-01'::DATE, 100.0, 50, 'North', 'A'),
                    ('2023-02-01'::DATE, 120.0, 60, 'North', 'A'),
                    ('2023-01-01'::DATE, 80.0, 40, 'South', 'B'),
                    ('2023-02-01'::DATE, 90.0, 45, 'South', 'B')
                ) AS t(month, revenue, quantity, region, category)",
                duckdb::params![],
            )
            .unwrap();

        // Query with multiple constant-colored layers and faceting
        let query = r#"
            SELECT month, region, category, revenue, quantity * 10 as qty_scaled
            FROM facet_test
            VISUALISE month AS x
            DRAW line MAPPING revenue AS y, 'value' AS stroke
            DRAW point MAPPING revenue AS y, 'value2' AS stroke SETTING size => 30
            DRAW line MAPPING qty_scaled AS y, 'value3' AS stroke
            DRAW point MAPPING qty_scaled AS y, 'value4' AS stroke SETTING size => 30
            FACET region BY category
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();

        // With aesthetic-named columns, each layer gets its own data
        // Each layer should have its data with prefixed aesthetic-named columns
        // Note: x and y are transformed to internal names pos1 and pos2
        let x_col = naming::aesthetic_column("pos1");
        let y_col = naming::aesthetic_column("pos2");
        let stroke_col = naming::aesthetic_column("stroke");
        for layer_idx in 0..4 {
            let layer_key = naming::layer_key(layer_idx);
            assert!(
                prepared.data.contains_key(&layer_key),
                "Should have layer {} data",
                layer_idx
            );

            let layer_df = prepared.data.get(&layer_key).unwrap();
            let col_names = layer_df.get_column_names();

            // Each layer should have prefixed aesthetic-named columns
            assert!(
                col_names.iter().any(|c| c.as_str() == x_col),
                "Layer {} should have '{}' column: {:?}",
                layer_idx,
                x_col,
                col_names
            );
            assert!(
                col_names.iter().any(|c| c.as_str() == y_col),
                "Layer {} should have '{}' column: {:?}",
                layer_idx,
                y_col,
                col_names
            );
            // Stroke constant becomes a column named with prefixed aesthetic name
            assert!(
                col_names.iter().any(|c| c.as_str() == stroke_col),
                "Layer {} should have '{}' column: {:?}",
                layer_idx,
                stroke_col,
                col_names
            );
            // Facet aesthetic columns should be included (facet1 and facet2 for grid facet)
            // Note: row→facet1, column→facet2 after internal naming transformation
            let facet1_col = naming::aesthetic_column("facet1");
            let facet2_col = naming::aesthetic_column("facet2");
            assert!(
                col_names.iter().any(|c| c.as_str() == facet1_col),
                "Layer {} should have '{}' facet column: {:?}",
                layer_idx,
                facet1_col,
                col_names
            );
            assert!(
                col_names.iter().any(|c| c.as_str() == facet2_col),
                "Layer {} should have '{}' facet column: {:?}",
                layer_idx,
                facet2_col,
                col_names
            );
        }

        // Note: With the new aesthetic-named columns approach, each layer has its own data.
        // Faceting with multiple data sources requires query deduplication (Phase 7 of the plan).
        // For now, we verify that the data structure is correct.
        // Query deduplication will enable: identical layer queries → shared data → faceting works.

        // Verify the spec has the facet configuration
        assert!(
            prepared.specs[0].facet.is_some(),
            "ResolvedPlot should have facet configuration"
        );
    }

    #[test]
    fn test_end_to_end_place_field_vs_value_encoding() {
        // Test that PLACE annotation layers render correctly:
        // - Position aesthetics (x, y) as field encodings (reference columns)
        // - Material aesthetics (size, stroke) as value encodings (datum values)

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let query = r#"
            SELECT 1 AS x, 10 AS y UNION ALL SELECT 2 AS x, 20 AS y
            VISUALISE x, y
            DRAW line
            PLACE point SETTING x => 5, y => 30, size => 100, stroke => 'red'
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();

        // Render to Vega-Lite
        let writer = VegaLiteWriter::new();
        let json_str = writer
            .write_plot(&prepared.specs[0], &prepared.data)
            .unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // Find the point annotation layer (should be second layer)
        let point_layer = &vl_spec["layer"][1];

        // Mark can be either a string or an object with type
        let mark_type = if point_layer["mark"].is_string() {
            point_layer["mark"].as_str().unwrap()
        } else {
            point_layer["mark"]["type"].as_str().unwrap()
        };
        assert_eq!(
            mark_type, "point",
            "Second layer should be point annotation"
        );

        let encoding = &point_layer["encoding"];

        // Position aesthetics should be field encodings (have "field" key)
        assert!(
            encoding["x"]["field"].is_string(),
            "x should be a field encoding: {:?}",
            encoding["x"]
        );
        assert!(
            encoding["y"]["field"].is_string(),
            "y should be a field encoding: {:?}",
            encoding["y"]
        );

        // Material aesthetics should be value encodings (have "value" key)
        assert!(
            encoding["size"]["value"].is_number(),
            "size should be a value encoding with numeric value: {:?}",
            encoding["size"]
        );

        // Note: stroke color goes through resolve_aesthetics and may be in different location
        // Just verify it's present somewhere as a literal
        let has_stroke_value = encoding
            .get("stroke")
            .and_then(|s| s.get("value"))
            .is_some()
            || point_layer["mark"].get("stroke").is_some();
        assert!(has_stroke_value, "stroke should be present as a value");
    }

    #[test]
    fn test_end_to_end_global_constant_in_visualise() {
        // Test that global constants in VISUALISE clause work correctly
        // e.g., VISUALISE date AS x, value AS y, 'value' AS stroke

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // Create test data
        reader
            .connection()
            .execute(
                "CREATE TABLE timeseries AS SELECT * FROM (VALUES
                    ('2023-01-01'::DATE, 100.0),
                    ('2023-01-08'::DATE, 110.0),
                    ('2023-01-15'::DATE, 105.0)
                ) AS t(date, value)",
                duckdb::params![],
            )
            .unwrap();

        // Query with global constant stroke in VISUALISE clause
        let query = r#"
            SELECT date, value FROM timeseries
            VISUALISE date AS x, value AS y, 'value' AS stroke
            DRAW line
            DRAW point SETTING size => 50
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();

        // Each layer should have a data_key
        let layer0_key = prepared.specs[0].layers[0]
            .data_key
            .as_ref()
            .expect("Layer 0 should have data_key");
        let _layer1_key = prepared.specs[0].layers[1]
            .data_key
            .as_ref()
            .expect("Layer 1 should have data_key");

        // Both layers have data (may be shared or separate depending on query dedup)
        // Verify layer 0 has the expected columns
        // Note: x and y are transformed to internal names pos1 and pos2
        let x_col = naming::aesthetic_column("pos1");
        let y_col = naming::aesthetic_column("pos2");
        let stroke_col = naming::aesthetic_column("stroke");

        let layer_df = prepared.data.get(layer0_key).unwrap();
        let col_names = layer_df.get_column_names();

        assert!(
            col_names.iter().any(|c| c.as_str() == x_col),
            "Should have '{}' column: {:?}",
            x_col,
            col_names
        );
        assert!(
            col_names.iter().any(|c| c.as_str() == y_col),
            "Should have '{}' column: {:?}",
            y_col,
            col_names
        );
        assert!(
            col_names.iter().any(|c| c.as_str() == stroke_col),
            "Should have '{}' column: {:?}",
            stroke_col,
            col_names
        );

        // Generate Vega-Lite and verify it works
        let writer = VegaLiteWriter::new();
        let json_str = writer
            .write_plot(&prepared.specs[0], &prepared.data)
            .unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // Both layers should have stroke field-mapped to prefixed aesthetic-named column
        assert_eq!(vl_spec["layer"].as_array().unwrap().len(), 2);
        assert_eq!(
            vl_spec["layer"][0]["encoding"]["stroke"]["field"]
                .as_str()
                .unwrap(),
            stroke_col
        );
        assert_eq!(
            vl_spec["layer"][1]["encoding"]["stroke"]["field"]
                .as_str()
                .unwrap(),
            stroke_col
        );

        // With unified data approach, all data is in the data.values array
        // Verify the stroke value appears in the unified data
        let global_data = vl_spec["data"]["values"]
            .as_array()
            .expect("Should have unified global data");

        // Find rows belonging to layer 0 (filter by source)
        let layer0_rows: Vec<_> = global_data
            .iter()
            .filter(|r| r[naming::SOURCE_COLUMN] == layer0_key.as_str())
            .collect();
        assert!(!layer0_rows.is_empty(), "Should have layer data rows");
        assert_eq!(layer0_rows[0][&stroke_col], "value");
    }

    #[test]
    fn test_orientation_setting_rejected_with_helpful_error() {
        // Test orientation setting behavior for different geom types
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // 1. Bar geom (has implicit orientation) - should reject
        // Orientation is auto-detected based on mappings, not settable via SETTING
        let query = r#"
            SELECT 'A' as category, 10 as value
            VISUALISE
            DRAW bar MAPPING category AS x, value AS y SETTING orientation => 'horizontal'
        "#;

        let result = execute::prepare_data_with_reader(query, &reader);
        match result {
            Err(e) => {
                let err = e.to_string();
                assert!(
                    err.contains("not 'orientation'"),
                    "Error should mention invalid setting: {}",
                    err
                );
                assert!(
                    err.contains("bar"),
                    "Error should mention the layer type: {}",
                    err
                );
            }
            Ok(_) => panic!("Should reject orientation setting for bar layer"),
        }

        // 2. Point geom (symmetrical, no orientation concept) - should reject
        let query2 = r#"
            SELECT 1 as x, 2 as y
            VISUALISE
            DRAW point MAPPING x AS x, y AS y SETTING orientation => 'horizontal'
        "#;

        let result2 = execute::prepare_data_with_reader(query2, &reader);
        match result2 {
            Err(e) => {
                let err2 = e.to_string();
                assert!(
                    err2.contains("not 'orientation'"),
                    "Error should mention invalid setting: {}",
                    err2
                );
            }
            Ok(_) => panic!("Should reject orientation setting for point layer"),
        }

        // 3. Line geom (has orientation in default_params) - should accept
        let query3 = r#"
            SELECT 1 as x, 2 as y
            VISUALISE
            DRAW line MAPPING x AS x, y AS y SETTING orientation => 'aligned'
        "#;

        let result3 = execute::prepare_data_with_reader(query3, &reader);
        assert!(
            result3.is_ok(),
            "Line geom should accept orientation setting: {:?}",
            result3.err()
        );
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn test_end_to_end_spatial_native_geometry() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let query = r#"
            INSTALL spatial;
            LOAD spatial;
            SELECT
                ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS geom,
                'North' AS region,
                200 AS population
            UNION ALL
            SELECT
                ST_GeomFromText('POLYGON ((1 0, 2 0, 2 1, 1 1, 1 0))') AS geom,
                'South' AS region,
                150 AS population
            VISUALISE
            DRAW spatial MAPPING population AS fill
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();

        let writer = VegaLiteWriter::new();
        let json_str = writer
            .write_plot(&prepared.specs[0], &prepared.data)
            .unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        let layers = vl_spec["layer"].as_array().unwrap();
        let geoshape_layer = layers
            .iter()
            .find(|l| l["mark"]["type"] == "geoshape")
            .expect("should have a geoshape layer");
        assert_eq!(geoshape_layer["mark"]["type"], "geoshape");

        let data = vl_spec["data"]["values"].as_array().unwrap();
        let layer_key = prepared.specs[0].layers[0].data_key.as_ref().unwrap();
        let spatial_rows: Vec<_> = data
            .iter()
            .filter(|r| r[naming::SOURCE_COLUMN] == layer_key.as_str())
            .collect();
        assert_eq!(spatial_rows.len(), 2);

        let feature = &spatial_rows[0];
        assert_eq!(feature["type"], "Feature");
        assert_eq!(feature["geometry"]["type"], "Polygon");
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn test_end_to_end_spatial_world_orthographic() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let query = r#"
            VISUALISE FROM ggsql:world
            DRAW spatial PROJECT TO orthographic
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();

        let writer = VegaLiteWriter::new();
        let json_str = writer
            .write_plot(&prepared.specs[0], &prepared.data)
            .unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        assert_eq!(vl_spec["layer"][0]["mark"]["type"], "geoshape");

        let data = vl_spec["data"]["values"].as_array().unwrap();
        let layer_key = prepared.specs[0].layers[0].data_key.as_ref().unwrap();
        let spatial_rows: Vec<_> = data
            .iter()
            .filter(|r| r[naming::SOURCE_COLUMN] == layer_key.as_str())
            .collect();
        assert!(!spatial_rows.is_empty());
        // Horizon clipping filters out back-of-globe features; all remaining have geometry
        assert!(
            spatial_rows.iter().all(|r| !r["geometry"].is_null()),
            "all visible features should have valid geometry"
        );

        assert!(
            !vl_spec["projection"]["scale"].is_null(),
            "projection.scale should be present"
        );
        assert!(
            !vl_spec["projection"]["translate"].is_null(),
            "projection.translate should be present"
        );
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn test_end_to_end_spatial_world_robinson_graticule() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // The full-globe frame's corners inverse-project to non-finite values;
        // the graticule extent comes from the clip boundary instead.
        let query = r#"
            VISUALISE continent AS fill FROM ggsql:world
            DRAW spatial
            PROJECT TO robinson
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();
        let computed = &prepared.specs[0]
            .project
            .as_ref()
            .expect("map projection")
            .computed;
        assert!(
            matches!(
                computed.get("graticule_lon"),
                Some(crate::plot::ParameterValue::String(_))
            ),
            "graticule_lon should be populated"
        );
        assert!(
            matches!(
                computed.get("graticule_lat"),
                Some(crate::plot::ParameterValue::String(_))
            ),
            "graticule_lat should be populated"
        );
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn test_end_to_end_spatial_world_orthographic_antimeridian() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let queries = &[
            "+proj=ortho +lat_0=0 +lon_0=150",
            "+proj=ortho +lat_0=52.36 +lon_0=150.90",
        ];

        for crs in queries {
            let query = format!(
                "VISUALISE FROM ggsql:world \
                 DRAW spatial PROJECT TO crs SETTING target => '{crs}'"
            );

            let prepared = execute::prepare_data_with_reader(&query, &reader).unwrap();

            let writer = VegaLiteWriter::new();
            let json_str = writer
                .write_plot(&prepared.specs[0], &prepared.data)
                .unwrap();
            let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

            let data = vl_spec["data"]["values"].as_array().unwrap();
            let layer_key = prepared.specs[0].layers[0].data_key.as_ref().unwrap();
            let spatial_rows: Vec<_> = data
                .iter()
                .filter(|r| r[naming::SOURCE_COLUMN] == layer_key.as_str())
                .collect();
            assert!(!spatial_rows.is_empty(), "no rows for {crs}");
            assert!(
                spatial_rows.iter().all(|r| !r["geometry"].is_null()),
                "NULL geometry found for {crs}"
            );
        }
    }

    /// Belt-and-braces regression test: a representative basket of error-
    /// triggering queries must never produce a user-visible message that
    /// contains an internal aesthetic name (`__ggsql_aes_*`, `pos1`, `pos2`,
    /// `facet1`, ...).  If this test fails, a code path is interpolating an
    /// internal aesthetic name into an error string and needs to translate it
    /// via `AestheticContext::map_internal_to_user`.
    #[test]
    fn internal_aesthetic_names_do_not_leak_into_error_messages() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        let writer = VegaLiteWriter::new();

        // Each entry: (a short label, a query that should produce an error
        // somewhere along the pipeline). The label is only used for diagnostic
        // output; what we assert is that the resulting message contains no
        // internal aesthetic name.
        let cases: Vec<(&str, &str)> = vec![
            // Layer-mapping references a column missing from the layer's
            // schema (writer-side validation).
            (
                "missing column in layer mapping",
                r#"SELECT 1 AS x, 2 AS y VISUALISE x, y DRAW point PLACE text SETTING x => 5, label => 'p'"#,
            ),
            // Continuous scale on a facet variable (executor-side).
            (
                "continuous scale on facet",
                r#"SELECT 1 AS x, 2 AS y, 'a' AS region VISUALISE x, y DRAW point FACET region SCALE CONTINUOUS panel"#,
            ),
            // Continuous scale on a string column (executor-side dtype check).
            (
                "continuous scale on string",
                r#"SELECT 'a' AS x, 1 AS y VISUALISE x, y DRAW point SCALE CONTINUOUS x"#,
            ),
            // Polar variant of the same — exercises pos1 → angle translation.
            (
                "continuous scale on string under polar",
                r#"SELECT 'a' AS angle, 1 AS radius VISUALISE angle, radius DRAW point PROJECT TO polar SCALE CONTINUOUS angle"#,
            ),
            // Grid-faceted continuous scale — exercises facet1 → row translation.
            (
                "continuous scale on grid row",
                r#"SELECT 1 AS x, 2 AS y, 'a' AS region, 'b' AS category VISUALISE x, y DRAW point FACET region BY category SCALE CONTINUOUS row"#,
            ),
            // Unsupported aesthetic via REMAPPING — exercises pos1max → xmax.
            (
                "unsupported remapping target",
                r#"SELECT 1 AS x, 2 AS y, 3 AS c FROM (VALUES (1,2,3)) AS t(x,y,c)
                   VISUALISE
                   DRAW point MAPPING x AS x, y AS y, c AS xmin"#,
            ),
        ];

        // Pattern: any of the leaky markers we want to catch.
        // Whole-word `pos<digit>` and `facet<digit>` so we don't false-positive
        // on benign words containing those letters.
        let leaky = |s: &str| -> Option<String> {
            if s.contains("__ggsql_aes_") {
                return Some("__ggsql_aes_".to_string());
            }
            // Look for whole-word position/facet tokens like pos1, pos1min, facet1.
            for tok in s.split(|c: char| !c.is_ascii_alphanumeric()) {
                if (tok.starts_with("pos") || tok.starts_with("facet"))
                    && tok.len() > 3
                    && tok
                        .chars()
                        .nth(if tok.starts_with("pos") { 3 } else { 5 })
                        .is_some_and(|c| c.is_ascii_digit())
                {
                    return Some(tok.to_string());
                }
            }
            None
        };

        for (label, query) in &cases {
            // Run through the full pipeline (Reader::execute) which covers
            // both executor and writer error paths.
            let outcome = reader.execute(query);

            // Some queries above will succeed at execute() but fail at write();
            // run write() too to cover writer-side validation.
            let messages: Vec<String> = match outcome {
                Err(e) => vec![e.to_string()],
                Ok(spec) => match writer.render(&spec) {
                    Err(e) => vec![e.to_string()],
                    Ok(_) => vec![],
                },
            };

            for msg in messages {
                if let Some(token) = leaky(&msg) {
                    panic!(
                        "case {:?} produced an error message containing internal token {:?}:\n{}",
                        label, token, msg
                    );
                }
            }
        }
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn test_orthographic_amsterdam_center() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let query = r#"
            VISUALISE FROM ggsql:world
            DRAW spatial PROJECT TO crs SETTING target => '+proj=ortho +lon_0=4.90 +lat_0=52.36'
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();
        let writer = VegaLiteWriter::new();
        let json_str = writer
            .write_plot(&prepared.specs[0], &prepared.data)
            .unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        let data = vl_spec["data"]["values"].as_array().unwrap();
        let layer_key = prepared.specs[0].layers[0].data_key.as_ref().unwrap();
        let spatial_rows: Vec<_> = data
            .iter()
            .filter(|r| r[naming::SOURCE_COLUMN] == layer_key.as_str())
            .collect();
        assert!(!spatial_rows.is_empty());
        assert!(spatial_rows.iter().any(|r| !r["geometry"].is_null()));
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn test_non_4326_source_to_orthographic() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // Amsterdam in EPSG:3857: (545977.96, 6867712.83)
        // Project to orthographic centered on Amsterdam — the point should survive.
        let query = r#"
            LOAD spatial;
            SELECT ST_Point(545977.96, 6867712.83) AS geometry
            VISUALISE
            DRAW spatial
            PROJECT TO crs SETTING
                source => 'EPSG:3857',
                target => '+proj=ortho +lon_0=4.90 +lat_0=52.36'
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();
        let writer = VegaLiteWriter::new();
        let json_str = writer
            .write_plot(&prepared.specs[0], &prepared.data)
            .unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        let data = vl_spec["data"]["values"].as_array().unwrap();
        let layer_key = prepared.specs[0].layers[0].data_key.as_ref().unwrap();
        let spatial_rows: Vec<_> = data
            .iter()
            .filter(|r| r[naming::SOURCE_COLUMN] == layer_key.as_str())
            .collect();
        assert_eq!(spatial_rows.len(), 1);
        let geom = &spatial_rows[0]["geometry"];
        assert!(
            !geom.is_null(),
            "Point in source CRS should project successfully"
        );

        // The projected point should be near (0, 0) in orthographic coords
        // since the projection is centered on the same location.
        let coords = geom["coordinates"].as_array().unwrap();
        let x = coords[0].as_f64().unwrap();
        let y = coords[1].as_f64().unwrap();
        assert!(x.abs() < 2000.0, "Expected x near 0, got {x}");
        assert!(y.abs() < 2000.0, "Expected y near 0, got {y}");
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn test_scale_limits_override_map_bbox() {
        use crate::plot::types::ParameterValue;

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // Query with explicit lon/lat scale limits on a mercator map
        let query = r#"
            VISUALISE FROM ggsql:world
            DRAW spatial PROJECT TO mercator
            SCALE lon FROM [5, 15]
            SCALE lat FROM [45, 55]
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();

        let project = prepared.specs[0].project.as_ref().unwrap();
        let bbox_param = project
            .computed
            .get("bbox")
            .expect("bbox should be computed");

        // The bbox should reflect the projected [5,15] x [45,55] extent,
        // not the full world data extent.
        let ParameterValue::Array(bbox_arr) = bbox_param else {
            panic!("bbox should be an Array");
        };
        let xmin = bbox_arr[0].to_f64().unwrap();
        let ymin = bbox_arr[1].to_f64().unwrap();
        let xmax = bbox_arr[2].to_f64().unwrap();
        let ymax = bbox_arr[3].to_f64().unwrap();

        // In Web Mercator (EPSG:3857), lon 5° ≈ 556597, lon 15° ≈ 1669792
        // lat 45° ≈ 5621521, lat 55° ≈ 7361866
        // The bbox should be in that ballpark, not world-sized (~±20M).
        assert!(
            xmin > 400_000.0 && xmin < 700_000.0,
            "xmin out of range: {xmin}"
        );
        assert!(
            xmax > 1_500_000.0 && xmax < 1_800_000.0,
            "xmax out of range: {xmax}"
        );
        assert!(
            ymin > 5_000_000.0 && ymin < 6_000_000.0,
            "ymin out of range: {ymin}"
        );
        assert!(
            ymax > 7_000_000.0 && ymax < 7_500_000.0,
            "ymax out of range: {ymax}"
        );
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn test_scale_breaks_control_graticule() {
        use crate::plot::types::ParameterValue;

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let query = r#"
            VISUALISE FROM ggsql:world
            DRAW spatial PROJECT TO mercator
            SCALE lon SETTING breaks => [0, 30, 60, 90]
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();

        let project = prepared.specs[0].project.as_ref().unwrap();
        let grat_lon = project
            .computed
            .get("graticule_lon")
            .expect("graticule_lon should be set");

        let ParameterValue::String(wkt) = grat_lon else {
            panic!("graticule_lon should be a String (WKT)");
        };

        // Each meridian in the MULTILINESTRING is a (...) group.
        // Count by splitting on "), (" which separates individual lines.
        let line_count = wkt.split("), (").count();
        assert_eq!(
            line_count, 4,
            "Expected 4 graticule meridians for breaks [0, 30, 60, 90], got {line_count}\nWKT: {wkt:.200}"
        );
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn test_scale_break_count_controls_graticule() {
        use crate::plot::types::ParameterValue;

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let query = r#"
            VISUALISE FROM ggsql:world
            DRAW spatial PROJECT TO mercator
            SCALE lon SETTING breaks => 4
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();

        let project = prepared.specs[0].project.as_ref().unwrap();
        let grat_lon = project
            .computed
            .get("graticule_lon")
            .expect("graticule_lon should be set");

        let ParameterValue::String(wkt) = grat_lon else {
            panic!("graticule_lon should be a String (WKT)");
        };

        let line_count = wkt.split("), (").count();
        assert_eq!(
            line_count, 4,
            "Expected 4 graticule meridians for breaks => 4, got {line_count}\nWKT: {wkt:.200}"
        );
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn test_map_position_scales_resolved_after_projection() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        let query = r#"
            VISUALISE FROM ggsql:world
            DRAW spatial PROJECT TO mercator
        "#;

        let prepared = execute::prepare_data_with_reader(query, &reader).unwrap();

        let spec = &prepared.specs[0];
        let pos_scales: Vec<_> = spec
            .scales
            .iter()
            .filter(|s| s.aesthetic == "pos1" || s.aesthetic == "pos2")
            .collect();
        assert_eq!(
            pos_scales.len(),
            2,
            "Map projection should create pos1 and pos2 scales even without explicit SCALE clauses"
        );
        for scale in pos_scales {
            assert!(
                scale.resolved,
                "Map position scale '{}' should be marked resolved",
                scale.aesthetic
            );
            assert!(
                !scale.numeric_breaks().is_empty(),
                "Map position scale '{}' should have breaks",
                scale.aesthetic
            );
        }
    }
}
