//! A debug writer: dumps exactly what a writer receives, as JSON.
//!
//! Every other writer translates its input into an output format, which
//! makes the input itself — the resolved `Plot` AST and the per-layer
//! `DataFrame`s, stats and scales already applied — invisible when a plot
//! renders wrong. `DebugWriter` renders nothing; it serialises that input
//! verbatim, both for debugging the executor and for reusing the resolved
//! values elsewhere.
//!
//! The output document mirrors `Writer::write_plot`'s two arguments:
//!
//! ```json
//! {
//!   "plot": { "…": "the resolved Plot AST" },
//!   "data": {
//!     "__ggsql_layer_0__": {
//!       "schema": [{ "name": "x", "type": "Int64" }],
//!       "rows": [{ "x": 1 }]
//!     }
//!   }
//! }
//! ```
//!
//! A `TABULATE` query serialises its `TableLayout` the same way, under a
//! single `"table"` key.

use std::collections::HashMap;

use serde_json::{json, Map, Value};

use crate::writer::{Writer, WriterOptions};
use crate::{DataFrame, GgsqlError, Plot, Result, TableLayout};

/// Serialises a writer's input — resolved spec and data — as JSON. Renders
/// nothing; supports both plots and tables.
#[derive(Debug)]
pub struct DebugWriter {
    data: DataMode,
    max_rows: Option<usize>,
    pretty: bool,
}

impl Default for DebugWriter {
    fn default() -> Self {
        Self {
            data: DataMode::default(),
            max_rows: None,
            pretty: true,
        }
    }
}

/// How much of each `DataFrame` to include — the plot itself is always
/// dumped in full.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum DataMode {
    /// Schema and rows.
    #[default]
    Full,
    /// Column names and Arrow types only.
    Schema,
    /// Nothing — the `"data"` key is omitted.
    None,
}

impl DebugWriter {
    /// Create a new DebugWriter (full data, no row cap, pretty-printed).
    pub fn new() -> Self {
        Self::default()
    }
}

impl Writer for DebugWriter {
    type Output = String;

    /// Takes three options: `data` — `full` (default), `schema` (column
    /// names and types, no rows) or `none` (no `"data"` key at all);
    /// `max_rows` — cap the rows dumped per DataFrame; `pretty` —
    /// pretty-print the JSON (default true).
    fn from_options(options: &WriterOptions) -> Result<Self> {
        options.reject_unknown(&["data", "max_rows", "pretty"])?;
        let data = match options.one_of("data", &["full", "schema", "none"])? {
            Some("schema") => DataMode::Schema,
            Some("none") => DataMode::None,
            _ => DataMode::Full,
        };
        let max_rows = match options.number("max_rows")? {
            Some(n) if n >= 0.0 => Some(n as usize),
            Some(_) => {
                return Err(GgsqlError::WriterError(
                    "writer option 'max_rows' expects a non-negative number".to_string(),
                ));
            }
            None => None,
        };
        let pretty = options.boolean("pretty")?.unwrap_or(true);
        Ok(Self {
            data,
            max_rows,
            pretty,
        })
    }

    fn write_plot(&self, spec: &Plot, data: &HashMap<String, DataFrame>) -> Result<String> {
        let mut document = Map::new();
        document.insert("plot".to_string(), to_json_value(spec)?);
        if self.data != DataMode::None {
            // Sort the sources so the dump is stable across runs — the map
            // a writer receives has no order of its own.
            let mut sources: Vec<(&String, &DataFrame)> = data.iter().collect();
            sources.sort_by_key(|(name, _)| *name);
            let frames: Map<String, Value> = sources
                .into_iter()
                .map(|(name, df)| Ok((name.clone(), self.dataframe_json(df)?)))
                .collect::<Result<_>>()?;
            document.insert("data".to_string(), Value::Object(frames));
        }
        self.print(Value::Object(document))
    }

    fn validate_plot(&self, _spec: &Plot) -> Result<()> {
        Ok(())
    }

    fn write_table(&self, layout: &TableLayout) -> Result<String> {
        layout.validate()?;
        let mut document = Map::new();
        document.insert("table".to_string(), to_json_value(layout)?);
        self.print(Value::Object(document))
    }
}

impl DebugWriter {
    /// Serialise one DataFrame as `{"schema": [...], "rows": [...]}`,
    /// honouring the writer's data mode and row cap.
    fn dataframe_json(&self, df: &DataFrame) -> Result<Value> {
        let schema: Vec<Value> = df
            .schema()
            .fields()
            .iter()
            .map(|field| {
                json!({
                    "name": field.name(),
                    "type": field.data_type().to_string(),
                })
            })
            .collect();
        let mut out = Map::new();
        out.insert("schema".to_string(), Value::Array(schema));
        if self.data == DataMode::Full {
            out.insert("rows".to_string(), Value::Array(self.rows_json(df)?));
        }
        Ok(Value::Object(out))
    }

    /// The DataFrame's rows as JSON objects, via Arrow's line-delimited
    /// JSON writer — one object per line, capped at `max_rows`.
    fn rows_json(&self, df: &DataFrame) -> Result<Vec<Value>> {
        let batch = match self.max_rows {
            Some(cap) => df.inner().slice(0, cap.min(df.height())),
            None => df.inner().clone(),
        };
        let mut buffer = Vec::new();
        {
            let mut writer = arrow::json::writer::LineDelimitedWriter::new(&mut buffer);
            writer.write(&batch).map_err(|e| {
                GgsqlError::WriterError(format!("failed to serialise data as JSON: {e}"))
            })?;
            writer.finish().map_err(|e| {
                GgsqlError::WriterError(format!("failed to serialise data as JSON: {e}"))
            })?;
        }
        let text = String::from_utf8(buffer)
            .map_err(|e| GgsqlError::WriterError(format!("Arrow produced invalid UTF-8: {e}")))?;
        text.lines()
            .map(|line| {
                serde_json::from_str(line).map_err(|e| {
                    GgsqlError::WriterError(format!("Arrow produced invalid JSON: {e}"))
                })
            })
            .collect()
    }

    /// Render the finished document, pretty or compact.
    fn print(&self, document: Value) -> Result<String> {
        let printed = if self.pretty {
            serde_json::to_string_pretty(&document)
        } else {
            serde_json::to_string(&document)
        };
        printed.map_err(|e| GgsqlError::WriterError(format!("failed to serialise spec: {e}")))
    }
}

/// Serialise a spec part, translating serde's error into a writer error.
fn to_json_value<T: serde::Serialize>(value: &T) -> Result<Value> {
    serde_json::to_value(value)
        .map_err(|e| GgsqlError::WriterError(format!("failed to serialise spec: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_query;

    fn sample_frame() -> DataFrame {
        DataFrame::new(vec![
            ("x", crate::dataframe::into_array_ref(vec![1_i64, 2, 3])),
            (
                "label",
                crate::dataframe::into_array_ref(vec![
                    "a".to_string(),
                    "b".to_string(),
                    "c".to_string(),
                ]),
            ),
        ])
        .unwrap()
    }

    fn sample_plot() -> Plot {
        let specs = parse_query("SELECT * FROM t VISUALISE x AS x DRAW point").unwrap();
        match specs.into_iter().next().unwrap() {
            crate::Spec::Plot(plot) => *plot,
            _ => panic!("expected a plot"),
        }
    }

    #[test]
    fn rejects_unknown_options() {
        let options = WriterOptions::parse(["datum=full"]).unwrap();
        assert!(DebugWriter::from_options(&options).is_err());
    }

    #[test]
    fn rejects_negative_max_rows() {
        let options = WriterOptions::parse(["max_rows=-1"]).unwrap();
        assert!(DebugWriter::from_options(&options).is_err());
    }

    #[test]
    fn dumps_plot_and_data() {
        let writer = DebugWriter::new();
        let data = HashMap::from([("__ggsql_layer_0".to_string(), sample_frame())]);
        let out = writer.write_plot(&sample_plot(), &data).unwrap();
        let document: Value = serde_json::from_str(&out).unwrap();
        assert!(document["plot"].is_object());
        let frame = &document["data"]["__ggsql_layer_0"];
        assert_eq!(frame["schema"][0]["name"], "x");
        assert_eq!(frame["schema"][0]["type"], "Int64");
        assert_eq!(frame["rows"].as_array().unwrap().len(), 3);
        assert_eq!(frame["rows"][1]["label"], "b");
    }

    #[test]
    fn schema_mode_omits_rows() {
        let options = WriterOptions::parse(["data=schema"]).unwrap();
        let writer = DebugWriter::from_options(&options).unwrap();
        let data = HashMap::from([("__ggsql_layer_0".to_string(), sample_frame())]);
        let out = writer.write_plot(&sample_plot(), &data).unwrap();
        let document: Value = serde_json::from_str(&out).unwrap();
        let frame = &document["data"]["__ggsql_layer_0"];
        assert!(frame["schema"].is_array());
        assert!(frame.get("rows").is_none());
    }

    #[test]
    fn none_mode_omits_data() {
        let options = WriterOptions::parse(["data=none"]).unwrap();
        let writer = DebugWriter::from_options(&options).unwrap();
        let out = writer.write_plot(&sample_plot(), &HashMap::new()).unwrap();
        let document: Value = serde_json::from_str(&out).unwrap();
        assert!(document.get("data").is_none());
    }

    #[test]
    fn max_rows_caps_the_dump() {
        let options = WriterOptions::parse(["max_rows=2"]).unwrap();
        let writer = DebugWriter::from_options(&options).unwrap();
        let rows = writer.rows_json(&sample_frame()).unwrap();
        assert_eq!(rows.len(), 2);
    }

    #[test]
    fn dumps_table_layout() {
        use crate::reader::{DuckDBReader, Reader};
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE sales AS SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS t(id, name)",
            )
            .unwrap();
        let spec = reader.execute("TABULATE * FROM sales").unwrap();
        let out = DebugWriter::new().render(&spec).unwrap();
        let document: Value = serde_json::from_str(&out).unwrap();
        let table = &document["table"];
        assert!(table["columns"].is_array());
        assert!(table["rows"].is_array());
        let cells = table["cells"].as_array().unwrap();
        assert!(cells
            .iter()
            .any(|cell| cell["kind"] == "ColumnLabel" && cell["content"] == "id"));
        assert!(cells
            .iter()
            .any(|cell| cell["kind"] == "Body" && cell["content"] == "a"));
    }

    #[test]
    fn compact_output_has_no_newlines() {
        let options = WriterOptions::parse(["pretty=false"]).unwrap();
        let writer = DebugWriter::from_options(&options).unwrap();
        let out = writer.write_plot(&sample_plot(), &HashMap::new()).unwrap();
        assert!(!out.contains('\n'));
    }
}
