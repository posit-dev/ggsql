/*!
ggsql Parser Module

Handles splitting ggsql queries into SQL and visualization portions, then parsing
the visualization specification into a typed AST.

## Architecture

1. **Query Splitting**: Use tree-sitter with external scanner to reliably split
   SQL from VISUALISE portions, handling edge cases like strings and comments.

2. **AST Building**: Convert tree-sitter concrete syntax tree (CST) into a
   typed abstract syntax tree (AST) representing the visualization specification.

3. **Validation**: Perform syntactic validation during parsing, with semantic
   validation deferred to execution time when data is available.

## Example Usage

```rust
# use ggsql::parser::parse_query;
# use ggsql::{Geom, Spec};
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let query = r#"
    SELECT date, revenue, region FROM sales WHERE year = 2024
    VISUALISE date AS x, revenue AS y, region AS color
    DRAW line
    TITLE
        main => 'Sales by Region'
"#;

let specs = parse_query(query)?;
assert_eq!(specs.len(), 1);
let Spec::Plot(plot) = &specs[0] else {
    panic!("expected a Plot");
};
assert_eq!(plot.layers.len(), 1);
assert_eq!(plot.layers[0].geom, Geom::line());
# Ok(())
# }
```
*/

use crate::{Result, Spec};

pub mod builder;
pub mod diagnostics;
pub mod source_tree;
pub mod sql;

pub use builder::build_ast;
pub use source_tree::SourceTree;
pub use sql::{
    extract_builtin_dataset_names, extract_table_ref_sites, extract_table_refs,
    rewrite_namespaced_sql, string_literal_ranges, TableRefSite,
};

/// Main entry point for parsing ggsql queries
///
/// Takes a complete ggsql query (SQL + VISUALISE) and returns a vector of
/// parsed specifications (one per VISUALISE statement).
pub fn parse_query(query: &str) -> Result<Vec<Spec>> {
    // Parse the full query and create SourceTree
    let source_tree = SourceTree::new(query)?;

    // Validate the parse tree has no errors; report the first.
    if let Some(e) = source_tree.validate().into_iter().next() {
        return Err(e);
    }

    // Build AST from the parse tree
    let specs = builder::build_ast(&source_tree)?;

    Ok(specs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plot::ParameterValue;
    use crate::{AestheticValue, DataSource, Geom, Plot};

    /// Test helper: `parse_query`, then unwrap every result down to its `Plot`.
    /// These tests predate the `Table` variant and only ever exercise VISUALISE
    /// queries, so every `Spec` here is a `Spec::Plot`.
    fn parse_query_plots(query: &str) -> Result<Vec<Plot>> {
        Ok(parse_query(query)?
            .into_iter()
            .filter_map(Spec::into_plot)
            .collect())
    }

    #[test]
    fn test_simple_query_parsing() {
        let query = r#"
            SELECT x, y FROM data
            VISUALISE x, y
            DRAW point
        "#;

        let result = parse_query_plots(query);
        assert!(result.is_ok(), "Failed to parse simple query: {:?}", result);

        let specs = result.unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers.len(), 1);
        assert_eq!(specs[0].layers[0].geom, Geom::point());
    }

    #[test]
    fn test_sql_extraction() {
        let query = r#"
            SELECT date, revenue FROM sales WHERE year = 2024
            VISUALISE date AS x, revenue AS y
            DRAW line
        "#;

        let source_tree = SourceTree::new(query).unwrap();
        let sql = source_tree.extract_sql().unwrap();
        assert!(sql.contains("SELECT date, revenue FROM sales"));
        assert!(sql.contains("WHERE year = 2024"));
        assert!(!sql.contains("VISUALISE"));
    }

    #[test]
    fn test_multi_layer_query() {
        let query = r#"
            SELECT x, y, z FROM data
            VISUALISE x, y
            DRAW line
            DRAW point MAPPING z AS y, 'value' AS color
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers.len(), 2);
        // First layer is line, second layer is point
        assert_eq!(specs[0].layers[0].geom, Geom::line());
        assert_eq!(specs[0].layers[1].geom, Geom::point());

        // Second layer should have y and color
        assert_eq!(specs[0].layers[1].mappings.len(), 2);
        assert!(matches!(
            specs[0].layers[1].mappings.get("color"),
            Some(AestheticValue::Literal(ParameterValue::String(s))) if s == "value"
        ));
    }

    #[test]
    fn test_multiple_visualizations() {
        let query = r#"
            SELECT x, y FROM data
            VISUALISE x, y
            DRAW point
            VISUALIZE
            DRAW bar MAPPING x AS x, y AS y
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].layers.len(), 1);
        assert_eq!(specs[1].layers.len(), 1);
    }

    #[test]
    fn test_american_spelling() {
        let query = r#"
            SELECT x, y FROM data
            VISUALIZE x, y
            DRAW point
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers[0].geom, Geom::point());
    }

    #[test]
    fn test_three_visualizations() {
        let query = r#"
            SELECT x, y, z FROM data
            VISUALISE x, y
            DRAW point
            VISUALIZE
            DRAW bar MAPPING x AS x, y AS y
            VISUALISE z AS x, y AS y
            DRAW point
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 3);
        assert_eq!(specs[0].layers.len(), 1);
        assert_eq!(specs[1].layers.len(), 1);
        assert_eq!(specs[2].layers.len(), 1);
    }

    #[test]
    fn test_empty_visualise() {
        let query = r#"
            SELECT x, y FROM data
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert!(specs[0].global_mappings.is_empty());
    }

    #[test]
    fn test_multiple_viz_with_different_clauses() {
        let query = r#"
            SELECT x, y FROM data
            VISUALISE x, y
            DRAW point
            TITLE main => 'Scatter Plot'
            VISUALIZE
            DRAW bar MAPPING x AS x, y AS y
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 2);

        // First viz should have layers and titles
        assert_eq!(specs[0].layers.len(), 1);
        assert!(!specs[0].titles.titles.is_empty());

        // Second viz should have layer but no titles
        assert_eq!(specs[1].layers.len(), 1);
        assert!(specs[1].titles.titles.is_empty());
    }

    #[test]
    fn test_mixed_spelling_multiple_viz() {
        let query = r#"
            SELECT x, y FROM data
            VISUALISE x, y
            DRAW line
            VISUALIZE
            DRAW point MAPPING x AS x, y AS y
            VISUALISE
            DRAW bar MAPPING x AS x, y AS y
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 3);
        assert_eq!(specs[0].layers[0].geom, Geom::line());
        assert_eq!(specs[1].layers[0].geom, Geom::point());
        assert_eq!(specs[2].layers[0].geom, Geom::bar());
    }

    #[test]
    fn test_complex_multi_viz_query() {
        let query = r#"
            SELECT date, revenue, cost FROM sales
            WHERE year >= 2023
            VISUALISE date AS x, revenue AS y
            DRAW line
            DRAW line MAPPING cost AS y
            SCALE x VIA date
            TITLE main => 'Revenue and Cost Trends'
            VISUALIZE
            DRAW bar MAPPING date AS x, revenue AS y
            VISUALISE
            DRAW point MAPPING date AS x, revenue AS y
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 3);

        // Plot with 2 layers, scale, titles
        assert_eq!(specs[0].layers.len(), 2);
        assert_eq!(specs[0].scales.len(), 1);
        assert!(!specs[0].titles.titles.is_empty());

        // Second viz with 1 layer
        assert_eq!(specs[1].layers.len(), 1);

        // Third viz with 1 layer
        assert_eq!(specs[2].layers.len(), 1);
    }

    #[test]
    fn test_values_subquery() {
        let query = "SELECT * FROM (VALUES (1, 2)) AS t(x, y) VISUALISE x, y DRAW point";

        // First check if tree-sitter can parse it
        let source_tree = SourceTree::new(query);
        if let Err(ref e) = source_tree {
            eprintln!("Parse error: {}", e);
        }

        // Print the tree
        if let Ok(ref st) = source_tree {
            let root = st.root();
            eprintln!("Root kind: {}", root.kind());
            eprintln!("Has error: {}", root.has_error());
            eprintln!("Tree: {}", root.to_sexp());
        }

        assert!(
            source_tree.is_ok(),
            "Failed to parse VALUES subquery: {:?}",
            source_tree
        );

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 1);
    }

    #[test]
    fn test_wildcard_global_mapping() {
        let query = r#"
            SELECT x, y FROM data
            VISUALISE *
            DRAW point
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert!(specs[0].global_mappings.wildcard);
        assert!(specs[0].global_mappings.aesthetics.is_empty());
    }

    #[test]
    fn test_explicit_global_mapping() {
        let query = r#"
            VISUALISE date AS x, revenue AS y
            DRAW line
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 1);
        let mapping = &specs[0].global_mappings;
        assert!(!mapping.wildcard);
        assert_eq!(mapping.aesthetics.len(), 2);
        // After parsing, aesthetics are transformed to internal names
        assert!(mapping.aesthetics.contains_key("pos1")); // x -> pos1
        assert!(mapping.aesthetics.contains_key("pos2")); // y -> pos2
                                                          // Column names remain unchanged
        assert_eq!(
            mapping.aesthetics.get("pos1").unwrap().column_name(),
            Some("date")
        );
        assert_eq!(
            mapping.aesthetics.get("pos2").unwrap().column_name(),
            Some("revenue")
        );
    }

    #[test]
    fn test_implicit_global_mapping() {
        let query = r#"
            VISUALISE x, y
            DRAW point
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 1);
        let mapping = &specs[0].global_mappings;
        assert!(!mapping.wildcard);
        assert_eq!(mapping.aesthetics.len(), 2);
        // Implicit mappings: x maps to column x, y maps to column y
        // Aesthetic keys are transformed to internal names: x -> pos1, y -> pos2
        assert_eq!(
            mapping.aesthetics.get("pos1").unwrap().column_name(),
            Some("x")
        );
        assert_eq!(
            mapping.aesthetics.get("pos2").unwrap().column_name(),
            Some("y")
        );
    }

    #[test]
    fn test_mixed_global_mapping() {
        let query = r#"
            VISUALISE x, y, region AS color
            DRAW point
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 1);
        let mapping = &specs[0].global_mappings;
        assert!(!mapping.wildcard);
        assert_eq!(mapping.aesthetics.len(), 3);
        // Implicit x and y (transformed to pos1, pos2), explicit color
        assert_eq!(
            mapping.aesthetics.get("pos1").unwrap().column_name(),
            Some("x")
        );
        assert_eq!(
            mapping.aesthetics.get("pos2").unwrap().column_name(),
            Some("y")
        );
        assert_eq!(
            mapping.aesthetics.get("color").unwrap().column_name(),
            Some("region")
        );
    }

    #[test]
    fn test_visualise_from_table() {
        let query = r#"
            VISUALISE x, y FROM sales
            DRAW bar
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(
            specs[0].source,
            Some(DataSource::Identifier("sales".to_string()))
        );
    }

    #[test]
    fn test_visualise_from_cte() {
        let query = r#"
            WITH cte AS (SELECT * FROM data)
            VISUALISE x, y FROM cte
            DRAW point
        "#;

        let specs = parse_query_plots(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(
            specs[0].source,
            Some(DataSource::Identifier("cte".to_string()))
        );
    }

    #[test]
    fn test_place_clause() {
        let query = r#"
            SELECT x, y FROM data
            VISUALISE x, y
            DRAW point
            PLACE text SETTING x => 5, y => 10, label => 'Hello'
        "#;

        let result = parse_query_plots(query);
        assert!(result.is_ok(), "Failed to parse PLACE clause: {:?}", result);

        let specs = result.unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers.len(), 2, "Expected 2 layers (DRAW + PLACE)");

        // First layer: regular DRAW point
        assert_eq!(specs[0].layers[0].geom, Geom::point());
        assert!(
            specs[0].layers[0].source.is_none(),
            "DRAW layer should have no explicit source"
        );

        // Second layer: PLACE text with annotation source
        assert_eq!(specs[0].layers[1].geom, Geom::text());
        assert!(
            matches!(specs[0].layers[1].source, Some(DataSource::Annotation)),
            "PLACE layer should have Annotation source"
        );

        // After parsing, annotation layer parameters stay in parameters
        // They are only moved to mappings during execution (in process_annotation_layer)
        // (transform_aesthetics_to_internal runs and transforms x→pos1, y→pos2)
        assert_eq!(
            specs[0].layers[1].parameters.get("pos1"),
            Some(&5.0.into()),
            "x should be transformed to pos1 but remain in parameters at parse time"
        );
        assert_eq!(
            specs[0].layers[1].parameters.get("pos2"),
            Some(&10.0.into()),
            "y should be transformed to pos2 but remain in parameters at parse time"
        );
        assert_eq!(
            specs[0].layers[1].parameters.get("label"),
            Some(&"Hello".into()),
            "label (required) also remains in parameters at parse time"
        );

        // Mappings should be empty at parse time for annotation layers
        assert!(
            specs[0].layers[1].mappings.is_empty(),
            "Annotation layer mappings should be empty at parse time (populated during execution)"
        );
    }
}
