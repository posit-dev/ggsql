//! Query validation without SQL execution.
//!
//! This module provides query syntax and semantic validation without executing
//! any SQL. Use this for IDE integration, syntax checking, and query inspection.

use crate::parser;
use crate::{GgsqlError, Result, Spec};

// ============================================================================
// Core Types
// ============================================================================

/// Result of `validate()` - query inspection and validation without SQL execution.
pub struct Validated {
    sql: String,
    visual: String,
    has_spec: bool,
    tree: Option<tree_sitter::Tree>,
    valid: bool,
    errors: Vec<ValidationError>,
    warnings: Vec<ValidationWarning>,
}

impl Validated {
    /// Whether the query contains a Spec (a VISUALISE or TABULATE clause).
    pub fn has_spec(&self) -> bool {
        self.has_spec
    }

    /// The SQL portion (before VISUALISE).
    pub fn sql(&self) -> &str {
        &self.sql
    }

    /// The VISUALISE portion (raw text).
    pub fn visual(&self) -> &str {
        &self.visual
    }

    /// CST for advanced inspection.
    pub fn tree(&self) -> Option<&tree_sitter::Tree> {
        self.tree.as_ref()
    }

    /// Whether the query is valid (no errors).
    pub fn valid(&self) -> bool {
        self.valid
    }

    /// Validation errors.
    pub fn errors(&self) -> &[ValidationError] {
        &self.errors
    }

    /// Validation warnings.
    pub fn warnings(&self) -> &[ValidationWarning] {
        &self.warnings
    }

    /// The validation errors joined into one message, when the query is invalid.
    pub fn invalid_reason(&self) -> Option<String> {
        if self.valid {
            None
        } else {
            Some(
                self.errors
                    .iter()
                    .map(|e| e.message.as_str())
                    .collect::<Vec<_>>()
                    .join("\n"),
            )
        }
    }
}

/// A validation error (fatal).
#[derive(Debug, Clone)]
pub struct ValidationError {
    pub message: String,
    pub location: Option<Location>,
}

/// A validation warning (non-fatal).
#[derive(Debug, Clone)]
pub struct ValidationWarning {
    pub message: String,
    pub location: Option<Location>,
}

/// Location within a query string (0-based).
#[derive(Debug, Clone)]
pub struct Location {
    pub line: usize,
    pub column: usize,
}

// ============================================================================
// Validation Function
// ============================================================================

fn has_error_ancestor(node: &tree_sitter::Node) -> bool {
    let mut cur = node.parent();
    while let Some(p) = cur {
        if p.is_error() {
            return true;
        }
        cur = p.parent();
    }
    false
}

/// Validate query syntax and semantics without executing SQL.
pub fn validate(query: &str) -> Result<Validated> {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    // Parse once and create SourceTree
    let source_tree = match parser::SourceTree::new(query) {
        Ok(st) => st,
        Err(e) => {
            // Parse error - return as validation error
            errors.push(ValidationError {
                message: e.to_string(),
                location: None,
            });
            return Ok(Validated {
                sql: String::new(),
                visual: String::new(),
                has_spec: false,
                tree: None,
                valid: false,
                errors,
                warnings,
            });
        }
    };

    // Extract SQL and viz portions using existing tree
    let sql_part = source_tree.extract_sql().unwrap_or_default();
    let viz_part = source_tree.extract_spec().unwrap_or_default();

    let root = source_tree.root();
    let visualise_stmt = source_tree.find_node(&root, "(visualise_statement) @viz");
    let tabulate_stmt = source_tree.find_node(&root, "(tabulate_statement) @tab");
    let has_spec = visualise_stmt.is_some() || tabulate_stmt.is_some();

    if let Err(e) = source_tree.validate() {
        // The lexer always tokenises VISUALISE / VISUALIZE as
        // `visualise_keyword` (token prec 10 in grammar.js), so the keyword
        // survives even when parsing fails. We give a ggsql-aware message
        // only when the parse error lies on the VISUALISE side: either no
        // visualise_statement was recovered (keyword stranded in an ERROR
        // node) or one was recovered as a fragment under an ERROR ancestor
        // (partial recovery — common when a mapping holds a SQL expression
        // and the parser rolls forward into the SQL portion). When the
        // visualise_statement is a clean top-level child of `query`, the
        // error is in the SQL portion and the generic message is more honest.
        let kw_pos = source_tree
            .find_node(&root, "(visualise_keyword) @kw")
            .map(|n| n.start_position());
        let visualise_side_failed = match &visualise_stmt {
            Some(node) => node.has_error() || has_error_ancestor(node),
            None => kw_pos.is_some(),
        };
        // A specific message from SourceTree::validate() (anything but the
        // generic fallback) is more useful than the VISUALISE-side guess.
        let visualise_side_failed = visualise_side_failed
            && matches!(&e, GgsqlError::ParseError(m) if m == "Parse tree contains errors");
        let (message, location) = if visualise_side_failed {
            (
                "VISUALISE clause was not recognized. Mappings accept column \
                 names only, and FROM accepts a single bare source — not SQL \
                 expressions. Move data transformations to the SELECT clause and \
                 reference the resulting column by name in VISUALISE."
                    .to_string(),
                kw_pos.map(|p| Location {
                    line: p.row,
                    column: p.column,
                }),
            )
        } else {
            (e.to_string(), None)
        };
        errors.push(ValidationError { message, location });
        return Ok(Validated {
            sql: sql_part,
            visual: viz_part,
            has_spec,
            tree: Some(source_tree.tree),
            valid: false,
            errors,
            warnings,
        });
    }

    // Genuine SQL-only query (no parse errors, no VISUALISE/TABULATE clause).
    if !has_spec {
        return Ok(Validated {
            sql: sql_part,
            visual: viz_part,
            has_spec: false,
            tree: None,
            valid: true,
            errors,
            warnings,
        });
    }

    // Build AST from existing tree for validation.
    let specs: Vec<Spec> = match parser::build_ast(&source_tree) {
        Ok(specs) => specs,
        Err(e) => {
            errors.push(ValidationError {
                message: e.to_string(),
                location: None,
            });
            return Ok(Validated {
                sql: sql_part,
                visual: viz_part,
                has_spec,
                tree: Some(source_tree.tree),
                valid: false,
                errors,
                warnings,
            });
        }
    };
    // Reader::execute() resolves only specs[0], so validate that same spec —
    // checking the first of each kind would flag errors in statements
    // execution ignores.
    let first_plot = specs.first().and_then(Spec::as_plot);
    let first_table = specs.first().and_then(Spec::as_table);

    // Reader::execute() resolves only the first VISUALISE/TABULATE statement
    // and silently drops the rest — a query with more than one gets no
    // diagnostic otherwise. This warning is the only signal a caller has that
    // part of their query was ignored.
    if specs.len() > 1 {
        warnings.push(ValidationWarning {
            message: format!(
                "Query has {} VISUALISE/TABULATE statements; only the first is resolved, the rest are ignored.",
                specs.len()
            ),
            location: None,
        });
    }

    // Validate the plot, when the resolved spec is one.
    if let Some(plot) = first_plot {
        // Validate explicit SCALE clauses (e.g. temporal interval strings for
        // breaks).
        let aesthetic_ctx = plot.get_aesthetic_context();
        for scale in &plot.scales {
            errors.extend(scale.validate(&aesthetic_ctx).into_iter().map(|message| {
                ValidationError {
                    message,
                    location: None,
                }
            }));
        }

        // Validate each layer
        for (layer_idx, layer) in plot.layers.iter().enumerate() {
            let context = format!("Layer {}", layer_idx + 1);

            // Check required aesthetics
            // Note: Without schema data, we can only check if mappings exist,
            // not if the columns are valid. We skip this check for wildcards
            // (either layer or global).
            let is_annotation = matches!(
                layer.source,
                Some(crate::plot::types::DataSource::Annotation)
            );
            let has_wildcard =
                layer.mappings.wildcard || (!is_annotation && plot.global_mappings.wildcard);
            if !has_wildcard {
                // Merge global mappings into a temporary copy for validation
                // (mirrors execution-time merge, layer takes precedence)
                let mut merged = layer.clone();
                if !is_annotation {
                    for (aesthetic, value) in &plot.global_mappings.aesthetics {
                        merged
                            .mappings
                            .aesthetics
                            .entry(aesthetic.clone())
                            .or_insert(value.clone());
                    }
                }
                // Geoms with a `geometry` aesthetic (e.g. spatial) auto-detect
                // the geometry column from the result schema at execution time
                // (see detect_geometry_column in execute/mod.rs), so don't
                // require an explicit mapping in schema-less validation.
                if merged.geom.aesthetics().is_required("geometry") {
                    merged
                        .mappings
                        .aesthetics
                        .entry("geometry".to_string())
                        .or_insert(crate::plot::AestheticValue::standard_column(
                            "geometry".to_string(),
                        ));
                }
                if let Err(e) = merged.validate_mapping(&plot.aesthetic_context, false) {
                    errors.push(ValidationError {
                        message: format!("{}: {}", context, e),
                        location: None,
                    });
                }
            }

            // Validate SETTING parameters
            if let Err(e) = layer.validate_settings() {
                errors.push(ValidationError {
                    message: format!("{}: {}", context, e),
                    location: None,
                });
            }

            // The aggregate setting is validated in isolation here so the
            // standalone validate path (which doesn't run the stat) still
            // catches malformed `aggregate` values and unmapped/duplicate
            // targets. The execute path skips this; `stat_aggregate::apply`
            // parses + reports there.
            if let Err(e) = layer.validate_aggregate_setting(plot.aesthetic_context.as_ref()) {
                errors.push(ValidationError {
                    message: format!("{}: {}", context, e),
                    location: None,
                });
            }
        }
    }

    // Validate the table, when the resolved spec is one.
    // `sql_part` already reflects `Table.source`: `extract_sql` synthesizes
    // "SELECT * FROM <source>" for a `TABULATE FROM`, so `sql_part` is only
    // empty when there is neither a `FROM` nor preceding SQL — the same
    // condition `resolve_table_with_reader` rejects at execution time,
    // caught here before any SQL runs.
    if first_table.is_some() && sql_part.trim().is_empty() {
        errors.push(ValidationError {
            message: "TABULATE has no data source: add a FROM, or a SQL query before it"
                .to_string(),
            location: None,
        });
    }

    // Validate the table's clauses (settings, spanner ids, boundaries,
    // operations) — mirrors the per-layer settings validation above.
    if let Some(table) = first_table {
        for message in table.validate() {
            errors.push(ValidationError {
                message,
                location: None,
            });
        }
    }

    Ok(Validated {
        sql: sql_part,
        visual: viz_part,
        has_spec,
        tree: Some(source_tree.tree),
        valid: errors.is_empty(),
        errors,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_with_visual() {
        let validated =
            validate("SELECT 1 as x, 2 as y VISUALISE DRAW point MAPPING x AS x, y AS y").unwrap();
        assert!(validated.has_spec());
        assert_eq!(validated.sql(), "SELECT 1 as x, 2 as y");
        assert!(validated.visual().starts_with("VISUALISE"));
        assert!(validated.tree().is_some());
        assert!(validated.valid());
    }

    #[test]
    fn test_validate_without_visual() {
        let validated = validate("SELECT 1 as x, 2 as y").unwrap();
        assert!(!validated.has_spec());
        assert_eq!(validated.sql(), "SELECT 1 as x, 2 as y");
        assert!(validated.visual().is_empty());
        assert!(validated.tree().is_none());
        assert!(validated.valid());
    }

    #[test]
    fn test_validate_rejects_invalid_temporal_interval_breaks() {
        let validated = validate(
            "SELECT Date, Temp FROM airquality VISUALISE Date AS x, Temp AS y DRAW line SCALE x SETTING breaks => '2 moths'",
        )
        .unwrap();
        assert!(!validated.valid());
        assert!(validated
            .errors()
            .iter()
            .any(|e| e.message.contains("2 moths")));
    }

    #[test]
    fn test_validate_accepts_valid_temporal_interval_breaks() {
        let validated = validate(
            "SELECT Date, Temp FROM airquality VISUALISE Date AS x, Temp AS y DRAW line SCALE x SETTING breaks => '2 months'",
        )
        .unwrap();
        assert!(validated.valid(), "{:?}", validated.errors());
    }

    #[test]
    fn test_validate_warns_on_multiple_spec_statements() {
        // Reader::execute() only ever resolves the first VISUALISE/TABULATE
        // statement; a query with more than one should warn rather than
        // silently drop the rest with no diagnostic at all.
        let validated = validate("SELECT 1 AS x VISUALISE x DRAW point TABULATE *").unwrap();
        assert!(validated.valid());
        assert!(!validated.warnings().is_empty());
        assert!(validated.warnings()[0]
            .message
            .contains("only the first is resolved"));
    }

    #[test]
    fn test_validate_ignores_specs_beyond_the_first() {
        // Execution resolves only specs[0], so a bad setting in an ignored
        // later statement must not flip valid — the multi-spec warning is the
        // only signal for it.
        let validated =
            validate("SELECT 1 AS x VISUALISE x DRAW point TABULATE * FORMAT x SETTING bogus => 1")
                .unwrap();
        assert!(validated.valid());
        assert!(validated.warnings()[0]
            .message
            .contains("only the first is resolved"));

        // And the other way around: an ignored plot's bad setting, table first.
        let validated =
            validate("SELECT 1 AS x TABULATE * VISUALISE x DRAW point SETTING bogus => 1").unwrap();
        assert!(validated.valid());

        // The same bad setting in the resolved first spec still fails.
        let validated =
            validate("SELECT 1 AS x TABULATE * FORMAT x SETTING bogus => 1 VISUALISE x DRAW point")
                .unwrap();
        assert!(!validated.valid());
    }

    #[test]
    fn test_validate_table_facet_rejects_an_unknown_setting() {
        let validated = validate("TABULATE * FROM sales FACET region SETTING bogus => 1").unwrap();
        assert!(!validated.valid());
        assert!(validated.errors()[0].message.starts_with("FACET: "));
    }

    #[test]
    fn test_validate_summarise_rejects_an_unknown_operation() {
        let validated = validate("TABULATE * FROM sales SUMMARISE meen OF foo").unwrap();
        assert!(!validated.valid());
        assert!(validated.errors()[0]
            .message
            .contains("SUMMARISE 1: Unknown operation 'meen'"));
    }

    #[test]
    fn test_validate_summarise_accepts_operations_case_insensitively() {
        let validated = validate("TABULATE * FROM sales SUMMARISE MEAN OF foo").unwrap();
        assert!(validated.valid());
    }

    #[test]
    fn test_validate_summarise_rejects_positional_operations() {
        let validated = validate("TABULATE * FROM sales SUMMARISE first OF foo").unwrap();
        assert!(!validated.valid());
    }

    #[test]
    fn test_validate_summarise_accepts_a_template_with_known_stats() {
        let validated =
            validate("TABULATE * FROM sales SUMMARISE '{mean:num %.2f} +/- {SDEV}' OF foo")
                .unwrap();
        assert!(validated.valid());
    }

    #[test]
    fn test_validate_summarise_rejects_a_template_with_an_unknown_stat() {
        let validated =
            validate("TABULATE * FROM sales SUMMARISE '{mean} of {meen}' OF foo").unwrap();
        assert!(!validated.valid());
        assert!(validated.errors()[0]
            .message
            .contains("SUMMARISE 1: Unknown operation 'meen'"));
    }

    #[test]
    fn test_validate_summarise_rejects_a_malformed_template() {
        let validated = validate("TABULATE * FROM sales SUMMARISE '{mean' OF foo").unwrap();
        assert!(!validated.valid());
        assert!(validated.errors()[0].message.contains("Missing '}'"));
    }

    #[test]
    fn test_validate_summarise_rejects_a_bad_setting() {
        let validated =
            validate("TABULATE * FROM sales SUMMARISE mean OF foo SETTING place => 'middle'")
                .unwrap();
        assert!(!validated.valid());
        assert!(validated.errors()[0].message.contains("SUMMARISE 1:"));
    }

    #[test]
    fn test_validate_tabulate_from_is_valid() {
        // A TABULATE FROM has a data source (extract_sql injects
        // "SELECT * FROM <source>" the same way it does for VISUALISE FROM),
        // so it's recognized as having a Spec and reported valid.
        let validated = validate("TABULATE * FROM sales").unwrap();
        assert!(validated.has_spec());
        assert_eq!(validated.sql(), "SELECT * FROM sales");
        assert!(validated.visual().starts_with("TABULATE"));
        assert!(validated.valid());
        assert!(validated.errors().is_empty());
    }

    #[test]
    fn test_validate_bare_tabulate_has_no_data_source() {
        // A bare TABULATE, with neither a FROM nor a preceding SQL query, has
        // no data source — caught here before any SQL runs, mirroring
        // `resolve_table_with_reader`'s execution-time rejection of the same
        // query.
        let validated = validate("TABULATE *").unwrap();
        assert!(validated.has_spec());
        assert!(!validated.valid());
        assert!(validated.errors()[0].message.contains("no data source"));
    }

    #[test]
    fn test_validate_valid_query() {
        let validated =
            validate("SELECT 1 as x, 2 as y VISUALISE DRAW point MAPPING x AS x, y AS y").unwrap();
        assert!(
            validated.valid(),
            "Expected valid query: {:?}",
            validated.errors()
        );
        assert!(validated.errors().is_empty());
    }

    #[test]
    fn test_validate_missing_required_aesthetic() {
        // Line requires both x and y; mapping only x is invalid.
        let validated =
            validate("SELECT 1 as x, 2 as y VISUALISE DRAW line MAPPING x AS x").unwrap();
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
        assert!(validated.errors()[0].message.contains("y"));
    }

    #[test]
    fn test_validate_syntax_error() {
        let validated = validate("SELECT 1 VISUALISE DRAW invalidgeom").unwrap();
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
    }

    #[test]
    fn test_validate_sql_and_visual_content() {
        let query = "SELECT 1 as x, 2 as y VISUALISE DRAW point MAPPING x AS x, y AS y DRAW line MAPPING x AS x, y AS y";
        let validated = validate(query).unwrap();

        assert!(validated.has_spec());
        assert_eq!(validated.sql(), "SELECT 1 as x, 2 as y");
        assert!(validated.visual().contains("DRAW point"));
        assert!(validated.visual().contains("DRAW line"));
        assert!(validated.valid());
    }

    #[test]
    fn test_validate_sql_only() {
        let query = "SELECT 1 as x, 2 as y";
        let validated = validate(query).unwrap();

        // SQL-only queries should be valid (just syntax check)
        assert!(validated.valid());
        assert!(validated.errors().is_empty());
    }

    #[test]
    fn test_validate_color_aesthetic_on_line() {
        // color should be valid on line geom (has stroke)
        let validated = validate(
            "SELECT 1 as x, 2 as y VISUALISE DRAW line MAPPING x AS x, y AS y, region AS color",
        )
        .unwrap();
        assert!(
            validated.valid(),
            "color should be accepted on line geom: {:?}",
            validated.errors()
        );
    }

    #[test]
    fn test_validate_color_aesthetic_on_point() {
        // color should be valid on point geom (has stroke + fill)
        let validated = validate(
            "SELECT 1 as x, 2 as y VISUALISE DRAW point MAPPING x AS x, y AS y, cat AS color",
        )
        .unwrap();
        assert!(
            validated.valid(),
            "color should be accepted on point geom: {:?}",
            validated.errors()
        );
    }

    #[test]
    fn test_validate_background_aesthetic_on_text() {
        // background is the text geom's box-background channel; it should validate
        // both mapped and as a constant
        for query in [
            "SELECT 1 as x, 2 as y, 'a' as lbl, 'c' as cat VISUALISE DRAW text MAPPING x AS x, y AS y, lbl AS label, cat AS background",
            "SELECT 1 as x, 2 as y, 'a' as lbl VISUALISE DRAW text MAPPING x AS x, y AS y, lbl AS label SETTING background => 'white'",
        ] {
            let validated = validate(query).unwrap();
            assert!(
                validated.valid(),
                "background should be accepted on text geom: {:?}",
                validated.errors()
            );
        }
    }

    #[test]
    fn test_validate_colour_spelling() {
        // British spelling 'colour' should work (normalized by parser to 'color')
        let validated = validate(
            "SELECT 1 as x, 2 as y VISUALISE DRAW line MAPPING x AS x, y AS y, region AS colour",
        )
        .unwrap();
        assert!(
            validated.valid(),
            "colour (British) should be accepted: {:?}",
            validated.errors()
        );
    }

    #[test]
    fn test_validate_global_color_mapping() {
        // Global color mapping should validate correctly
        let validated =
            validate("SELECT 1 as x, 2 as y VISUALISE x AS x, y AS y, region AS color DRAW line")
                .unwrap();
        assert!(
            validated.valid(),
            "global color mapping should be accepted: {:?}",
            validated.errors()
        );
    }

    // Issue #256: SQL expressions in VISUALISE mappings used to be silently
    // consumed as SQL, with validate() reporting valid=true and has_spec=false.
    // The fix detects a stray visualise_keyword node (one that didn't make it
    // into a visualise_statement) and emits an actionable error.

    #[test]
    fn test_validate_cast_in_visualise_mapping() {
        let query = "SELECT sex, survived, COUNT(*) AS n FROM titanic GROUP BY sex, survived\n\
                     VISUALISE sex AS x, n AS y, CAST(survived AS VARCHAR) AS fill\n\
                     DRAW bar";
        let validated = validate(query).unwrap();
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
        let msg = &validated.errors()[0].message;
        assert!(
            msg.contains("VISUALISE") && msg.contains("column"),
            "expected helpful message, got: {msg}"
        );
        assert!(validated.errors()[0].location.is_some());
    }

    #[test]
    fn test_validate_function_call_in_visualise_mapping() {
        let query = "SELECT t, v FROM data VISUALISE date_trunc('day', t) AS x, v AS y DRAW line";
        let validated = validate(query).unwrap();
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
        assert!(validated.errors()[0].message.contains("VISUALISE"));
    }

    #[test]
    fn test_validate_lowercase_visualise_keyword_with_expression() {
        let query = "SELECT a, b FROM t visualise cast(a as varchar) as x, b as y draw point";
        let validated = validate(query).unwrap();
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
    }

    #[test]
    fn test_validate_us_visualize_spelling_with_expression() {
        let query = "SELECT a, b FROM t VISUALIZE CAST(a AS VARCHAR) AS x, b AS y DRAW point";
        let validated = validate(query).unwrap();
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
    }

    #[test]
    fn test_validate_sql_side_error_does_not_blame_visualise() {
        // When the parse error is in the SQL portion but the VISUALISE clause
        // is fully recovered, we must not emit the "VISUALISE clause was not
        // recognized" message — the VISUALISE clause is fine.
        let query = "SELECT @@@ FROM t VISUALISE a AS x, b AS y DRAW point";
        let validated = validate(query).unwrap();
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
        let msg = &validated.errors()[0].message;
        assert!(
            !msg.contains("VISUALISE clause was not recognized"),
            "SQL-side error should not be reported as a VISUALISE error, got: {msg}"
        );
    }

    #[test]
    fn test_validate_visualise_in_string_literal_is_valid() {
        // VISUALISE inside a string literal must NOT trigger the new error —
        // tree-sitter classifies it as part of a string node.
        let validated = validate("SELECT 'VISUALISE' AS s").unwrap();
        assert!(
            validated.valid(),
            "string literal containing VISUALISE should be valid: {:?}",
            validated.errors()
        );
        assert!(!validated.has_spec());
    }

    #[test]
    fn test_validate_visualise_in_comment_is_valid() {
        // VISUALISE inside a comment must NOT trigger the new error.
        let validated = validate("SELECT 1 AS x -- VISUALISE here\n").unwrap();
        assert!(
            validated.valid(),
            "comment containing VISUALISE should be valid: {:?}",
            validated.errors()
        );
        assert!(!validated.has_spec());
    }

    #[test]
    #[cfg(feature = "spatial")]
    fn test_validate_spatial_geometry_mapping_optional() {
        // The spatial geom auto-detects its geometry column from the result
        // schema at execution time, so schema-less validation must not
        // require an explicit `geometry` mapping.
        let query = "SELECT name, geom, gdp FROM world VISUALISE DRAW spatial MAPPING gdp AS fill";
        let validated = validate(query).unwrap();
        assert!(
            validated.valid(),
            "spatial layer without explicit geometry mapping should be valid: {:?}",
            validated.errors()
        );

        // An explicit geometry mapping remains valid too.
        let query = "SELECT name, geom, gdp FROM world VISUALISE DRAW spatial MAPPING geom AS geometry, gdp AS fill";
        let validated = validate(query).unwrap();
        assert!(
            validated.valid(),
            "spatial layer with explicit geometry mapping should be valid: {:?}",
            validated.errors()
        );
    }

    #[test]
    #[cfg(feature = "spatial")]
    fn test_validate_spatial_map_patterns() {
        // The canonical map patterns: all rely on geometry auto-detection and
        // must pass schema-less validation.

        // Choropleth: user data joined to ggsql:world, fill mapping only.
        let choropleth = "SELECT w.name, w.geom, s.revenue FROM ggsql:world w JOIN sales_by_country s ON w.iso_a3 = s.country_code VISUALISE DRAW spatial MAPPING revenue AS fill";
        let validated = validate(choropleth).unwrap();
        assert!(
            validated.valid(),
            "choropleth should be valid: {:?}",
            validated.errors()
        );

        // Point map: null-sentinel fill, layer-level FROM, named projection.
        let point_map = "SELECT city, lon, lat, passengers FROM airports VISUALISE DRAW spatial MAPPING null AS fill FROM ggsql:world DRAW point MAPPING lon, lat, passengers AS size PROJECT TO natural";
        let validated = validate(point_map).unwrap();
        assert!(
            validated.valid(),
            "point map should be valid: {:?}",
            validated.errors()
        );

        // Orthographic globe with an explicit origin.
        let globe = "SELECT longitude, latitude, mag FROM quakes VISUALISE DRAW spatial MAPPING null AS fill FROM ggsql:world DRAW point MAPPING longitude AS lon, latitude AS lat, mag AS size PROJECT TO orthographic SETTING origin => (-165, 25)";
        let validated = validate(globe).unwrap();
        assert!(
            validated.valid(),
            "orthographic globe should be valid: {:?}",
            validated.errors()
        );
    }
}
