//! Query validation without SQL execution.
//!
//! This module provides query syntax and semantic validation without executing
//! any SQL. Use this for IDE integration, syntax checking, and query inspection.

use crate::parser::{self, SourceTree};
use crate::{GgsqlError, Plot, Spec, Table};

// ============================================================================
// Core Types
// ============================================================================

/// Result of `validate()` — query inspection and validation without SQL execution.
pub struct ResolvedQuery {
    /// The parsed source tree; `None` only when the query could not be
    /// parsed at all.
    pub tree: Option<SourceTree>,
    /// The built specs; `None` when the AST could not be built (a SQL-only
    /// query yields `Some(vec![])`).
    pub specs: Option<Vec<Spec>>,
    /// The diagnostics gathered during resolution.
    pub diagnostics: Diagnostics,
}

impl ResolvedQuery {
    /// Whether the query is valid (no errors).
    pub fn valid(&self) -> bool {
        self.diagnostics.valid()
    }

    /// Validation errors.
    pub fn errors(&self) -> &[ValidationError] {
        self.diagnostics.errors()
    }

    /// Validation warnings.
    pub fn warnings(&self) -> &[ValidationWarning] {
        self.diagnostics.warnings()
    }
}

/// Errors and warnings produced by a resolution or validation step.
pub struct Diagnostics {
    errors: Vec<ValidationError>,
    warnings: Vec<ValidationWarning>,
}

impl Diagnostics {
    /// Empty diagnostics.
    pub fn new() -> Self {
        Self {
            errors: Vec::new(),
            warnings: Vec::new(),
        }
    }

    /// Whether there are no errors.
    pub fn valid(&self) -> bool {
        self.errors.is_empty()
    }

    /// Validation errors.
    pub fn errors(&self) -> &[ValidationError] {
        &self.errors
    }

    /// Validation warnings.
    pub fn warnings(&self) -> &[ValidationWarning] {
        &self.warnings
    }

    /// `Err` with the joined error messages when invalid, `Ok` when valid.
    pub fn check(&self) -> Result<(), GgsqlError> {
        if self.valid() {
            return Ok(());
        }
        let message = self
            .errors
            .iter()
            .map(|e| e.message.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        Err(GgsqlError::ValidationError(message))
    }

    /// Merge another step's diagnostics into this one.
    pub fn extend(&mut self, other: Diagnostics) {
        self.errors.extend(other.errors);
        self.warnings.extend(other.warnings);
    }

    pub(crate) fn push_error(&mut self, message: String, location: Option<Location>) {
        self.errors.push(ValidationError { message, location });
    }

    pub(crate) fn push_warning(&mut self, message: String) {
        self.warnings.push(ValidationWarning {
            message,
            location: None,
        });
    }
}

impl Default for Diagnostics {
    fn default() -> Self {
        Self::new()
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

/// Resolution step 1: build the source tree from a query string.
///
/// The tree is returned even when it contains errors, so callers can inspect
/// how far parsing got; diagnostics describe what went wrong. `None` is
/// returned only when the tree cannot be built at all.
pub fn resolve_query(query: &str) -> (Option<SourceTree>, Diagnostics) {
    let mut diagnostics = Diagnostics::new();

    let source_tree = match parser::SourceTree::new(query) {
        Ok(st) => st,
        Err(e) => {
            diagnostics.push_error(e.to_string(), None);
            return (None, diagnostics);
        }
    };

    if let Err(e) = source_tree.validate() {
        let root = source_tree.root();
        let visualise_stmt = source_tree.find_node(&root, "(visualise_statement) @viz");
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
        diagnostics.push_error(message, location);
    }

    (Some(source_tree), diagnostics)
}

/// Resolution step 2: build the typed specs from a source tree.
///
/// One spec per VISUALISE/TABULATE statement, in source order; a SQL-only
/// query yields an empty vec. `None` is returned only when the AST cannot
/// be built at all.
pub fn resolve_specs(source_tree: &SourceTree) -> (Option<Vec<Spec>>, Diagnostics) {
    let mut diagnostics = Diagnostics::new();
    match parser::build_ast(source_tree) {
        Ok(specs) => (Some(specs), diagnostics),
        Err(e) => {
            diagnostics.push_error(e.to_string(), None);
            (None, diagnostics)
        }
    }
}

/// Validation step 3a: semantic checks for a plot spec.
pub fn validate_plot(source_tree: &SourceTree, plot: &Plot) -> Diagnostics {
    let mut diagnostics = Diagnostics::new();

    // A layer without its own source relies on preceding SQL. `extract_sql`
    // synthesizes "SELECT * FROM <source>" for a `VISUALISE FROM`, so an
    // empty SQL part means no global data — the same condition execution
    // rejects per layer, caught here before any SQL runs. Annotation layers
    // carry Some(DataSource::Annotation) and need no data.
    let has_global_data = !source_tree
        .extract_sql()
        .unwrap_or_default()
        .trim()
        .is_empty();

    // When no layer has its own source, a missing global query is the likely
    // mistake — report once, pointing at the global fix. When some layers do
    // have sources, the user is deliberately using per-layer FROM and missed
    // one, so report per layer.
    if !has_global_data {
        let unsourced: Vec<usize> = plot
            .layers
            .iter()
            .enumerate()
            .filter(|(_, l)| l.source.is_none())
            .map(|(i, _)| i)
            .collect();
        if unsourced.len() == plot.layers.len() {
            diagnostics.push_error(
                "no data source: add a SQL query before VISUALISE (or a FROM to each layer)"
                    .to_string(),
                None,
            );
        } else if !unsourced.is_empty() {
            let indices: Vec<usize> = unsourced.into_iter().map(|i| i + 1).collect();
            diagnostics.push_error(
                format!(
                    "Layer {}: no data source: add a FROM to the layer, or a SQL query before VISUALISE",
                    crate::and_list(&indices)
                ),
                None,
            );
        }
    }

    // Validate the plot's layers (mappings, settings, aggregate) — mirrors
    // the clause validation in validate_table.
    for message in plot.validate() {
        diagnostics.push_error(message, None);
    }

    diagnostics
}

/// Validation step 3b: semantic checks for a table spec.
pub fn validate_table(source_tree: &SourceTree, table: &Table) -> Diagnostics {
    let mut diagnostics = Diagnostics::new();

    // `extract_sql` synthesizes "SELECT * FROM <source>" for a `TABULATE
    // FROM`, so the SQL part is only empty when there is neither a `FROM`
    // nor preceding SQL — the same condition `resolve_table_with_reader`
    // rejects at execution time, caught here before any SQL runs.
    let sql_part = source_tree.extract_sql().unwrap_or_default();
    if sql_part.trim().is_empty() {
        diagnostics.push_error(
            "TABULATE has no data source: add a FROM, or a SQL query before it".to_string(),
            None,
        );
    }

    // Validate the table's clauses (settings, spanner ids, boundaries,
    // operations) — mirrors the per-layer settings validation in
    // validate_plot.
    for message in table.validate() {
        diagnostics.push_error(message, None);
    }

    diagnostics
}

/// Validate query syntax and semantics without executing SQL.
pub fn validate(query: &str) -> ResolvedQuery {
    let (tree, mut diagnostics) = resolve_query(query);

    // Parse diagnostics are fatal for the remaining steps.
    if !diagnostics.valid() {
        return ResolvedQuery {
            tree,
            specs: None,
            diagnostics,
        };
    }
    // resolve_query with no errors always yields a tree.
    let Some(source_tree) = tree else {
        return ResolvedQuery {
            tree: None,
            specs: None,
            diagnostics,
        };
    };

    // Build the AST; for a SQL-only query this is an empty vec and the
    // semantic checks below find nothing to check.
    let (specs, spec_diagnostics) = resolve_specs(&source_tree);
    diagnostics.extend(spec_diagnostics);
    let Some(specs) = specs else {
        return ResolvedQuery {
            tree: Some(source_tree),
            specs: None,
            diagnostics,
        };
    };
    // Reader::execute() resolves only the first VISUALISE/TABULATE statement
    // and silently drops the rest — a query with more than one gets no
    // diagnostic otherwise. This warning is the only signal a caller has that
    // part of their query was ignored.
    if specs.len() > 1 {
        diagnostics.push_warning(format!(
            "Query has {} VISUALISE/TABULATE statements; only the first is resolved, the rest are ignored.",
            specs.len()
        ));
    }

    // Reader::execute() resolves only specs[0], so validate that same spec —
    // checking the first of each kind would flag errors in statements
    // execution ignores.
    let semantic_diagnostics = match specs.first() {
        Some(Spec::Plot(plot)) => validate_plot(&source_tree, plot),
        Some(Spec::Table(table)) => validate_table(&source_tree, table),
        None => Diagnostics::new(),
    };
    diagnostics.extend(semantic_diagnostics);

    ResolvedQuery {
        tree: Some(source_tree),
        specs: Some(specs),
        diagnostics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_with_visual() {
        let validated =
            validate("SELECT 1 as x, 2 as y VISUALISE DRAW point MAPPING x AS x, y AS y");
        assert!(validated.tree.as_ref().is_some_and(SourceTree::has_spec));
        assert!(validated.tree.is_some());
        assert!(validated.valid());
    }

    #[test]
    fn test_validate_without_visual() {
        let validated = validate("SELECT 1 as x, 2 as y");
        assert!(!validated.tree.as_ref().is_some_and(SourceTree::has_spec));
        assert!(validated.tree.is_some());
        assert!(validated.valid());
    }

    #[test]
    fn test_validate_warns_on_multiple_spec_statements() {
        // Reader::execute() only ever resolves the first VISUALISE/TABULATE
        // statement; a query with more than one should warn rather than
        // silently drop the rest with no diagnostic at all.
        let validated = validate("SELECT 1 AS x VISUALISE x DRAW point TABULATE *");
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
            validate("SELECT 1 AS x VISUALISE x DRAW point TABULATE * FORMAT x SETTING bogus => 1");
        assert!(validated.valid());
        assert!(validated.warnings()[0]
            .message
            .contains("only the first is resolved"));

        // And the other way around: an ignored plot's bad setting, table first.
        let validated =
            validate("SELECT 1 AS x TABULATE * VISUALISE x DRAW point SETTING bogus => 1");
        assert!(validated.valid());

        // The same bad setting in the resolved first spec still fails.
        let validated =
            validate("SELECT 1 AS x TABULATE * FORMAT x SETTING bogus => 1 VISUALISE x DRAW point");
        assert!(!validated.valid());
    }

    #[test]
    fn test_validate_table_facet_rejects_an_unknown_setting() {
        let validated = validate("TABULATE * FROM sales FACET region SETTING bogus => 1");
        assert!(!validated.valid());
        assert!(validated.errors()[0].message.starts_with("FACET: "));
    }

    #[test]
    fn test_validate_summarise_rejects_an_unknown_operation() {
        let validated = validate("TABULATE * FROM sales SUMMARISE meen OF foo");
        assert!(!validated.valid());
        assert!(validated.errors()[0]
            .message
            .contains("SUMMARISE 1: Unknown operation 'meen'"));
    }

    #[test]
    fn test_validate_summarise_accepts_operations_case_insensitively() {
        let validated = validate("TABULATE * FROM sales SUMMARISE MEAN OF foo");
        assert!(validated.valid());
    }

    #[test]
    fn test_validate_summarise_rejects_positional_operations() {
        let validated = validate("TABULATE * FROM sales SUMMARISE first OF foo");
        assert!(!validated.valid());
    }

    #[test]
    fn test_validate_summarise_accepts_a_template_with_known_stats() {
        let validated =
            validate("TABULATE * FROM sales SUMMARISE '{mean:num %.2f} +/- {SDEV}' OF foo");
        assert!(validated.valid());
    }

    #[test]
    fn test_validate_summarise_rejects_a_template_with_an_unknown_stat() {
        let validated = validate("TABULATE * FROM sales SUMMARISE '{mean} of {meen}' OF foo");
        assert!(!validated.valid());
        assert!(validated.errors()[0]
            .message
            .contains("SUMMARISE 1: Unknown operation 'meen'"));
    }

    #[test]
    fn test_validate_summarise_rejects_a_malformed_template() {
        let validated = validate("TABULATE * FROM sales SUMMARISE '{mean' OF foo");
        assert!(!validated.valid());
        assert!(validated.errors()[0].message.contains("Missing '}'"));
    }

    #[test]
    fn test_validate_summarise_rejects_a_bad_setting() {
        let validated =
            validate("TABULATE * FROM sales SUMMARISE mean OF foo SETTING place => 'middle'");
        assert!(!validated.valid());
        assert!(validated.errors()[0].message.contains("SUMMARISE 1:"));
    }

    #[test]
    fn test_validate_tabulate_from_is_valid() {
        // A TABULATE FROM has a data source (extract_sql injects
        // "SELECT * FROM <source>" the same way it does for VISUALISE FROM),
        // so it's recognized as having a Spec and reported valid.
        let validated = validate("TABULATE * FROM sales");
        assert!(validated.tree.as_ref().is_some_and(SourceTree::has_spec));
        assert!(validated.valid());
        assert!(validated.errors().is_empty());
    }

    #[test]
    fn test_validate_bare_visualise_layer_has_no_data_source() {
        // A layer without its own FROM and with no preceding SQL has no data
        // source — caught here before any SQL runs, mirroring execution's
        // rejection of the same query. With no layer sourced anywhere, the
        // message points at the global fix.
        let validated = validate("VISUALISE x AS x, y AS y DRAW point");
        assert!(!validated.valid());
        assert!(validated.errors()[0]
            .message
            .contains("no data source: add a SQL query before VISUALISE"));
    }

    #[test]
    fn test_validate_multi_layer_without_any_source_reports_once() {
        // With no layer sourced, one global error rather than one per layer.
        let validated = validate("VISUALISE x AS x, y AS y DRAW point DRAW line");
        assert!(!validated.valid());
        let no_source_errors: Vec<_> = validated
            .errors()
            .iter()
            .filter(|e| e.message.contains("no data source"))
            .collect();
        assert_eq!(no_source_errors.len(), 1);
        assert!(no_source_errors[0]
            .message
            .contains("add a SQL query before VISUALISE"));
    }

    #[test]
    fn test_validate_mixed_layer_sources_report_per_layer() {
        // One layer has FROM, the other doesn't: the user is deliberately
        // using per-layer sources and missed one, so the error names the
        // unsourced layers.
        let validated =
            validate("VISUALISE x AS x, y AS y DRAW point DRAW point MAPPING FROM sales");
        assert!(!validated.valid());
        assert!(validated.errors().iter().any(|e| e
            .message
            .contains("Layer 1: no data source: add a FROM to the layer")));
    }

    #[test]
    fn test_validate_mixed_layer_sources_list_unsourced_layers() {
        // Several unsourced layers are listed in one message.
        let validated = validate(
            "VISUALISE x AS x, y AS y \
             DRAW point DRAW point MAPPING FROM sales DRAW line DRAW line",
        );
        assert!(!validated.valid());
        assert!(validated
            .errors()
            .iter()
            .any(|e| e.message.contains("Layer 1, 3, and 4: no data source")));
    }

    #[test]
    fn test_validate_visualise_from_has_a_data_source() {
        let validated = validate("VISUALISE x AS x, y AS y FROM sales DRAW point");
        assert!(
            validated.valid(),
            "VISUALISE FROM should validate: {:?}",
            validated.errors()
        );
    }

    #[test]
    fn test_validate_leading_from_has_a_data_source() {
        // DuckDB-style FROM-first: `FROM t` counts as SQL, so layers without
        // their own source still have global data.
        let validated = validate("FROM sales VISUALISE x AS x, y AS y DRAW point");
        assert!(
            validated.valid(),
            "leading FROM should validate: {:?}",
            validated.errors()
        );
    }

    #[test]
    fn test_validate_annotation_setting_position_counts_as_mapping() {
        // PLACE layers get position/required SETTING parameters promoted to
        // mappings at execution (process_annotation_layer), so a SETTING-only
        // position is not a missing mapping.
        let validated = validate(
            "VISUALISE FROM ggsql:penguins DRAW point MAPPING bill_len AS x, bill_dep AS y \
             PLACE rule SETTING x => 45",
        );
        assert!(validated.valid(), "{:?}", validated.errors());
    }

    #[test]
    fn test_validate_annotation_diagonal_rule() {
        // `y` becomes the undeclared `pos2` setting, which annotation
        // promotion still accepts (it goes by position, not supported list).
        let validated = validate(
            "VISUALISE FROM ggsql:penguins DRAW point MAPPING bill_len AS x, bill_dep AS y \
             PLACE rule SETTING slope => 0.4, y => -1",
        );
        assert!(validated.valid(), "{:?}", validated.errors());
    }

    #[test]
    fn test_validate_annotation_missing_position_still_errors() {
        let validated = validate(
            "VISUALISE FROM ggsql:penguins DRAW point MAPPING bill_len AS x, bill_dep AS y \
             PLACE rule SETTING slope => 0.4",
        );
        assert!(!validated.valid());
        assert!(validated
            .errors()
            .iter()
            .any(|e| e.message.contains("requires the aesthetic")));
    }

    #[test]
    fn test_validate_draw_setting_position_still_errors() {
        // DRAW layers get no SETTING→mapping promotion at execution, so a
        // SETTING-only position stays a missing-mapping error.
        let validated = validate(
            "VISUALISE FROM ggsql:penguins DRAW point MAPPING bill_len AS x, bill_dep AS y \
             DRAW rule SETTING y => 70",
        );
        assert!(!validated.valid());
        assert!(validated
            .errors()
            .iter()
            .any(|e| e.message.contains("requires the aesthetic")));
    }

    #[test]
    fn test_validate_aggregate_target_via_alias() {
        // Execution splits the `color` mapping alias into stroke/fill before
        // the stat runs (resolve_aesthetic_aliases), so an aggregate target
        // of `color` resolves; validation mirrors the split.
        let validated = validate(
            "VISUALISE date AS x, lo AS ymin, hi AS ymax, temp AS color FROM weather \
             DRAW range SETTING aggregate => ('color:diff')",
        );
        assert!(validated.valid(), "{:?}", validated.errors());
    }

    #[test]
    fn test_validate_aggregate_target_skipped_for_wildcard() {
        // A wildcard layer's mappings are only known once the schema is, so
        // aggregate target resolution is deferred to execution; the
        // vocabulary half still runs.
        let validated =
            validate("SELECT * FROM sales VISUALISE * DRAW point SETTING aggregate => 'y:mean'");
        assert!(validated.valid(), "{:?}", validated.errors());

        let validated = validate(
            "SELECT * FROM sales VISUALISE * DRAW point SETTING aggregate => 'y:notafunction'",
        );
        assert!(!validated.valid());
    }

    #[test]
    fn test_validate_plot_without_layers() {
        let validated = validate("SELECT 1 AS x, 2 AS y VISUALISE x, y");
        assert!(!validated.valid());
        assert!(validated
            .errors()
            .iter()
            .any(|e| e.message.contains("no layers")));
    }

    #[test]
    fn test_validate_null_mapping_opt_out() {
        // `null AS fill` removes an inherited global mapping (execution's
        // null sentinel), so it is valid even on a geom without fill.
        let validated = validate(
            "SELECT 1 AS x, 2 AS y, 'A' AS region \
             VISUALISE x, y, region AS fill DRAW point DRAW line MAPPING null AS fill",
        );
        assert!(validated.valid(), "{:?}", validated.errors());
    }

    #[test]
    fn test_validate_all_layers_sourced_needs_no_global_sql() {
        // Every layer carries its own FROM, so a missing global query is no
        // mistake.
        let validated = validate("VISUALISE DRAW point MAPPING id AS x, val AS y FROM sales");
        assert!(validated.valid(), "{:?}", validated.errors());
    }

    #[test]
    fn test_validate_bare_tabulate_has_no_data_source() {
        // A bare TABULATE, with neither a FROM nor a preceding SQL query, has
        // no data source — caught here before any SQL runs, mirroring
        // `resolve_table_with_reader`'s execution-time rejection of the same
        // query.
        let validated = validate("TABULATE *");
        assert!(validated.tree.as_ref().is_some_and(SourceTree::has_spec));
        assert!(!validated.valid());
        assert!(validated.errors()[0].message.contains("no data source"));
    }

    #[test]
    fn test_validate_facet_rejects_ncol_on_grid() {
        let validated = validate(
            "SELECT 1 AS x, 2 AS y, 'a' AS g, 'b' AS h VISUALISE x AS x, y AS y DRAW point \
             FACET g BY h SETTING ncol => 2",
        );
        assert!(!validated.valid());
        assert!(validated.errors().iter().any(|e| e
            .message
            .contains("FACET: Setting 'ncol' is only allowed for 1 dimensional facets")));
    }

    #[test]
    fn test_validate_facet_rejects_unknown_setting() {
        let validated = validate(
            "SELECT 1 AS x, 2 AS y, 'a' AS g VISUALISE x AS x, y AS y DRAW point \
             FACET g SETTING bogus => 2",
        );
        assert!(!validated.valid());
        assert!(validated
            .errors()
            .iter()
            .any(|e| e.message.starts_with("FACET: ")));
    }

    #[test]
    fn test_validate_facet_rejects_invalid_free() {
        let validated = validate(
            "SELECT 1 AS x, 2 AS y, 'a' AS g VISUALISE x AS x, y AS y DRAW point \
             FACET g SETTING free => 'z'",
        );
        assert!(!validated.valid());
        assert!(validated
            .errors()
            .iter()
            .any(|e| e.message.contains("invalid 'free' value 'z'")));
    }

    #[test]
    fn test_validate_facet_rejects_ncol_and_nrow() {
        let validated = validate(
            "SELECT 1 AS x, 2 AS y, 'a' AS g VISUALISE x AS x, y AS y DRAW point \
             FACET g SETTING ncol => 2, nrow => 3",
        );
        assert!(!validated.valid());
        assert!(validated
            .errors()
            .iter()
            .any(|e| e.message.contains("cannot both be specified")));
    }

    #[test]
    fn test_validate_facet_rejects_column_without_row() {
        let validated = validate(
            "SELECT 1 AS x, 2 AS y, 'a' AS g VISUALISE x AS x, y AS y \
             DRAW point MAPPING g AS column",
        );
        assert!(!validated.valid());
        assert!(validated
            .errors()
            .iter()
            .any(|e| e.message.contains("requires both 'row' and 'column'")));
    }

    #[test]
    fn test_validate_facet_rejects_row_column_under_wrap_clause() {
        let validated = validate(
            "SELECT 1 AS x, 2 AS y, 'a' AS g, 'b' AS h VISUALISE x AS x, y AS y \
             DRAW point MAPPING g AS row, h AS column FACET g",
        );
        assert!(!validated.valid());
        assert!(validated
            .errors()
            .iter()
            .any(|e| e.message.contains("FACET clause uses Wrap layout")));
    }

    #[test]
    fn test_validate_layer_remapping_rejects_unknown_stat_column() {
        let validated =
            validate("SELECT 1 AS x VISUALISE x AS x DRAW histogram REMAPPING bogus AS y");
        assert!(!validated.valid());
        assert!(validated.errors().iter().any(|e| e
            .message
            .contains("REMAPPING references unknown stat column 'bogus'")));
    }

    #[test]
    fn test_validate_layer_remapping_rejects_unsupported_target() {
        let validated =
            validate("SELECT 1 AS x VISUALISE x AS x DRAW histogram REMAPPING count AS shape");
        assert!(!validated.valid());
        assert!(validated.errors().iter().any(|e| e
            .message
            .contains("REMAPPING targets unsupported aesthetic 'shape' for geom 'histogram'")));
    }

    #[test]
    fn test_validate_place_rejects_mismatched_array_lengths() {
        let validated = validate(
            "VISUALISE 1 AS x PLACE text SETTING x => [1, 2, 3], y => [10, 20], \
             label => ['a', 'b', 'c']",
        );
        assert!(!validated.valid());
        assert!(validated.errors().iter().any(|e| e
            .message
            .contains("mismatched array lengths: 'y' has length 2")));
    }

    #[test]
    fn test_validate_layer_rejects_literal_weight() {
        let validated = validate("SELECT 1 AS x VISUALISE x AS x DRAW bar MAPPING 5 AS weight");
        assert!(!validated.valid());
        assert!(validated.errors().iter().any(|e| e
            .message
            .contains("bar weight aesthetic must be a column, not a literal")));
    }

    #[test]
    fn test_validate_scale_rejects_continuous_on_facet() {
        let validated = validate(
            "SELECT 1 AS x, 2 AS y, 'a' AS region VISUALISE x AS x, y AS y \
             DRAW point FACET region SCALE CONTINUOUS panel",
        );
        assert!(!validated.valid());
        assert!(validated.errors().iter().any(|e| e
            .message
            .contains("SCALE panel: facet variables require Discrete or Binned scales")));
    }

    #[test]
    fn test_validate_scale_rejects_bad_explicit_transform() {
        let validated = validate(
            "SELECT 1 AS x, 2 AS y VISUALISE x AS x, y AS y \
             DRAW point SCALE DISCRETE x VIA log",
        );
        assert!(!validated.valid());
        assert!(validated.errors().iter().any(|e| e
            .message
            .contains("SCALE x: discrete scale transform should be")));
    }

    #[test]
    fn test_validate_scale_rejects_bad_explicit_properties() {
        // expand is position-only; `oob` is not a discrete-scale property.
        let validated = validate(
            "SELECT 1 AS x, 2 AS y, 'a' AS g VISUALISE x AS x, y AS y, g AS fill \
             DRAW point SCALE CONTINUOUS fill SETTING expand => 0.1",
        );
        assert!(!validated.valid());
        assert!(validated.errors().iter().any(|e| e
            .message
            .contains("SCALE fill: expand is only valid for position aesthetics")));

        let validated = validate(
            "SELECT 1 AS x, 2 AS y VISUALISE x AS x, y AS y \
             DRAW point SCALE DISCRETE x SETTING oob => 'drop'",
        );
        assert!(!validated.valid());
        assert!(validated.errors().iter().any(|e| e
            .message
            .contains("SCALE x: discrete scale property should be")));
    }

    #[test]
    fn test_validate_scale_accepts_valid_explicit_type() {
        let validated = validate(
            "SELECT 1 AS x, 2 AS y VISUALISE x AS x, y AS y \
             DRAW point SCALE CONTINUOUS x VIA log SETTING breaks => 5",
        );
        assert!(validated.valid(), "{:?}", validated.errors());
    }

    #[test]
    fn test_validate_facet_accepts_valid_settings() {
        let validated = validate(
            "SELECT 1 AS x, 2 AS y, 'a' AS g VISUALISE x AS x, y AS y DRAW point \
             FACET g SETTING ncol => 2, free => 'x'",
        );
        assert!(
            validated.valid(),
            "valid FACET settings should validate: {:?}",
            validated.errors()
        );
    }

    #[test]
    fn test_validate_valid_query() {
        let validated =
            validate("SELECT 1 as x, 2 as y VISUALISE DRAW point MAPPING x AS x, y AS y");
        assert!(
            validated.valid(),
            "Expected valid query: {:?}",
            validated.errors()
        );
        assert!(validated.errors().is_empty());
    }

    #[test]
    fn test_validate_missing_required_aesthetic() {
        // Line requires both x and y; mapping only x is invalid. The message
        // names the user-facing aesthetic, not the internal pos2.
        let validated = validate("SELECT 1 as x, 2 as y VISUALISE DRAW line MAPPING x AS x");
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
        assert!(validated.errors()[0].message.contains("y"));
        assert!(!validated.errors()[0].message.contains("pos2"));
    }

    #[test]
    fn test_validate_unsupported_aesthetic_shows_user_facing_name() {
        // Point doesn't support xmin; the message names it, not pos1min.
        let validated = validate(
            "SELECT * FROM test_data VISUALISE DRAW point MAPPING a AS x, b AS y, c AS xmin",
        );
        assert!(!validated.valid());
        let message = &validated.errors()[0].message;
        assert!(message.contains("`xmin`"), "got: {}", message);
        assert!(!message.contains("pos1min"), "got: {}", message);
    }

    #[test]
    fn test_validate_syntax_error() {
        let validated = validate("SELECT 1 VISUALISE DRAW invalidgeom");
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
    }

    #[test]
    fn test_validate_sql_only() {
        let query = "SELECT 1 as x, 2 as y";
        let validated = validate(query);

        // SQL-only queries should be valid (just syntax check)
        assert!(validated.valid());
        assert!(validated.errors().is_empty());
    }

    #[test]
    fn test_validate_color_aesthetic_on_line() {
        // color should be valid on line geom (has stroke)
        let validated = validate(
            "SELECT 1 as x, 2 as y VISUALISE DRAW line MAPPING x AS x, y AS y, region AS color",
        );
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
        );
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
            let validated = validate(query);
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
        );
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
            validate("SELECT 1 as x, 2 as y VISUALISE x AS x, y AS y, region AS color DRAW line");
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
        let validated = validate(query);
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
        let validated = validate(query);
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
        assert!(validated.errors()[0].message.contains("VISUALISE"));
    }

    #[test]
    fn test_validate_lowercase_visualise_keyword_with_expression() {
        let query = "SELECT a, b FROM t visualise cast(a as varchar) as x, b as y draw point";
        let validated = validate(query);
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
    }

    #[test]
    fn test_validate_us_visualize_spelling_with_expression() {
        let query = "SELECT a, b FROM t VISUALIZE CAST(a AS VARCHAR) AS x, b AS y DRAW point";
        let validated = validate(query);
        assert!(!validated.valid());
        assert!(!validated.errors().is_empty());
    }

    #[test]
    fn test_validate_sql_side_error_does_not_blame_visualise() {
        // When the parse error is in the SQL portion but the VISUALISE clause
        // is fully recovered, we must not emit the "VISUALISE clause was not
        // recognized" message — the VISUALISE clause is fine.
        let query = "SELECT @@@ FROM t VISUALISE a AS x, b AS y DRAW point";
        let validated = validate(query);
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
        let validated = validate("SELECT 'VISUALISE' AS s");
        assert!(
            validated.valid(),
            "string literal containing VISUALISE should be valid: {:?}",
            validated.errors()
        );
        assert!(!validated.tree.as_ref().is_some_and(SourceTree::has_spec));
    }

    #[test]
    fn test_validate_visualise_in_comment_is_valid() {
        // VISUALISE inside a comment must NOT trigger the new error.
        let validated = validate("SELECT 1 AS x -- VISUALISE here\n");
        assert!(
            validated.valid(),
            "comment containing VISUALISE should be valid: {:?}",
            validated.errors()
        );
        assert!(!validated.tree.as_ref().is_some_and(SourceTree::has_spec));
    }

    #[test]
    #[cfg(feature = "spatial")]
    fn test_validate_spatial_geometry_mapping_optional() {
        // The spatial geom auto-detects its geometry column from the result
        // schema at execution time, so schema-less validation must not
        // require an explicit `geometry` mapping.
        let query = "SELECT name, geom, gdp FROM world VISUALISE DRAW spatial MAPPING gdp AS fill";
        let validated = validate(query);
        assert!(
            validated.valid(),
            "spatial layer without explicit geometry mapping should be valid: {:?}",
            validated.errors()
        );

        // An explicit geometry mapping remains valid too.
        let query = "SELECT name, geom, gdp FROM world VISUALISE DRAW spatial MAPPING geom AS geometry, gdp AS fill";
        let validated = validate(query);
        assert!(
            validated.valid(),
            "spatial layer with explicit geometry mapping should be valid: {:?}",
            validated.errors()
        );
    }

    #[test]
    fn test_validate_globals_not_inherited_when_geom_does_not_support_them() {
        // `line` has no fill aesthetic, so it doesn't inherit the global
        // fill mapping — matching execution's filtered merge.
        let validated =
            validate("SELECT * FROM t VISUALISE x, y, region AS fill DRAW point DRAW line");
        assert!(
            validated.valid(),
            "expected valid, got: {:?}",
            validated.errors()
        );

        // An explicit unsupported mapping still errors.
        let validated = validate("SELECT * FROM t VISUALISE x, y DRAW line MAPPING region AS fill");
        assert!(validated
            .errors()
            .iter()
            .any(|e| e.message.contains("does not support")));
    }

    #[test]
    fn test_validate_missing_required_aesthetic_uses_user_facing_name() {
        // Internal names (pos1/pos2) must not leak into the message.
        let validated = validate("SELECT * FROM t VISUALISE DRAW smooth");
        assert!(validated.errors().iter().any(|e| {
            e.message.contains("requires the aesthetic")
                && e.message.contains("x")
                && !e.message.contains("pos1")
                && !e.message.contains("pos2")
        }));
    }

    #[test]
    fn test_validate_null_sentinel_counts_as_absent() {
        // `null AS y` removes the inherited global y, so the layer is missing
        // a required aesthetic — validation must say so, not count the
        // sentinel as a mapping.
        let query =
            "SELECT * FROM t VISUALISE a AS x, b AS y DRAW ribbon MAPPING null AS y, null AS xmin";
        let validated = validate(query);
        assert!(
            validated
                .errors()
                .iter()
                .any(|e| e.message.contains("requires the aesthetic") && e.message.contains("ymin")),
            "expected a missing-ymin error, got: {:?}",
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
        let validated = validate(choropleth);
        assert!(
            validated.valid(),
            "choropleth should be valid: {:?}",
            validated.errors()
        );

        // Point map: null-sentinel fill, layer-level FROM, named projection.
        let point_map = "SELECT city, lon, lat, passengers FROM airports VISUALISE DRAW spatial MAPPING null AS fill FROM ggsql:world DRAW point MAPPING lon, lat, passengers AS size PROJECT TO natural";
        let validated = validate(point_map);
        assert!(
            validated.valid(),
            "point map should be valid: {:?}",
            validated.errors()
        );

        // Orthographic globe with an explicit origin.
        let globe = "SELECT longitude, latitude, mag FROM quakes VISUALISE DRAW spatial MAPPING null AS fill FROM ggsql:world DRAW point MAPPING longitude AS lon, latitude AS lat, mag AS size PROJECT TO orthographic SETTING origin => (-165, 25)";
        let validated = validate(globe);
        assert!(
            validated.valid(),
            "orthographic globe should be valid: {:?}",
            validated.errors()
        );
    }
}
