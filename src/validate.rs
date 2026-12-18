//! Query validation without SQL execution.
//!
//! This module provides query syntax and semantic validation without executing
//! any SQL. Use this for IDE integration, syntax checking, and query inspection.

use crate::parser::{self, SourceTree};
use crate::{GgsqlError, Plot, Result, Spec, Table};

// ============================================================================
// Core Types
// ============================================================================

/// Result of `validate()` — query inspection and validation without SQL execution.
#[derive(Debug)]
pub struct ResolvedQuery {
    /// How far resolution got.
    pub outcome: QueryOutcome,
    /// The diagnostics gathered during resolution.
    pub diagnostics: Diagnostics,
}

/// The resolution artifacts. Only the two reachable states are represented:
/// nothing but diagnostics on failure, tree and specs on success. To inspect
/// partial progress (a tree whose specs failed to build), compose the step
/// functions (`resolve_query`, `resolve_specs`) instead.
#[derive(Debug)]
pub enum QueryOutcome {
    /// Parsing or AST construction failed; the diagnostics carry the reason.
    Failed,
    /// Tree and specs both built. `specs` is empty for a SQL-only query.
    Resolved { tree: SourceTree, specs: Vec<Spec> },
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

    /// Error out on the diagnostics, then hand over the specs — with the
    /// tree alongside, which execution still needs for the SQL text.
    pub(crate) fn into_specs(self) -> Result<(SourceTree, Vec<Spec>)> {
        self.diagnostics.check()?;
        match self.outcome {
            QueryOutcome::Resolved { tree, specs } => Ok((tree, specs)),
            // `Failed` only accompanies a diagnostics error, which check()
            // returned.
            QueryOutcome::Failed => unreachable!("diagnostics checked"),
        }
    }
}

/// Errors and warnings produced by a resolution or validation step.
#[derive(Debug)]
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
    pub fn check(&self) -> Result<()> {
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
/// The tree is returned even when it contains errors, for callers inspecting
/// how far parsing got (`validate()` discards it into `QueryOutcome::Failed`).
/// `None` is returned only when the tree cannot be built at all.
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

    // `extract_sql` synthesizes "SELECT * FROM <source>" for a `VISUALISE
    // FROM`, so an empty SQL part means no global data.
    let has_global_data = !source_tree
        .extract_sql()
        .unwrap_or_default()
        .trim()
        .is_empty();

    // No layer sourced: report once, pointing at the global fix. Some layers
    // sourced: report the unsourced layers individually.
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

    // Layers, facet, scales.
    for message in plot.validate() {
        diagnostics.push_error(message, None);
    }

    diagnostics
}

/// Validation step 3b: semantic checks for a table spec.
pub fn validate_table(source_tree: &SourceTree, table: &Table) -> Diagnostics {
    let mut diagnostics = Diagnostics::new();

    // `extract_sql` synthesizes "SELECT * FROM <source>" for a `TABULATE
    // FROM`, so the SQL part is empty only with neither a FROM nor preceding
    // SQL.
    let sql_part = source_tree.extract_sql().unwrap_or_default();
    if sql_part.trim().is_empty() {
        diagnostics.push_error(
            "TABULATE has no data source: add a FROM, or a SQL query before it".to_string(),
            None,
        );
    }

    // Settings, spanner ids, boundaries, operations.
    for message in table.validate() {
        diagnostics.push_error(message, None);
    }

    diagnostics
}

/// Validate query syntax and semantics without executing SQL.
pub fn validate(query: &str) -> ResolvedQuery {
    let (tree, mut diagnostics) = resolve_query(query);

    // Parse diagnostics are fatal for the remaining steps, and resolve_query
    // with no errors always yields a tree.
    let Some(source_tree) = tree.filter(|_| diagnostics.valid()) else {
        return ResolvedQuery {
            outcome: QueryOutcome::Failed,
            diagnostics,
        };
    };

    // A SQL-only query yields an empty vec; the semantic checks below find
    // nothing to check.
    let (specs, spec_diagnostics) = resolve_specs(&source_tree);
    diagnostics.extend(spec_diagnostics);
    let Some(specs) = specs else {
        return ResolvedQuery {
            outcome: QueryOutcome::Failed,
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
        outcome: QueryOutcome::Resolved {
            tree: source_tree,
            specs,
        },
        diagnostics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tree of a successfully resolved query.
    fn tree(validated: &ResolvedQuery) -> &SourceTree {
        match &validated.outcome {
            QueryOutcome::Resolved { tree, .. } => tree,
            QueryOutcome::Failed => panic!("expected Resolved, got Failed"),
        }
    }

    #[test]
    fn test_validate_with_visual() {
        let validated =
            validate("SELECT 1 as x, 2 as y VISUALISE DRAW point MAPPING x AS x, y AS y");
        assert!(tree(&validated).has_spec());
        assert!(validated.valid());
    }

    #[test]
    fn test_validate_without_visual() {
        let validated = validate("SELECT 1 as x, 2 as y");
        assert!(!tree(&validated).has_spec());
        assert!(validated.valid());
    }

    #[test]
    fn test_validate_rejects_invalid_temporal_interval_breaks() {
        let validated = validate(
            "SELECT Date, Temp FROM airquality VISUALISE Date AS x, Temp AS y DRAW line SCALE x SETTING breaks => '2 moths'",
        );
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
        );
        assert!(validated.valid(), "{:?}", validated.errors());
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
    fn test_validate_tabulate_from_is_valid() {
        // A TABULATE FROM has a data source (extract_sql injects
        // "SELECT * FROM <source>" the same way it does for VISUALISE FROM),
        // so it's recognized as having a Spec and reported valid.
        let validated = validate("TABULATE * FROM sales");
        assert!(tree(&validated).has_spec());
        assert!(validated.valid());
        assert!(validated.errors().is_empty());
    }

    #[test]
    fn test_validate_bare_visualise_layer_has_no_data_source() {
        // No layer sourced anywhere: one error, pointing at the global fix.
        let validated = validate("VISUALISE x AS x, y AS y DRAW point");
        assert!(!validated.valid());
        assert!(validated.errors()[0]
            .message
            .contains("no data source: add a SQL query before VISUALISE"));
    }

    #[test]
    fn test_validate_multi_layer_without_any_source_reports_once() {
        // Still one global error, not one per layer.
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
        // Some layers sourced: the error names the unsourced ones.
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
            .any(|e| e.message.contains("requires exactly one of")));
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
            .any(|e| e.message.contains("requires exactly one of")));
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
        assert!(tree(&validated).has_spec());
        assert!(!validated.valid());
        assert!(validated.errors()[0].message.contains("no data source"));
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
        assert!(!tree(&validated).has_spec());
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
        assert!(!tree(&validated).has_spec());
    }
}
