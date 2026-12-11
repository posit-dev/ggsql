//! Diagnostics for parse errors: turn tree-sitter ERROR/MISSING nodes
//! into user-facing messages with locations.

use crate::parser::SourceTree;

/// A single parse diagnostic: a message, its 0-based position, and the
/// offending source text (when the error spans actual text — a MISSING
/// node has none).
#[derive(Debug, Clone)]
pub struct ParseDiagnostic {
    pub message: String,
    pub line: usize,
    pub column: usize,
    pub text: Option<String>,
}

/// Collect diagnostics for all parse errors in the tree, in source order.
pub fn collect(source_tree: &SourceTree) -> Vec<ParseDiagnostic> {
    let _ = source_tree;
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_diagnostics(source: &str) -> Vec<ParseDiagnostic> {
        let tree = SourceTree::new(source).unwrap();
        collect(&tree)
    }

    #[test]
    fn test_missing_geom_type() {
        let diags = collect_diagnostics("SELECT * FROM t VISUALISE DRAW");
        assert!(!diags.is_empty(), "should produce diagnostics");
        let msg = &diags[0].message;
        assert!(
            msg.contains("geom"),
            "expected message about geom type, got: {msg}"
        );
    }

    #[test]
    fn test_unexpected_token_after_draw() {
        let diags = collect_diagnostics("SELECT * FROM t VISUALISE DRAW point BLARG");
        assert!(!diags.is_empty(), "should produce diagnostics");
        let msg = &diags[0].message;
        assert!(
            msg.contains("BLARG"),
            "should mention the unexpected token, got: {msg}"
        );
        assert!(
            msg.contains("Expected"),
            "should list expected tokens, got: {msg}"
        );
    }

    #[test]
    fn test_diagnostics_have_location() {
        let diags = collect_diagnostics("SELECT * FROM t\nVISUALISE DRAW point BLARG");
        assert!(!diags.is_empty());
        assert_eq!(diags[0].line, 1, "error should be on line 1 (0-indexed)");
    }

    #[test]
    fn test_no_diagnostics_for_valid_query() {
        let diags =
            collect_diagnostics("SELECT * FROM t VISUALISE DRAW point MAPPING x AS x, y AS y");
        assert!(diags.is_empty(), "valid query should have no diagnostics");
    }

    #[test]
    fn test_incomplete_place_clause() {
        let diags = collect_diagnostics("VISUALISE PLACE");
        assert!(!diags.is_empty());
        assert!(
            diags[0].message.contains("geom"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_incomplete_scale_clause() {
        let diags = collect_diagnostics("VISUALISE DRAW point SCALE");
        assert!(!diags.is_empty());
        // SCALE without an aesthetic name produces a MISSING identifier node
        assert!(
            diags[0].message.contains("Missing identifier"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_sql_side_error() {
        let diags = collect_diagnostics("SELECT @@@ FROM t VISUALISE a AS x, b AS y DRAW point");
        assert!(!diags.is_empty(), "should have diagnostics for SQL error");
        assert!(
            diags[0].line == 0,
            "error should be on line 0 for single-line query"
        );
    }
}
