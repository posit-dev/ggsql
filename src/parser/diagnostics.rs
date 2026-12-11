//! Diagnostics for parse errors: turn tree-sitter ERROR/MISSING nodes
//! into user-facing messages with locations.

use crate::parser::SourceTree;
use crate::util::or_list;
use tree_sitter::{Language, Node};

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
    let root = source_tree.tree.root_node();
    if !root.has_error() {
        return Vec::new();
    }
    let mut diagnostics = Vec::new();
    let mut cursor = root.walk();
    collect_recursive(&mut cursor, source_tree, &mut diagnostics);
    diagnostics
}

fn collect_recursive(
    cursor: &mut tree_sitter::TreeCursor,
    source_tree: &SourceTree,
    diagnostics: &mut Vec<ParseDiagnostic>,
) {
    let node = cursor.node();

    if node.is_missing() {
        if let Some(diag) = diagnose_missing(node, &source_tree.language) {
            diagnostics.push(diag);
        }
        return;
    }

    if node.is_error() {
        if let Some(diag) = diagnose_error(node, source_tree) {
            diagnostics.push(diag);
            return;
        }
        // diagnose_error produced nothing — recurse to find nested MISSING
        // nodes (e.g. `TITLE main =>` has a MISSING string child).
    }

    if node.has_error() && cursor.goto_first_child() {
        loop {
            collect_recursive(cursor, source_tree, diagnostics);
            if !cursor.goto_next_sibling() {
                break;
            }
        }
        cursor.goto_parent();
    }
}

fn diagnose_error(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    let pos = node.start_position();
    let language = &source_tree.language;
    let error_text = truncate_text(&source_tree.get_text(&node));

    if let Some(msg) = incomplete_clause_message(&error_text, node, &source_tree.source) {
        return Some(ParseDiagnostic {
            message: msg,
            line: pos.row,
            column: pos.column,
            text: Some(error_text),
        });
    }

    let expected = find_state_before(node, language)
        .map(|state| collect_expected_symbols(language, state))
        .unwrap_or_default();

    let message = if expected.is_empty() {
        format!("Unexpected `{}`", error_text)
    } else {
        format!("Expected {} but found `{}`", or_list(&expected), error_text)
    };

    Some(ParseDiagnostic {
        message,
        line: pos.row,
        column: pos.column,
        text: Some(error_text),
    })
}

fn diagnose_missing(node: Node, language: &Language) -> Option<ParseDiagnostic> {
    let pos = node.start_position();
    let kind_display = friendly_kind(node.kind());

    // On tree-sitter 0.26 a MISSING node's own parse_state() is 0 (the
    // initial state), so recover the state from its siblings instead; when
    // that fails, omit the parenthetical rather than list nonsense.
    let expected = find_state_before(node, language)
        .map(|state| collect_expected_symbols(language, state))
        .unwrap_or_default();

    let message = if expected.is_empty() {
        format!("Missing {}", kind_display)
    } else {
        format!("Missing {} (expected {})", kind_display, or_list(&expected))
    };

    Some(ParseDiagnostic {
        message,
        line: pos.row,
        column: pos.column,
        text: None,
    })
}

// Walk backwards through siblings to find the parse state just before the
// node. When the immediate predecessor has an unusable state (e.g. a
// statement that completed via error recovery with state 65535), continue
// further back and replay the intermediate nodes through
// Language::next_state to compute the state the parser would have been in.
fn find_state_before(node: Node, language: &Language) -> Option<u16> {
    let mut siblings = Vec::new();
    let mut prev = node.prev_sibling();
    while let Some(p) = prev {
        siblings.push(p);
        prev = p.prev_sibling();
    }

    for (idx, sib) in siblings.iter().enumerate() {
        if sib.is_error() || sib.is_missing() {
            continue;
        }

        let state = sib.next_parse_state();
        if is_useful_state(state) {
            if idx == 0 {
                return Some(state);
            }
            let mut current_state = state;
            for intermediate in siblings[..idx].iter().rev() {
                current_state = replay_node_state(language, current_state, *intermediate);
            }
            return Some(current_state);
        }
    }

    // The parent's parse_state() is the state when the enclosing construct
    // began — unless the parent is the root, whose state 0 is the initial
    // state and would list query-start tokens.
    let parent = node.parent()?;
    parent.parent()?;
    Some(parent.parse_state())
}

fn replay_node_state(language: &Language, mut state: u16, node: Node) -> u16 {
    let mut cursor = node.walk();
    replay_leaves(language, &mut state, &mut cursor);
    state
}

fn replay_leaves(language: &Language, state: &mut u16, cursor: &mut tree_sitter::TreeCursor) {
    let node = cursor.node();
    if node.child_count() == 0 && !node.is_extra() {
        *state = language.next_state(*state, node.grammar_id());
        return;
    }
    if cursor.goto_first_child() {
        loop {
            replay_leaves(language, state, cursor);
            if !cursor.goto_next_sibling() {
                break;
            }
        }
        cursor.goto_parent();
    }
}

fn is_useful_state(state: u16) -> bool {
    // 0 is the initial state; 65535 marks error recovery.
    state != 0 && state != 65535
}

fn collect_expected_symbols(language: &Language, state: u16) -> Vec<String> {
    let mut lookahead = match language.lookahead_iterator(state) {
        Some(la) => la,
        None => return Vec::new(),
    };

    let mut names = Vec::new();
    let mut seen = std::collections::HashSet::new();

    while lookahead.next().is_some() {
        if let Some(friendly) = friendly_name(lookahead.current_symbol_name()) {
            if seen.insert(friendly.to_string()) {
                names.push(friendly.to_string());
            }
        }
    }

    // Parse-table order is arbitrary; lead with clause keywords, then
    // sub-clause keywords, then phrasal entries, alphabetical within each
    // group, before truncating.
    names.sort_by(|a, b| symbol_rank(a).cmp(&symbol_rank(b)).then(a.cmp(b)));
    names.truncate(6);
    names
}

fn symbol_rank(name: &str) -> u8 {
    match name {
        "DRAW" | "PLACE" | "SCALE" | "FACET" | "PROJECT" | "TITLE" | "FORMAT" | "SUMMARISE"
        | "SPAN" | "MAPPING" | "REMAPPING" | "SETTING" | "FILTER" | "PARTITION BY" | "ORDER BY" => {
            0
        }
        "FROM" | "TO" | "VIA" | "LABEL" | "BY" | "SELECT" => 1,
        _ => 2,
    }
}

/// Map a grammar symbol to user-facing vocabulary. `None` suppresses the
/// symbol from expected lists.
fn friendly_name(symbol_name: &str) -> Option<&'static str> {
    match symbol_name {
        "draw_clause" | "draw_clause_token1" => Some("DRAW"),
        "place_clause" | "place_clause_token1" => Some("PLACE"),
        "scale_clause" | "scale_clause_token1" => Some("SCALE"),
        "facet_clause" | "facet_clause_token1" => Some("FACET"),
        "project_clause" | "project_clause_token1" => Some("PROJECT"),
        "title_clause" | "title_clause_token1" => Some("TITLE"),
        "format_clause" | "format_clause_token1" => Some("FORMAT"),
        "summarise_clause" | "summarise_clause_token1" => Some("SUMMARISE"),
        "span_clause" | "span_clause_token1" => Some("SPAN"),

        "mapping_clause" | "mapping_clause_token1" => Some("MAPPING"),
        "remapping_clause" | "remapping_clause_token1" => Some("REMAPPING"),
        "setting_clause" | "setting_clause_token1" => Some("SETTING"),
        "filter_clause" | "filter_clause_token1" => Some("FILTER"),
        "partition_clause" | "partition_clause_token1" => Some("PARTITION BY"),
        "order_clause" | "order_clause_token1" => Some("ORDER BY"),

        "label_clause" | "label_clause_token1" => Some("LABEL"),
        "scale_from_clause" | "scale_from_clause_token1" => Some("FROM"),
        "scale_to_clause" | "scale_to_clause_token1" => Some("TO"),
        "scale_via_clause" | "scale_via_clause_token1" => Some("VIA"),

        "geom_type" => Some("a geom type (point, line, bar, ...)"),

        "mapping_element" | "mapping_list" | "global_mapping" | "column_selection" => {
            Some("a column mapping")
        }
        "aesthetic_name" => Some("an aesthetic name (x, y, color, ...)"),

        "identifier" | "bare_identifier" | "quoted_identifier" => Some("an identifier"),
        "string" => Some("a string"),
        "number" => Some("a number"),

        "select_statement" => Some("SELECT"),
        "from_clause" | "from_clause_token1" | "from_statement" => Some("FROM"),

        "facet_vars" => Some("facet variables"),
        "facet_by" => Some("BY"),

        "project_type" => Some("a coordinate type (cartesian, polar, ...)"),
        "project_aesthetics" => Some("aesthetic names"),

        _ => None,
    }
}

/// Special-case messages for a bare clause keyword at end of input, where
/// the generic machinery produces noise.
fn incomplete_clause_message(error_text: &str, node: Node, source: &str) -> Option<String> {
    let upper = error_text.trim().to_uppercase();
    let remaining = source[node.start_byte()..].trim();

    match upper.as_str() {
        "DRAW" | "PLACE" if remaining.eq_ignore_ascii_case(&upper) => Some(format!(
            "{} requires a geom type (point, line, bar, area, ...)",
            upper
        )),
        "SCALE" if remaining.eq_ignore_ascii_case("scale") => {
            Some("SCALE requires an aesthetic name (x, y, color, ...)".into())
        }
        "FACET" if remaining.eq_ignore_ascii_case("facet") => {
            Some("FACET requires variable names".into())
        }
        "PROJECT" if remaining.eq_ignore_ascii_case("project") => {
            Some("PROJECT requires TO followed by a coordinate type (cartesian, polar)".into())
        }
        "TITLE" if remaining.eq_ignore_ascii_case("title") => {
            Some("TITLE requires assignments (main => '...')".into())
        }
        "FORMAT" if remaining.eq_ignore_ascii_case("format") => {
            Some("FORMAT may take a target (e.g. BODY) and requires column names".into())
        }
        "SUMMARISE" if remaining.eq_ignore_ascii_case("summarise") => Some(
            "SUMMARISE requires an operation (e.g. mean) followed by OF and column names".into(),
        ),
        "SPAN" if remaining.eq_ignore_ascii_case("span") => {
            Some("SPAN requires a spanner name".into())
        }
        _ => None,
    }
}

fn friendly_kind(kind: &str) -> String {
    match kind {
        "geom_type" => "geom type after DRAW (expected point, line, bar, ...)".into(),
        "draw_clause" => "DRAW clause".into(),
        "visualise_statement" => "VISUALISE clause".into(),
        "visualise_keyword" => "VISUALISE keyword".into(),
        "aesthetic_name" => "aesthetic name (x, y, color, ...)".into(),
        "identifier" | "bare_identifier" | "quoted_identifier" => "identifier".into(),
        "mapping_element" => "column mapping".into(),
        "scale_type_identifier" => "scale type".into(),
        "project_type" => "coordinate type".into(),
        _ => kind.replace('_', " "),
    }
}

fn truncate_text(text: &str) -> String {
    if text.len() > 60 {
        let mut end = 57;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &text[..end])
    } else {
        text.to_string()
    }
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
    fn test_incomplete_format_clause() {
        let diags = collect_diagnostics("TABULATE * FROM t FORMAT");
        assert!(!diags.is_empty());
        assert!(
            diags[0].message.contains("column names"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_incomplete_summarise_clause() {
        let diags = collect_diagnostics("TABULATE * FROM t SUMMARISE");
        assert!(!diags.is_empty());
        assert!(
            diags[0].message.contains("operation"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_incomplete_span_clause() {
        let diags = collect_diagnostics("TABULATE * FROM t SPAN");
        assert!(!diags.is_empty());
        assert!(
            diags[0].message.contains("spanner name"),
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
