use crate::util::or_list;
use tree_sitter::{Language, Node, Tree};

#[derive(Debug, Clone)]
pub struct ParseDiagnostic {
    pub message: String,
    pub line: usize,
    pub column: usize,
    pub text: Option<String>,
}

pub fn collect_diagnostics(tree: &Tree, source: &str, language: &Language) -> Vec<ParseDiagnostic> {
    let mut diagnostics = Vec::new();
    let mut cursor = tree.walk();
    collect_errors_recursive(&mut cursor, source, language, &mut diagnostics);
    diagnostics
}

fn collect_errors_recursive(
    cursor: &mut tree_sitter::TreeCursor,
    source: &str,
    language: &Language,
    diagnostics: &mut Vec<ParseDiagnostic>,
) {
    let node = cursor.node();

    if node.is_missing() {
        if let Some(diag) = diagnose_missing(node, language) {
            diagnostics.push(diag);
        }
        return;
    }

    if node.is_error() {
        if let Some(diag) = diagnose_error(node, source, language) {
            diagnostics.push(diag);
            return;
        }
        // diagnose_error returned None — recurse into children to find nested
        // MISSING nodes (e.g. `LABEL title =>` has a MISSING string child).
    }

    if node.has_error() && cursor.goto_first_child() {
        loop {
            collect_errors_recursive(cursor, source, language, diagnostics);
            if !cursor.goto_next_sibling() {
                break;
            }
        }
        cursor.goto_parent();
    }
}

fn diagnose_error(node: Node, source: &str, language: &Language) -> Option<ParseDiagnostic> {
    let pos = node.start_position();
    let error_text = extract_text(node, source);

    if let Some(msg) = incomplete_clause_message(&error_text, node, source) {
        return Some(ParseDiagnostic {
            message: msg,
            line: pos.row,
            column: pos.column,
            text: Some(error_text),
        });
    }

    let state = find_state_before(node, language)?;
    let expected = collect_expected_symbols(language, state);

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

    let expected = collect_expected_symbols(language, node.parse_state());

    let kind_display = friendly_kind(node.kind());
    let message = if !expected.is_empty() {
        format!("Missing {} (expected {})", kind_display, or_list(&expected))
    } else {
        format!("Missing {}", kind_display)
    };

    Some(ParseDiagnostic {
        message,
        line: pos.row,
        column: pos.column,
        text: None,
    })
}

// Walk backwards through siblings to find the parse state just before the error.
// When the immediate predecessor has an unusable state (e.g. a visualise_statement
// that completed via error recovery with state 65535), we continue further back
// and "replay" the intermediate nodes through Language::next_state to compute
// what state the parser would have been in.
fn find_state_before(error_node: Node, language: &Language) -> Option<u16> {
    let mut siblings = Vec::new();
    let mut prev = error_node.prev_sibling();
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

    error_node.parent().map(|p| p.parse_state())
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
        let name = lookahead.current_symbol_name();
        if let Some(friendly) = friendly_name(name) {
            if seen.insert(friendly.to_string()) {
                names.push(friendly.to_string());
            }
        }
    }

    names.truncate(6);
    names
}

fn friendly_name(symbol_name: &str) -> Option<&'static str> {
    match symbol_name {
        "draw_clause" | "draw_clause_token1" => Some("DRAW"),
        "place_clause" | "place_clause_token1" => Some("PLACE"),
        "scale_clause" | "scale_clause_token1" => Some("SCALE"),
        "facet_clause" | "facet_clause_token1" => Some("FACET"),
        "project_clause" | "project_clause_token1" => Some("PROJECT"),
        "label_clause" | "label_clause_token1" => Some("LABEL"),

        "mapping_clause" | "mapping_clause_token1" => Some("MAPPING"),
        "remapping_clause" | "remapping_clause_token1" => Some("REMAPPING"),
        "setting_clause" | "setting_clause_token1" => Some("SETTING"),
        "filter_clause" | "filter_clause_token1" => Some("FILTER"),
        "partition_clause" | "partition_clause_token1" => Some("PARTITION BY"),
        "order_clause" | "order_clause_token1" => Some("ORDER BY"),

        "scale_from_clause" | "scale_from_clause_token1" => Some("FROM"),
        "scale_to_clause" | "scale_to_clause_token1" => Some("TO"),
        "scale_via_clause" | "scale_via_clause_token1" => Some("VIA"),
        "scale_renaming_clause" | "scale_renaming_clause_token1" => Some("RENAMING"),

        "geom_type" => Some("a geom type (point, line, bar, ...)"),

        "mapping_element" | "mapping_list" | "global_mapping" => Some("a column mapping"),
        "aesthetic_name" => Some("an aesthetic name (x, y, color, ...)"),

        "identifier" | "bare_identifier" | "quoted_identifier" => Some("an identifier"),
        "string" => Some("a string"),
        "number" => Some("a number"),

        "visualise_statement" | "visualise_keyword" => None,

        "select_statement" => Some("SELECT"),
        "from_clause" | "from_clause_token1" | "from_statement" => Some("FROM"),

        "facet_vars" => Some("facet variables"),
        "facet_by" => Some("BY"),

        "project_type" => Some("a coordinate type (cartesian, polar, ...)"),
        "project_aesthetics" => Some("aesthetic names"),

        _ if symbol_name.starts_with('_') => None,
        "viz_clause" | "sql_portion" | "sql_statement" | "query" | "end" | "ERROR" => None,
        _ => {
            if symbol_name.starts_with('/') || symbol_name.starts_with('[') {
                return None;
            }
            if symbol_name.len() <= 2 && symbol_name.chars().all(|c| !c.is_alphanumeric()) {
                return None;
            }
            if symbol_name.contains("_token") {
                return None;
            }
            None
        }
    }
}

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

fn extract_text(node: Node, source: &str) -> String {
    let text = &source[node.start_byte()..node.end_byte()];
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
    use tree_sitter::Parser;

    fn parse(source: &str) -> (Tree, Language) {
        let language = tree_sitter_ggsql::language();
        let mut parser = Parser::new();
        parser.set_language(&language).unwrap();
        let tree = parser.parse(source, None).unwrap();
        (tree, language)
    }

    #[test]
    fn test_missing_geom_type() {
        let source = "SELECT * FROM t VISUALISE DRAW";
        let (tree, language) = parse(source);
        let diags = collect_diagnostics(&tree, source, &language);
        assert!(!diags.is_empty(), "should produce diagnostics");
        let msg = &diags[0].message;
        assert!(
            msg.contains("geom"),
            "expected message about geom type, got: {msg}"
        );
    }

    #[test]
    fn test_unexpected_token_after_draw() {
        let source = "SELECT * FROM t VISUALISE DRAW point BLARG";
        let (tree, language) = parse(source);
        let diags = collect_diagnostics(&tree, source, &language);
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
        let source = "SELECT * FROM t\nVISUALISE DRAW point BLARG";
        let (tree, language) = parse(source);
        let diags = collect_diagnostics(&tree, source, &language);
        assert!(!diags.is_empty());
        assert_eq!(diags[0].line, 1, "error should be on line 1 (0-indexed)");
    }

    #[test]
    fn test_no_diagnostics_for_valid_query() {
        let source = "SELECT * FROM t VISUALISE DRAW point MAPPING x AS x, y AS y";
        let (tree, language) = parse(source);
        let diags = collect_diagnostics(&tree, source, &language);
        assert!(diags.is_empty(), "valid query should have no diagnostics");
    }

    #[test]
    fn test_incomplete_place_clause() {
        let source = "VISUALISE PLACE";
        let (tree, language) = parse(source);
        let diags = collect_diagnostics(&tree, source, &language);
        assert!(!diags.is_empty());
        assert!(
            diags[0].message.contains("geom"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_incomplete_scale_clause() {
        let source = "VISUALISE DRAW point SCALE";
        let (tree, language) = parse(source);
        let diags = collect_diagnostics(&tree, source, &language);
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
        let source = "SELECT @@@ FROM t VISUALISE a AS x, b AS y DRAW point";
        let (tree, language) = parse(source);
        let diags = collect_diagnostics(&tree, source, &language);
        assert!(!diags.is_empty(), "should have diagnostics for SQL error");
        assert!(
            diags[0].line == 0,
            "error should be on line 0 for single-line query"
        );
    }
}
