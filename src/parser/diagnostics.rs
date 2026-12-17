//! Diagnostics for parse errors: turn tree-sitter ERROR/MISSING nodes
//! into user-facing messages with locations.

use crate::parser::SourceTree;
use crate::util::or_list;
use tree_sitter::{Language, Node};

/// A single parse diagnostic: a message, its 0-based position, and the
/// offending source text (when the error spans actual text — a MISSING
/// node has none). The position is where the parser detected the break,
/// which for missing text is the gap's end, not necessarily the mistake.
#[derive(Debug, Clone)]
pub struct ParseDiagnostic {
    pub message: String,
    pub line: usize,
    pub column: usize,
    pub text: Option<String>,
}

/// Collect diagnostics for parse errors in the spec (VISUALISE/TABULATE)
/// side of the tree, in source order.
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

    // The SQL portion is the reader's domain: the grammar models only a
    // subset of any dialect, so errors there surface at execution.
    if node.kind() == "sql_portion" {
        return;
    }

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
        // nodes if diagnose_error produced nothing.
    }

    if let Some(diag) = diagnose_empty_value(node, source_tree) {
        diagnostics.push(diag);
        return;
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

// The probes below run in precedence order: a probe must decline any
// ERROR a later probe would report better, so adding one means checking
// what it might steal from the probes after it.
fn diagnose_error(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    let pos = node.start_position();
    let language = &source_tree.language;
    let node_text = source_tree.get_text(&node);
    let error_text = truncate_text(&node_text);

    if let Some(diag) = diagnose_from_source(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_missing_arrow(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_malformed_label(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_facet_variables(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_reanchored_value(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_dangling_scale_keyword(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_expression_as_column_name(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_cross_statement_clause(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_incomplete_clause(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_dangling_as(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_missing_comma(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_summarise_scope_typo(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_format_target_typo(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_misspelled_value(node, source_tree) {
        return Some(diag);
    }

    if let Some(diag) = diagnose_clause_keyword_debris(node, source_tree) {
        return Some(diag);
    }

    let exclude = family_exclusions(node).unwrap_or(&[]);
    let state = find_state_before(node, language);
    let mut expected = state
        .map(|state| collect_expected_symbols(language, state, exclude))
        .unwrap_or_default();
    let mut found = truncate_text(trim_absorbed_keywords(node, &node_text));
    let mut column = pos.column;

    // A state that expects only punctuation lists nothing; when the error
    // text begins with an accepted token, look one token past it — the real
    // mistake is what follows (`[0, foo]` in a numeric SCALE FROM array).
    if expected.is_empty() {
        if let Some((rest, offset, syms)) =
            state.and_then(|s| look_past_accepted_token(language, s, &error_text, exclude))
        {
            expected = syms;
            found = rest;
            column += offset;
        }
    }

    let message = if expected.is_empty() {
        format!("Unexpected `{}`", error_text)
    } else {
        format!("Expected {} but found `{}`", or_list(&expected), found)
    };

    Some(ParseDiagnostic {
        message,
        line: pos.row,
        column,
        text: Some(found),
    })
}

// Clause keywords are anonymous tokens: when recovery absorbs one into an
// ERROR's tail (`foo FROM`, when only `foo` is junk), it leaves no node.
// When everything after the last named child is such keywords, report the
// children's span instead.
fn trim_absorbed_keywords<'a>(node: Node, text: &'a str) -> &'a str {
    const TAIL_KEYWORDS: &[&str] = &[
        "FROM",
        "TO",
        "VIA",
        "TYPE",
        "LABEL",
        "SETTING",
        "MAPPING",
        "REMAPPING",
    ];
    let mut cursor = node.walk();
    let Some(last) = node.named_children(&mut cursor).last() else {
        return text;
    };
    let body_end = last.end_byte() - node.start_byte();
    let tail = text[body_end..].trim();
    if !tail.is_empty()
        && tail
            .split_whitespace()
            .all(|w| TAIL_KEYWORDS.iter().any(|k| w.eq_ignore_ascii_case(k)))
    {
        text[..body_end].trim_end()
    } else {
        text
    }
}

// When a parse state expects only anonymous tokens (punctuation, filtered
// out of the expected list) and the error text starts with one of them,
// advance the state by that token and return the rest of the text, its byte
// offset, and the symbols the successor state expects. Longest token match
// wins; comment openers are skipped.
fn look_past_accepted_token(
    language: &Language,
    state: u16,
    text: &str,
    exclude: &[&str],
) -> Option<(String, usize, Vec<String>)> {
    // next_state is only safe for symbols valid in this state, so iterate
    // the state's lookahead set rather than the whole symbol space.
    let mut lookahead = language.lookahead_iterator(state)?;
    let mut best: Option<(usize, u16)> = None;
    while lookahead.next().is_some() {
        let sym = lookahead.current_symbol();
        if language.node_kind_is_named(sym) {
            continue;
        }
        let kind = lookahead.current_symbol_name();
        if kind.starts_with('/') || kind.starts_with('-') || !text.starts_with(kind) {
            continue;
        }
        let next = language.next_state(state, sym);
        if !is_useful_state(next) {
            continue;
        }
        if best.is_none_or(|(len, _)| kind.len() > len) {
            best = Some((kind.len(), next));
        }
    }
    let (len, next) = best?;
    let rest = text[len..].trim_start();
    let offset = text.len() - rest.len();
    let expected = collect_expected_symbols(language, next, exclude);
    (!expected.is_empty() && !rest.is_empty()).then(|| (rest.to_string(), offset, expected))
}

// A malformed LABEL assignment (`SCALE x LABEL 'a' 'b'`, an unquoted name, …)
// breaks out of its clause in one of four shapes: the ERROR stays inside
// the SCALE/FORMAT/LABEL clause, led by the LABEL keyword (anonymous, so
// absent from the tree itself); it is ejected to statement level right after
// a clause that takes LABEL; a later assignment in the list breaks and the
// comma-led tail is ejected after a surviving label clause; or a NULL label
// name ejects the whole query into a root ERROR.
fn diagnose_malformed_label(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    let text = source_tree.get_text(&node);
    let trimmed = text.trim_start();
    let leads_label = find_keyword(trimmed, &["LABEL"]).is_some_and(|(_, off)| off == 0);

    // Root ejection (`SCALE x LABEL NULL 'none'`): the label name vanished
    // from the tree; a stranded aesthetic_name (the scale's target) and the
    // value string remain with no clause wrapper. The child pattern, not
    // the keyword, is the anchor — a SQL alias can put `label` in the text.
    if node.parent().is_none() {
        let mut cursor = node.walk();
        let children: Vec<Node> = node.named_children(&mut cursor).collect();
        let aesthetic = children.iter().position(|c| c.kind() == "aesthetic_name")?;
        let value = children.iter().rposition(|c| c.kind() == "string")?;
        if aesthetic > value {
            return None;
        }
        let (kw, offset) = find_keyword(&text, &["LABEL"])?;
        let after = text[offset + kw.len()..].trim_start();
        if after.contains("=>") {
            return None;
        }
        let byte = node.start_byte() + offset;
        let (line, column) = position_at(&source_tree.source, byte);
        return Some(ParseDiagnostic {
            message: "Malformed LABEL assignment (expected `LABEL 'name' => 'value'`)".to_string(),
            line,
            column,
            text: Some(truncate_text(after)),
        });
    }

    let genuine = match node.parent()?.kind() {
        // An ERROR inside a label clause is by definition a broken assignment.
        "label_clause" => true,
        "scale_clause" | "format_clause" => leads_label,
        "query" => {
            let last_inner = ejected_tail_clause(node, &["scale_clause", "format_clause"])?;
            // A keyword-led ERROR after the clause, or a comma-led tail when
            // the clause ended inside a label subclause.
            let mut cursor = last_inner.walk();
            let ends_in_label = last_inner
                .named_children(&mut cursor)
                .last()
                .is_some_and(|c| c.kind() == "label_clause");
            leads_label || (ends_in_label && trimmed.starts_with(','))
        }
        _ => false,
    };
    genuine.then(|| label_diagnostic(node, &text))
}

// Broken variable lists in FACET (`FACET a BY b`): BY out of place or left
// dangling. A misplaced BY parses as a column name and the real variables
// break around it; a dangling BY ejects to statement level. The keyword is
// anonymous in error trees, so both checks read the source text.
fn diagnose_facet_variables(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    let (clause, ejected) = match node.parent()?.kind() {
        "facet_clause" => (node.parent()?, false),
        "column_list" => {
            let grandparent = node.parent()?.parent()?;
            (
                (grandparent.kind() == "facet_clause").then_some(grandparent)?,
                false,
            )
        }
        // Whole-tail ejection: the clause itself stays clean and whatever
        // followed it lands at statement level.
        "query" => (ejected_tail_clause(node, &["facet_clause"])?, true),
        _ => return None,
    };

    let (message, byte, text) = if ejected
        && source_tree
            .get_text(&node)
            .trim()
            .eq_ignore_ascii_case("BY")
    {
        // `FACET a BY` — the ejected tail is the keyword itself.
        (
            "`BY` must be followed by a facet variable (`FACET a BY b`)".to_string(),
            node.start_byte(),
            None,
        )
    } else {
        // A word BY in a clause with no facet_by node is out of place —
        // either leading the list (`FACET BY a`) or comma'd into it
        // (`FACET a, BY b`).
        let mut cursor = clause.walk();
        let has_facet_by = clause
            .named_children(&mut cursor)
            .any(|c| c.kind() == "facet_by");
        let clause_text = source_tree.get_text(&clause);
        let misplaced = if has_facet_by {
            None
        } else {
            find_keyword(&clause_text, &["BY"])
        };
        if let Some((_, offset)) = misplaced {
            (
                "`BY` comes between the two FACET variable lists (`FACET a BY b`)".to_string(),
                clause.start_byte() + offset,
                None,
            )
        } else if ejected {
            // Junk after a complete facet clause (`FACET WRAP foo 1`, where
            // WRAP parsed as the single variable). One comma can repair a
            // bare `FACET a b`; that diagnostic wins.
            if diagnose_missing_comma(node, source_tree).is_some() {
                return None;
            }
            let found = truncate_text(&source_tree.get_text(&node));
            (
                format!(
                    "FACET variables must be column names, separated by commas (found `{found}`)"
                ),
                node.start_byte(),
                Some(found),
            )
        } else {
            return None;
        }
    };

    let (line, column) = position_at(&source_tree.source, byte);
    Some(ParseDiagnostic {
        message,
        line,
        column,
        text,
    })
}

// Recovery can re-anchor a single-value clause on the wrong token: in
// `DRAW point foo bar` it keeps `bar` as the geom and ejects `point foo`;
// in `PROJECT TO foo bar` it keeps `bar` as the target and ejects `foo`.
// The clause then holds an ERROR followed by the re-anchored value node.
// The combination is invalid whichever token was intended, so name the
// whole span rather than guess.
fn diagnose_reanchored_value(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    // Fire only when the junk leads with a value valid for the clause —
    // otherwise the generic "Expected a geom type" is already accurate
    // (`DRAW foo point`).
    let leads_with_geom = |text: &str| {
        let first = text
            .trim_start_matches(|c: char| c == ',' || c.is_whitespace())
            .split_whitespace()
            .next();
        first.is_some_and(|w| crate::parser::builder::parse_geom_type(w.trim_matches(',')).is_ok())
    };
    let (clause_keyword, what, span_start, span_end) = match node.parent()?.kind() {
        kind @ ("draw_clause" | "project_clause") => {
            let next = node.next_named_sibling()?;
            let (kw, what) = match (kind, next.kind()) {
                ("draw_clause", "geom_type") => ("DRAW", "a single geom type"),
                ("project_clause", "project_type") => ("PROJECT", "a single projection target"),
                _ => return None,
            };
            if kind == "draw_clause" && !leads_with_geom(&source_tree.get_text(&node)) {
                return None;
            }
            (kw, what, node.start_byte(), next.end_byte())
        }
        // A second geom after a complete DRAW clause ejects to statement
        // level (`DRAW point bar`).
        "query" => {
            let clause = ejected_tail_clause(node, &["draw_clause"])?;
            let mut cursor = clause.walk();
            let geom = clause
                .named_children(&mut cursor)
                .find(|c| c.kind() == "geom_type")?;
            if !leads_with_geom(&source_tree.get_text(&node)) {
                return None;
            }
            (
                "DRAW",
                "a single geom type",
                geom.start_byte(),
                node.end_byte(),
            )
        }
        _ => return None,
    };
    let found = truncate_text(source_tree.source[span_start..span_end].trim());
    let (line, column) = position_at(&source_tree.source, span_start);
    Some(ParseDiagnostic {
        message: format!("{clause_keyword} takes {what} (found `{found}`)"),
        line,
        column,
        text: Some(found),
    })
}

// A scale subclause keyword left without its value. `SCALE x TYPE`
// re-anchors the keyword as the scale's aesthetic target inside the
// clause; `SCALE x FROM` ejects the bare keyword to statement level.
fn diagnose_dangling_scale_keyword(
    node: Node,
    source_tree: &SourceTree,
) -> Option<ParseDiagnostic> {
    const SCALE_KEYWORD_VALUES: &[(&str, &str)] = &[
        ("TYPE", "a scale type (`SCALE x TYPE continuous`)"),
        ("FROM", "an array (`SCALE x FROM [0, 1]`)"),
        ("TO", "an array (`SCALE x TO [0, 1]`)"),
        ("VIA", "a transform (`SCALE x VIA log`)"),
    ];
    let find = |text: &str| {
        SCALE_KEYWORD_VALUES
            .iter()
            .find(|(kw, _)| text.eq_ignore_ascii_case(kw))
    };
    let ((kw, expectation), byte) = match node.parent()?.kind() {
        "scale_clause" => {
            let next = node.next_named_sibling()?;
            if next.kind() != "aesthetic_name" {
                return None;
            }
            (find(&source_tree.get_text(&next))?, next.start_byte())
        }
        "query" => {
            ejected_tail_clause(node, &["scale_clause"])?;
            (find(source_tree.get_text(&node).trim())?, node.start_byte())
        }
        _ => return None,
    };
    let (line, column) = position_at(&source_tree.source, byte);
    Some(ParseDiagnostic {
        message: format!("`{kw}` must be followed by {expectation}"),
        line,
        column,
        text: None,
    })
}

// The inner clause of the statement an ejected ERROR follows, when that
// clause has one of the given kinds.
fn ejected_tail_clause<'a>(node: Node<'a>, kinds: &[&str]) -> Option<Node<'a>> {
    let statement = node.prev_named_sibling()?;
    if !matches!(
        statement.kind(),
        "visualise_statement" | "tabulate_statement"
    ) {
        return None;
    }
    let inner = last_clause_inner(statement)?;
    kinds.contains(&inner.kind()).then_some(inner)
}

// The inner clause node of a statement's last viz/tab clause.
fn last_clause_inner(statement: Node) -> Option<Node> {
    let mut cursor = statement.walk();
    statement
        .named_children(&mut cursor)
        .filter(|c| matches!(c.kind(), "viz_clause" | "tab_clause"))
        .last()
        .and_then(|c| c.named_child(0))
}

fn label_diagnostic(node: Node, text: &str) -> ParseDiagnostic {
    let pos = node.start_position();
    ParseDiagnostic {
        message: "Malformed LABEL assignment (expected `LABEL 'name' => 'value'`)".to_string(),
        line: pos.row,
        column: pos.column,
        text: Some(truncate_text(text)),
    }
}

// An assignment without `=>` (`TITLE main 'x'`, `SETTING size 2`) breaks its
// clause in one of two shapes. A break in the only or last assignment ejects
// the whole statement: the ERROR then holds the name and value as direct
// children with no clause wrapper. A break before another assignment stays
// inside the clause: the ERROR sits in the assignment or clause itself.
// Anchored at the value, where the `=>` is missing.
fn diagnose_missing_arrow(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    // Name node kind, its clause wrapper, the subject phrase, and — when the
    // value grammar is closed — what a broken value should be told to be.
    const ARROW_ASSIGNMENTS: [(&str, &str, &str, Option<&str>); 2] = [
        (
            "title_type",
            "title_clause",
            "TITLE",
            Some("a string or NULL value"),
        ),
        (
            "parameter_name",
            "setting_clause",
            "SETTING",
            Some("a literal value"),
        ),
    ];
    // Mid-list shape: the ERROR is the broken assignment's contents. A
    // whole-statement ejection can make the ERROR the root node, so the
    // parent is optional.
    let parent = node.parent();
    let (name_node, value, &(_, _, subject, value_expectation)) = match parent.map(|p| p.kind()) {
        Some("title_assignment") => (
            parent?.child_by_field_name("name")?,
            node.named_child(0)?,
            &ARROW_ASSIGNMENTS[0],
        ),
        Some("setting_clause") if node.named_child_count() >= 2 => (
            node.named_child(0)?,
            node.named_child(1)?,
            &ARROW_ASSIGNMENTS[1],
        ),
        // The ERROR can also land inside the assignment itself, swallowing
        // the broken value and whatever followed it.
        Some("parameter_assignment") => (
            parent?.child_by_field_name("name")?,
            node.named_child(0)?,
            &ARROW_ASSIGNMENTS[1],
        ),
        _ => {
            // Ejected shape: name and value float among the ERROR's children.
            let mut cursor = node.walk();
            let children: Vec<Node> = node.named_children(&mut cursor).collect();
            ARROW_ASSIGNMENTS.iter().find_map(|entry| {
                let &(name_kind, clause_kind, _, _) = entry;
                if children.iter().any(|c| c.kind() == clause_kind) {
                    return None;
                }
                let idx = children.iter().position(|c| c.kind() == name_kind)?;
                let value = children.get(idx + 1)?;
                Some((children[idx], *value, entry))
            })?
        }
    };

    let name = truncate_text(&source_tree.get_text(&name_node));
    let pos = value.start_position();
    let found_text = truncate_text(&source_tree.get_text(&value));

    // The arrow is present but the value still broke: for a closed value
    // grammar (TITLE takes strings and NULL), say what the value must be.
    let between = &source_tree.source[name_node.end_byte()..value.start_byte()];
    if between.contains("=>") {
        let expectation = value_expectation?;
        return Some(ParseDiagnostic {
            message: format!(
                "{subject} assignment `{name}` expects {expectation} (found `{found_text}`)"
            ),
            line: pos.row,
            column: pos.column,
            text: Some(found_text),
        });
    }

    Some(ParseDiagnostic {
        message: format!(
            "{subject} assignment `{name}` requires `=>` before its value (found `{found_text}`)"
        ),
        line: pos.row,
        column: pos.column,
        text: Some(found_text),
    })
}

// SQL expressions where the grammar expects a column name — in a mapping
// list (VISUALISE, TABULATE's column selection, a layer's MAPPING or
// REMAPPING) or a column list (FORMAT, SPAN, SUMMARISE, FACET,
// PARTITION BY). The parse breaks in one of several shapes, described at
// each block below; anything else falls through to the generic message.
fn diagnose_expression_as_column_name(
    node: Node,
    source_tree: &SourceTree,
) -> Option<ParseDiagnostic> {
    const SPEC_STATEMENTS: [(&str, &str, &str); 2] = [
        (
            "visualise_statement",
            "visualise_keyword",
            "VISUALISE mappings",
        ),
        (
            "tabulate_statement",
            "tabulate_keyword",
            "TABULATE column selections",
        ),
    ];

    let error_text = truncate_text(&source_tree.get_text(&node));
    let parent = node.parent()?;
    let top_level = parent.kind() == "query";

    // Only the top-level shapes below (the ERROR contains or follows the
    // broken list) apply outside a column position. An ERROR deeper inside a
    // statement that is not in one (an array element in SCALE FROM, a title
    // value) is not an expression where a column name belongs.
    if !top_level && !in_column_position(node) {
        return None;
    }

    // Postfix shape (`f(...)`, `t.x`): the parser consumes the leading
    // identifier as the list item, chokes on what follows, and wraps
    // everything up to that point — SQL side, keyword, partial lists — in
    // one top-level ERROR. The rest reparses as bogus SQL.
    if top_level {
        for (stmt_kind, kw_kind, fallback_subject) in SPEC_STATEMENTS {
            let mut cursor = node.walk();
            let rolled_back = node
                .named_children(&mut cursor)
                .any(|c| c.kind() == stmt_kind || c.kind() == kw_kind);
            if !rolled_back {
                continue;
            }
            let anchor = last_list_name(node)?;
            // Anchor at the list name that headed the expression: the parser
            // choked right after consuming it, so the ERROR ends at it. A later
            // end means the break happened elsewhere.
            if anchor.end_byte() != node.end_byte() {
                return None;
            }
            let subject = enclosing_subject(anchor, &LIST_SUBJECTS).unwrap_or(fallback_subject);
            let pos = anchor.start_position();
            let text = truncate_text(&source_tree.get_text(&anchor));
            return Some(ParseDiagnostic {
                message: expression_as_column_message(subject, &text),
                line: pos.row,
                column: pos.column,
                text: Some(text),
            });
        }
    }

    let prev = node.prev_named_sibling();

    // Inside a surviving statement the ERROR stays small and its own text
    // holds the expression's symbols: infix tails (`FORMAT a + 1`,
    // `VISUALISE a + 1`), postfix arguments in a layer MAPPING
    // (`MAPPING sum(b) AS color`, where the DRAW clause anchors recovery),
    // head infixes there (`MAPPING a + 1 AS color`, where `1 AS color`
    // reparses as a literal mapping). The enclosing list supplies the
    // subject.
    if !top_level && looks_like_expression(&error_text) {
        if let Some(subject) = enclosing_subject(node, &LIST_SUBJECTS) {
            let pos = node.start_position();
            return Some(ParseDiagnostic {
                message: expression_as_column_message(subject, &error_text),
                line: pos.row,
                column: pos.column,
                text: Some(error_text),
            });
        }
    }

    // Trailing shape (`SUMMARISE mean OF a + 1`): when nothing later in the
    // clause keeps the parser inside it, the statement survives intact and
    // the operator tail sits in a top-level ERROR right after it. Anchored
    // in a column list only, so operator-led junk after a mapping-only
    // statement (`DRAW point + 1`) keeps the generic message.
    if top_level
        && matches!(
            prev.map(|p| p.kind()),
            Some("visualise_statement") | Some("tabulate_statement")
        )
        && looks_like_expression(&error_text)
    {
        let anchor = last_list_name(prev?)?;
        let subject = enclosing_subject(anchor, &COLUMN_LIST_CLAUSES)?;
        let pos = node.start_position();
        return Some(ParseDiagnostic {
            message: expression_as_column_message(subject, &error_text),
            line: pos.row,
            column: pos.column,
            text: Some(error_text),
        });
    }

    None
}

// Clause keywords exclusive to one statement family.
const VISUALISE_ONLY_CLAUSES: [&str; 4] = ["DRAW", "PLACE", "SCALE", "PROJECT"];
const TABULATE_ONLY_CLAUSES: [&str; 4] = ["SPAN", "FORMAT", "SUMMARISE", "SUMMARIZE"];

// (this statement, other statement, clauses exclusive to the other) for a
// statement node kind.
fn clause_family(kind: &str) -> Option<(&'static str, &'static str, &'static [&'static str])> {
    match kind {
        "visualise_statement" => Some(("VISUALISE", "TABULATE", &TABULATE_ONLY_CLAUSES)),
        "tabulate_statement" => Some(("TABULATE", "VISUALISE", &VISUALISE_ONLY_CLAUSES)),
        _ => None,
    }
}

// Clause keywords exclusive to the other statement family, for filtering
// the expected list: statement-level parse states merge both families'
// clause starters. Inside a statement the enclosing statement names the
// family; at statement level the ERROR continues the statement before it.
fn family_exclusions(node: Node) -> Option<&'static [&'static str]> {
    let mut current = node.parent();
    while let Some(ancestor) = current {
        if let Some((_, _, wrong)) = clause_family(ancestor.kind()) {
            return Some(wrong);
        }
        current = ancestor.parent();
    }
    if node.parent()?.kind() == "query" {
        return clause_family(node.prev_named_sibling()?.kind()).map(|(_, _, wrong)| wrong);
    }
    None
}

// A clause from the wrong statement family (`DRAW` after TABULATE, `SPAN`
// after VISUALISE). Two shapes: a top-level ERROR right after the closed
// statement, where the clause keyword leads the ERROR's text; or an
// in-statement ERROR where recovery swallowed completed subtrees and the
// keyword sits somewhere inside (`SUMMARISE mean OF a`, `PROJECT TO
// polar`).
fn diagnose_cross_statement_clause(
    node: Node,
    source_tree: &SourceTree,
) -> Option<ParseDiagnostic> {
    let parent = node.parent()?;
    let text = source_tree.get_text(&node);
    let (this, other, wrong, search, base, leading_only) = match parent.kind() {
        "query" => {
            let (this, other, wrong) = clause_family(node.prev_named_sibling()?.kind())?;
            // Only the leading token: junk further into the tail is not a
            // clause attempt.
            let lead = text.len() - text.trim_start().len();
            (this, other, wrong, text.trim_start(), lead, true)
        }
        kind => {
            let (this, other, wrong) = clause_family(kind)?;
            (this, other, wrong, &text[..], 0, false)
        }
    };

    let (word, offset) =
        find_keyword(search, wrong).filter(|(_, offset)| !leading_only || *offset == 0)?;
    let (line, column) = position_at(&source_tree.source, node.start_byte() + base + offset);
    Some(ParseDiagnostic {
        message: format!(
            "{} is a {} clause — it isn't valid in a {} statement",
            word.to_uppercase(),
            other,
            this
        ),
        line,
        column,
        text: Some(truncate_text(text[base + offset..].trim())),
    })
}

// An ERROR whose surroundings parse cleanly once a single comma is inserted
// at a token boundary is a missing list separator (`a AS x b AS y`, two TITLE
// assignments back to back, …). Try each whitespace gap between the
// neighbouring siblings and reparse; the clean reparse is what makes the
// report trustworthy, so no per-list table is needed.
fn diagnose_missing_comma(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    const MAX_REGION: usize = 200;

    let source = &source_tree.source;
    let bytes = source.as_bytes();
    // Include the flanking tokens in the region so the gaps on either side of
    // the ERROR are considered.
    let start = node.prev_named_sibling().map_or(node.start_byte(), |s| {
        let mut p = s.end_byte();
        while p > 0 && !bytes[p - 1].is_ascii_whitespace() {
            p -= 1;
        }
        p
    });
    let end = node.next_named_sibling().map_or(node.end_byte(), |s| {
        let mut p = s.start_byte();
        while p < bytes.len() && !bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        p
    });
    if start >= end || end - start > MAX_REGION {
        return None;
    }
    let region = &source[start..end];
    let bytes = region.as_bytes();

    let mut i = 1;
    while i < bytes.len() {
        // The comma belongs inside or directly after the ERROR; a gap before
        // it points at a different mistake (`FACET BY a, b`).
        if !bytes[i].is_ascii_whitespace()
            || bytes[i - 1].is_ascii_whitespace()
            || !(node.start_byte()..=node.end_byte()).contains(&(start + i))
        {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if j < bytes.len() {
            let left_start = bytes[..i]
                .iter()
                .rposition(|b| b.is_ascii_whitespace())
                .map_or(0, |p| p + 1);
            let right_end = bytes[j..]
                .iter()
                .position(|b| b.is_ascii_whitespace())
                .map_or(bytes.len(), |p| j + p);
            let left = &region[left_start..i];
            let right = &region[j..right_end];

            let mut repaired = source.to_string();
            repaired.insert(start + i, ',');
            if let Ok(tree) = SourceTree::new(repaired) {
                // The permissive SQL-side grammar can swallow an inserted
                // comma into a table list (`FROM t, VISUALISE …`); only a
                // spec-side comma is a genuine repair.
                let mut at_comma = tree.root().descendant_for_byte_range(start + i, start + i);
                let comma_in_sql = loop {
                    match at_comma {
                        Some(n) if n.kind() == "sql_portion" => break true,
                        Some(n) => at_comma = n.parent(),
                        None => break false,
                    }
                };
                if !comma_in_sql && !tree.root().has_error() {
                    let (line, column) = position_at(source, start + j);
                    return Some(ParseDiagnostic {
                        message: format!("Missing `,` between `{left}` and `{right}`"),
                        line,
                        column,
                        text: None,
                    });
                }
            }
        }
        i = j + 1;
    }
    None
}

// A misspelled SUMMARISE scope (`SUMMARISE GRANDD MEAN OF a`). The scope
// sits where the open-vocabulary operation goes, so recovery accepts the
// typo as the operation and ejects the real one into an ERROR. Report the
// typo, not the ejected victim.
fn diagnose_summarise_scope_typo(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    let clause = node.parent()?;
    if clause.kind() != "summarise_clause" {
        return None;
    }
    let operation = clause.child_by_field_name("operation")?;
    let word = source_tree.get_text(&operation);
    let suggestion = crate::error::suggest(&word, &["group", "grand"])?;
    let (line, column) = position_at(&source_tree.source, operation.start_byte());
    Some(ParseDiagnostic {
        message: format!("Unknown summarise scope `{word}` — did you mean `{suggestion}`?"),
        line,
        column,
        text: Some(word),
    })
}

// A misspelled FORMAT target (`FORMAT BODDY a`). The target vocabulary
// overlaps the column-list grammar, so recovery swallows the typo as the
// first column and ejects the real column list to statement level.
fn diagnose_format_target_typo(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    let clause = ejected_tail_clause(node, &["format_clause"])?;
    // A clause that has its target broke somewhere else.
    let mut cursor = clause.walk();
    if clause
        .named_children(&mut cursor)
        .any(|c| c.kind() == "format_target_identifier")
    {
        return None;
    }
    let mut cursor = clause.walk();
    let columns = clause
        .named_children(&mut cursor)
        .find(|c| c.kind() == "column_list")?;
    let first = first_descendant(columns, &["identifier"])?;
    let word = source_tree.get_text(&first);
    let suggestion = crate::error::suggest(&word, &["any", "body", "stub"])?;
    let (line, column) = position_at(&source_tree.source, first.start_byte());
    Some(ParseDiagnostic {
        message: format!("Unknown format target `{word}` — did you mean `{suggestion}`?"),
        line,
        column,
        text: Some(word),
    })
}

// Keyword -> (value label, valid spellings) for diagnose_misspelled_value.
// Covers the vocabularies the grammar closes over; open ones (the VIA
// transform name) fail later in the builder instead. Entries mirror
// parse_geom_type and parse_scale_type_identifier; the tests below check
// every entry still parses.
const MISSPELLABLE_VALUES: &[(&str, &str, &[&str])] = &[
    (
        "DRAW",
        "geom type",
        &[
            "point",
            "line",
            "path",
            "bar",
            "area",
            "tile",
            "polygon",
            "ribbon",
            "histogram",
            "density",
            "smooth",
            "boxplot",
            "violin",
            "text",
            "segment",
            "arrow",
            "rule",
            "range",
            "spatial",
        ],
    ),
    (
        "TYPE",
        "scale type",
        &["continuous", "discrete", "binned", "ordinal", "identity"],
    ),
];

// A misspelled keyword value (`DRAW ponit`, `SCALE x TYPE continuos`).
// Recovery keeps the word as an identifier child of the ERROR or
// re-anchors it as the node right after; the last clause keyword in the
// ERROR text names the vocabulary the value belongs to.
fn diagnose_misspelled_value(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    let parent = node.parent()?.kind();
    if !(parent == "query" || parent.ends_with("_clause") || parent.ends_with("_statement")) {
        return None;
    }

    // The last vocabulary keyword in the ERROR text marks the clause that
    // was being entered when the parse broke.
    let text = source_tree.get_text(&node);
    let mut vocab: Option<(&str, &[&str])> = None;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if let Some((_, label, names)) = MISSPELLABLE_VALUES
                .iter()
                .find(|(kw, _, _)| text[start..i].eq_ignore_ascii_case(kw))
            {
                vocab = Some((label, names));
            }
        } else {
            i += 1;
        }
    }
    let (label, names) = vocab?;

    // Candidates: identifier children of the ERROR itself, then the first
    // identifier inside the node recovery re-anchored after it.
    let mut candidates: Vec<(String, usize)> = Vec::new();
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if matches!(
            child.kind(),
            "identifier" | "bare_identifier" | "aesthetic_name"
        ) {
            candidates.push((source_tree.get_text(&child), child.start_byte()));
        }
    }
    if let Some(sibling) = node.next_named_sibling() {
        if let Some(found) = first_descendant(
            sibling,
            &["identifier", "bare_identifier", "aesthetic_name"],
        ) {
            candidates.push((source_tree.get_text(&found), found.start_byte()));
        }
    }

    for (word, byte) in candidates {
        if let Some(suggestion) = crate::error::suggest(&word, names) {
            let (line, column) = position_at(&source_tree.source, byte);
            return Some(ParseDiagnostic {
                message: format!("Unknown {label} `{word}` — did you mean `{suggestion}`?"),
                line,
                column,
                text: Some(word),
            });
        }
    }
    None
}

// First node of one of the given kinds at or below `node`, in document
// order.
fn first_descendant<'a>(node: Node<'a>, kinds: &[&str]) -> Option<Node<'a>> {
    if kinds.contains(&node.kind()) {
        return Some(node);
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(found) = first_descendant(child, kinds) {
            return Some(found);
        }
    }
    None
}

// First whole word in `text` matching one of `keywords` (case-insensitive),
// as (word, byte offset).
fn find_keyword<'a>(text: &'a str, keywords: &[&str]) -> Option<(&'a str, usize)> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &text[start..i];
            if keywords.iter().any(|kw| word.eq_ignore_ascii_case(kw)) {
                return Some((word, start));
            }
        } else {
            i += 1;
        }
    }
    None
}

// (row, column) of a byte offset, both 0-based, column in bytes — matching
// tree-sitter's Point.
fn position_at(source: &str, byte: usize) -> (usize, usize) {
    let mut row = 0;
    let mut row_start = 0;
    for (i, b) in source.bytes().enumerate() {
        if i >= byte {
            break;
        }
        if b == b'\n' {
            row += 1;
            row_start = i + 1;
        }
    }
    (row, byte - row_start)
}

const DANGLING_AS_MESSAGE: &str =
    "In mappings, AS requires a column name before it (`column AS aesthetic`)";

// A dangling `AS` with no column before it: the parser lexes AS as a
// column name, so the real mistake surfaces one token late. Two shapes:
// the ERROR *is* the AS (head of a layer MAPPING/REMAPPING, where the
// clause can't close without a mapping list and wraps the AS itself), or
// the AS ended up as the last implicit mapping of the preceding statement
// and the ERROR holds the aesthetic name after it.
fn diagnose_dangling_as(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    let text = source_tree.get_text(&node);
    if text.trim().eq_ignore_ascii_case("as") && node.parent()?.kind() == "mapping_clause" {
        let pos = node.start_position();
        return Some(ParseDiagnostic {
            message: DANGLING_AS_MESSAGE.into(),
            line: pos.row,
            column: pos.column,
            text: Some(text.trim().to_string()),
        });
    }

    // Only a lone identifier — anything richer isn't the aesthetic name
    // after a dangling AS.
    let trimmed = text.trim();
    if !is_bare_word(trimmed) {
        return None;
    }
    let prev = node.prev_named_sibling()?;
    if !matches!(prev.kind(), "visualise_statement" | "tabulate_statement") {
        return None;
    }
    let as_node = source_tree
        .find_nodes(&prev, "(implicit_mapping) @m")
        .into_iter()
        .last()?;
    if !source_tree.get_text(&as_node).eq_ignore_ascii_case("as") {
        return None;
    }
    // Only whitespace between the AS and the ERROR.
    if !source_tree.source[as_node.end_byte()..node.start_byte()]
        .trim()
        .is_empty()
    {
        return None;
    }
    let pos = as_node.start_position();
    Some(ParseDiagnostic {
        message: DANGLING_AS_MESSAGE.into(),
        line: pos.row,
        column: pos.column,
        text: Some(source_tree.get_text(&as_node)),
    })
}

fn is_bare_word(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

// SQL where FROM takes a single source name: a statement's
// single_source_from (shared by VISUALISE and TABULATE) or a layer's FROM
// in a MAPPING clause. Joins, comma lists and aliases break the parse in
// one of the shapes described at each block below.
fn diagnose_from_source(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    // Junk inside the source construct: the ERROR sits under
    // single_source_from — before the recovered `source` field (`FROM a
    // JOIN b ON ...`, `FROM a, b`, `FROM a b`) or within its dotted name
    // (`FROM u.k = v.k`) — or in a layer's mapping_clause outside its
    // mapping list: before the recovered layer_source (`MAPPING a AS
    // color FROM u, v`) or inside its qualified_name (`FROM u JOIN v ON
    // u.k = v.k`, where `= v.k` breaks the dotted-name recovery). ERRORs
    // inside the mapping list are left for the column-name diagnostic.
    let mut current = node.parent();
    while let Some(p) = current {
        match p.kind() {
            "single_source_from" => {
                return Some(from_source_diagnostic(
                    node,
                    p.end_byte(),
                    from_subject(p),
                    source_tree,
                ));
            }
            "mapping_clause" => {
                let source_node = p.child_by_field_name("layer_source")?;
                let mut cursor = p.walk();
                let in_list = p.named_children(&mut cursor).any(|c| {
                    c.kind() == "mapping_list"
                        && c.start_byte() <= node.start_byte()
                        && node.end_byte() <= c.end_byte()
                });
                if in_list {
                    return None;
                }
                return Some(from_source_diagnostic(
                    node,
                    source_node.end_byte(),
                    "A layer's FROM",
                    source_tree,
                ));
            }
            "draw_clause" | "visualise_statement" | "tabulate_statement" | "query" => break,
            _ => current = p.parent(),
        }
    }

    // Alias (`FROM a AS t`): the source itself recovered cleanly and the
    // ERROR sits right after it.
    if let Some(from) = node
        .prev_named_sibling()
        .filter(|p| p.kind() == "single_source_from")
    {
        return Some(from_source_diagnostic(
            node,
            from.end_byte(),
            from_subject(from),
            source_tree,
        ));
    }

    // Rolled-back statement (`VISUALISE FROM a, b DRAW point` without a
    // SQL side): the recovered statement — source and all — sits inside a
    // top-level ERROR, and the tail after the source reparses as bogus
    // SQL. The break is at the first byte past the source.
    if node.parent().is_some_and(|p| p.kind() == "query") {
        if let Some(from) = find_kind_in(node, "single_source_from") {
            if !from.has_error() && from.end_byte() == node.end_byte() {
                let pos = from.end_position();
                let found = truncate_text(source_tree.source[from.end_byte()..].trim());
                return Some(ParseDiagnostic {
                    message: from_message(from_subject(from), &found),
                    line: pos.row,
                    column: pos.column,
                    text: Some(found),
                });
            }
        }
    }

    None
}

fn from_subject(from: Node) -> &'static str {
    match from.parent().map(|p| p.kind()) {
        Some("tabulate_statement") => "TABULATE FROM",
        _ => "VISUALISE FROM",
    }
}

fn from_message(subject: &str, found: &str) -> String {
    format!(
        "{subject} takes a single source name (found `{found}`). \
         Write the source in the SELECT clause instead."
    )
}

// The first node of `kind` in source order within a subtree, excluding
// the root itself.
fn find_kind_in<'a>(node: Node<'a>, kind: &str) -> Option<Node<'a>> {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.kind() == kind {
            return Some(child);
        }
        if let Some(found) = find_kind_in(child, kind) {
            return Some(found);
        }
    }
    None
}

fn from_source_diagnostic(
    node: Node,
    construct_end: usize,
    subject: &str,
    source_tree: &SourceTree,
) -> ParseDiagnostic {
    let pos = node.start_position();
    // Span to the end of the recovered construct, so the found text shows
    // everything the user wrote after FROM, not just where the parse broke.
    let end = node.end_byte().max(construct_end);
    let found = truncate_text(&source_tree.source[node.start_byte()..end]);
    ParseDiagnostic {
        message: from_message(subject, &found),
        line: pos.row,
        column: pos.column,
        text: Some(found),
    }
}

// The column_list clauses, with the subject phrase for each. The trailing
// block uses this stricter set: only a column_list can dangle an operator
// tail past an intact statement.
const COLUMN_LIST_CLAUSES: [(&str, &str); 5] = [
    ("format_clause", "FORMAT columns"),
    ("span_clause", "SPAN columns"),
    ("summarise_clause", "SUMMARISE columns"),
    ("facet_clause", "FACET columns"),
    ("partition_clause", "PARTITION BY columns"),
];

// The column-list clauses plus the mapping lists: the subjects for an ERROR
// sitting inside a list.
const LIST_SUBJECTS: [(&str, &str); 9] = [
    ("mapping_clause", "MAPPING entries"),
    ("remapping_clause", "REMAPPING entries"),
    ("visualise_statement", "VISUALISE mappings"),
    ("tabulate_statement", "TABULATE column selections"),
    ("format_clause", "FORMAT columns"),
    ("span_clause", "SPAN columns"),
    ("summarise_clause", "SUMMARISE columns"),
    ("facet_clause", "FACET columns"),
    ("partition_clause", "PARTITION BY columns"),
];

// True when a node sits in a column-name position: inside a mapping/column
// list or directly under a list-bearing clause, crossing only the transparent
// mapping wrappers. Anything else (an array in SCALE FROM, a title value) is
// not a column position even when the error text looks expression-like.
fn in_column_position(node: Node) -> bool {
    let mut current = node.parent();
    while let Some(p) = current {
        let kind = p.kind();
        if kind == "mapping_list"
            || kind == "column_list"
            || LIST_SUBJECTS.iter().any(|(k, _)| *k == kind)
        {
            return true;
        }
        if !matches!(
            kind,
            "mapping_element"
                | "explicit_mapping"
                | "implicit_mapping"
                | "mapping_value"
                | "column_reference"
                | "identifier"
        ) {
            return false;
        }
        current = p.parent();
    }
    false
}

// The subject phrase of the nearest enclosing list, walking up from a node.
fn enclosing_subject(node: Node, lists: &[(&'static str, &'static str)]) -> Option<&'static str> {
    let mut current = node.parent();
    while let Some(p) = current {
        if let Some((_, subject)) = lists.iter().find(|(kind, _)| *kind == p.kind()) {
            return Some(subject);
        }
        current = p.parent();
    }
    None
}

// The last column-name position in source order within a subtree: a mapping
// element or a column_list's identifier. In a rolled-back spec side, the one
// whose identifier headed the expression. Wildcards are complete mappings,
// never expression heads.
fn last_list_name(node: Node) -> Option<Node> {
    let mut found = None;
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        let is_name = match child.kind() {
            "mapping_element" => child
                .named_child(0)
                .is_some_and(|c| c.kind() != "wildcard_mapping"),
            "identifier" => node.kind() == "column_list",
            _ => false,
        };
        if is_name {
            found = Some(child);
        }
        if let Some(deeper) = last_list_name(child) {
            found = Some(deeper);
        }
    }
    found
}

// True when the error text holds more than names — the operators, parens or
// quotes of an expression rather than stray words.
fn looks_like_expression(text: &str) -> bool {
    text.chars()
        .any(|c| !(c.is_alphanumeric() || c == '_' || c == '.' || c.is_whitespace()))
}

fn expression_as_column_message(subject: &str, found: &str) -> String {
    format!(
        "{subject} must be column names, not SQL expressions (found `{found}`). \
         Move the expression to the SELECT clause and reference the resulting column by name."
    )
}

// A value omitted from an assignment (`TITLE main =>`) is repaired by the
// parser as a zero-width value node whose MISSING token is not reachable
// through the child API, so detect it from the assignment parent. A typed
// `NULL` is four bytes wide and never matches.
fn diagnose_empty_value(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    let clause = match node.kind() {
        "title_assignment" => "TITLE assignment",
        "label_assignment" => "LABEL assignment",
        "parameter_assignment" => "SETTING",
        _ => return None,
    };
    let value = node.child_by_field_name("value")?;
    if value.start_byte() != value.end_byte() {
        return None;
    }
    let name = node
        .child_by_field_name("name")
        .map(|n| source_tree.get_text(&n));
    let pos = value.start_position();
    let message = match name {
        Some(name) => format!("{clause} `{name}` requires a value"),
        None => format!("{clause} requires a value"),
    };
    Some(ParseDiagnostic {
        message,
        line: pos.row,
        column: pos.column,
        text: None,
    })
}

fn diagnose_missing(node: Node, language: &Language) -> Option<ParseDiagnostic> {
    let pos = node.start_position();
    let kind_display = friendly_kind(node);

    // On tree-sitter 0.26 a MISSING node's own parse_state() is 0 (the
    // initial state), so recover the state from its siblings instead; when
    // that fails, omit the parenthetical rather than list nonsense.
    let expected = find_state_before(node, language)
        .map(|state| {
            collect_expected_symbols(language, state, family_exclusions(node).unwrap_or(&[]))
        })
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
    let siblings = preceding_siblings(node);

    for (idx, sib) in siblings.iter().enumerate().rev() {
        if sib.is_error() || sib.is_missing() {
            continue;
        }

        let state = sib.next_parse_state();
        if is_useful_state(state) {
            let mut current_state = state;
            for intermediate in &siblings[idx + 1..] {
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
    if let Some(state) = replay_from_clause_entry(parent, node, language) {
        return Some(state);
    }
    Some(parent.parse_state())
}

// Clause keywords are anonymous tokens: they leave no visible child, so an
// ERROR inside a clause built by error recovery (parse_state 65535) has no
// state to recover from siblings. Replay the ERROR's preceding siblings
// from the clause's post-keyword state instead, harvested from a clean
// parse of a minimal snippet.
fn replay_from_clause_entry(parent: Node, node: Node, language: &Language) -> Option<u16> {
    let mut state = clause_entry_state(parent.kind(), language)?;

    for sib in preceding_siblings(node) {
        if sib.is_error() || sib.is_missing() {
            return None;
        }
        state = replay_node_state(language, state, sib);
        if !is_useful_state(state) {
            return None;
        }
    }
    Some(state)
}

// The node's preceding siblings, in source order.
fn preceding_siblings(node: Node) -> Vec<Node> {
    let mut siblings = Vec::new();
    let mut prev = node.prev_sibling();
    while let Some(p) = prev {
        siblings.push(p);
        prev = p.prev_sibling();
    }
    siblings.reverse();
    siblings
}

fn clause_entry_state(kind: &str, language: &Language) -> Option<u16> {
    use std::sync::OnceLock;
    static ENTRY_STATES: OnceLock<std::collections::HashMap<&'static str, u16>> = OnceLock::new();
    ENTRY_STATES
        .get_or_init(|| harvest_clause_entry_states(language))
        .get(kind)
        .copied()
}

// Parse states are grammar-global constants, so the post-keyword state of
// each clause kind can be read off a clean parse: parse one snippet
// containing every clause and record the parse_state of each clause's
// first named child.
fn harvest_clause_entry_states(
    language: &Language,
) -> std::collections::HashMap<&'static str, u16> {
    const KINDS: [&str; 9] = [
        "draw_clause",
        "place_clause",
        "scale_clause",
        "scale_from_clause",
        "scale_to_clause",
        "scale_via_clause",
        "facet_clause",
        "project_clause",
        "title_clause",
    ];
    const SNIPPET: &str = "SELECT a FROM t\nVISUALISE a AS x\nDRAW point\nPLACE point\nSCALE x FROM [0, 1] TO [0, 1] VIA a\nFACET a\nPROJECT TO cartesian\nTITLE main => 't'";

    let mut map = std::collections::HashMap::new();
    let mut parser = tree_sitter::Parser::new();
    if parser.set_language(language).is_err() {
        return map;
    }
    if let Some(tree) = parser.parse(SNIPPET, None) {
        for kind in KINDS {
            if let Some(state) = entry_state_of(tree.root_node(), kind) {
                map.insert(kind, state);
            }
        }
    }
    map
}

// The parse state of the clause's first named child — the state the parser
// is in right after the clause keyword.
fn entry_state_of(node: Node, kind: &str) -> Option<u16> {
    if node.kind() == kind {
        let child = node.named_child(0)?;
        let state = child.parse_state();
        return is_useful_state(state).then_some(state);
    }
    let mut cursor = node.walk();
    let mut result = None;
    if cursor.goto_first_child() {
        loop {
            if result.is_none() {
                result = entry_state_of(cursor.node(), kind);
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }
    }
    result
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

fn collect_expected_symbols(language: &Language, state: u16, exclude: &[&str]) -> Vec<String> {
    let mut lookahead = match language.lookahead_iterator(state) {
        Some(la) => la,
        None => return Vec::new(),
    };

    let mut names = Vec::new();
    let mut seen = std::collections::HashSet::new();

    while lookahead.next().is_some() {
        if let Some(friendly) = symbol_display(lookahead.current_symbol_name()) {
            if !exclude.contains(&friendly) && seen.insert(friendly.to_string()) {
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

/// The user-facing name of every grammar symbol the diagnostics mention,
/// with article where the name is a noun phrase. All translators read this
/// table; symbols absent from it are suppressed from expected lists.
const SYMBOL_NAMES: [(&str, &str); 39] = [
    ("draw_clause", "DRAW"),
    ("place_clause", "PLACE"),
    ("scale_clause", "SCALE"),
    ("facet_clause", "FACET"),
    ("project_clause", "PROJECT"),
    ("title_clause", "TITLE"),
    ("format_clause", "FORMAT"),
    ("summarise_clause", "SUMMARISE"),
    ("span_clause", "SPAN"),
    ("mapping_clause", "MAPPING"),
    ("remapping_clause", "REMAPPING"),
    ("setting_clause", "SETTING"),
    ("filter_clause", "FILTER"),
    ("partition_clause", "PARTITION BY"),
    ("order_clause", "ORDER BY"),
    ("label_clause", "LABEL"),
    ("scale_from_clause", "FROM"),
    ("scale_to_clause", "TO"),
    ("scale_via_clause", "VIA"),
    ("geom_type", "a geom type (point, line, bar, ...)"),
    ("mapping_element", "a column mapping"),
    ("mapping_list", "a column mapping"),
    ("global_mapping", "a column mapping"),
    ("column_selection", "a column mapping"),
    ("aesthetic_name", "an aesthetic name (x, y, color, ...)"),
    ("identifier", "an identifier"),
    ("bare_identifier", "an identifier"),
    ("quoted_identifier", "an identifier"),
    ("string", "a string"),
    ("number", "a number"),
    ("select_statement", "SELECT"),
    ("from_clause", "FROM"),
    ("from_statement", "FROM"),
    ("facet_vars", "facet variables"),
    ("facet_by", "BY"),
    ("project_type", "a coordinate type (cartesian, polar, ...)"),
    ("project_aesthetics", "aesthetic names"),
    ("column_list", "a column name"),
    ("scale_type_identifier", "a scale type"),
];

/// Map a grammar symbol to user-facing vocabulary, reading SYMBOL_NAMES.
/// Anonymous token duplicates (`draw_clause_token1`, ...) share their
/// named rule's entry.
fn symbol_display(symbol_name: &str) -> Option<&'static str> {
    let kind = symbol_name.strip_suffix("_token1").unwrap_or(symbol_name);
    SYMBOL_NAMES
        .iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, name)| *name)
}

// (keyword, clause kind, message template) for clause keywords the parser
// could not build a clause around.
const INCOMPLETE_CLAUSES: [(&str, &str, &str); 12] = [
    (
        "DRAW",
        "draw_clause",
        "{} requires a geom type (point, line, bar, area, ...)",
    ),
    (
        "PLACE",
        "place_clause",
        "{} requires a geom type (point, line, bar, area, ...)",
    ),
    (
        "SCALE",
        "scale_clause",
        "{} requires an aesthetic name (x, y, color, ...)",
    ),
    ("FACET", "facet_clause", "{} requires variable names"),
    (
        "PROJECT",
        "project_clause",
        "{} requires TO followed by a coordinate type (cartesian, polar)",
    ),
    (
        "TITLE",
        "title_clause",
        "{} requires assignments (main => '...')",
    ),
    (
        "FORMAT",
        "format_clause",
        "{} may take a target (e.g. BODY) and requires column names",
    ),
    (
        "SUMMARISE",
        "summarise_clause",
        "{} requires an operation (e.g. mean) followed by OF and column names",
    ),
    (
        "SUMMARIZE",
        "summarise_clause",
        "{} requires an operation (e.g. mean) followed by OF and column names",
    ),
    ("SPAN", "span_clause", "{} requires a spanner name"),
    (
        "MAPPING",
        "mapping_clause",
        "{} requires mappings (column AS aesthetic)",
    ),
    (
        "REMAPPING",
        "remapping_clause",
        "{} requires mappings (column AS aesthetic)",
    ),
];

// A bare clause keyword at end of input (`VISUALISE a AS x SCALE`).
fn diagnose_incomplete_clause(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    let remaining = source_tree.source[node.start_byte()..].trim();
    let (keyword, _, template) = INCOMPLETE_CLAUSES
        .iter()
        .find(|(keyword, _, _)| remaining.eq_ignore_ascii_case(keyword))?;
    let pos = node.start_position();
    Some(ParseDiagnostic {
        message: template.replace("{}", &keyword.to_uppercase()),
        line: pos.row,
        column: pos.column,
        text: Some(truncate_text(&source_tree.get_text(&node))),
    })
}

// A clause keyword left as anonymous debris inside an ERROR: recovery never
// built a clause around it (`SUMMARISE GRAND MEAN a`, missing OF, swallows
// the whole query). Runs late — a keyword inside a misspelling's ERROR
// (`DRAW ponit`) belongs to the misspelling diagnostic.
fn diagnose_clause_keyword_debris(node: Node, source_tree: &SourceTree) -> Option<ParseDiagnostic> {
    let text = source_tree.get_text(&node);
    // A stranded keyword has no named node of its own; an occurrence covered
    // by one — an identifier, a string, or the clause that formed around
    // it — is text, not debris.
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let word = &text[start..i];
        let Some((_, kind, template)) = INCOMPLETE_CLAUSES
            .iter()
            .find(|(kw, _, _)| word.eq_ignore_ascii_case(kw))
        else {
            continue;
        };
        let (abs_start, abs_end) = (node.start_byte() + start, node.start_byte() + i);
        let Some(cover) = node.named_descendant_for_byte_range(abs_start, abs_end) else {
            continue;
        };
        if cover.kind() == *kind
            || cover.kind() == "string"
            || (cover.start_byte() == abs_start && cover.end_byte() == abs_end)
        {
            continue;
        }
        let (line, column) = position_at(&source_tree.source, abs_start);
        return Some(ParseDiagnostic {
            message: template.replace("{}", &word.to_uppercase()),
            line,
            column,
            text: Some(word.to_string()),
        });
    }
    None
}

// User-facing wording for a MISSING node. Where the grandparent names the
// site, use it — every spec-side MISSING identifier is a bare_identifier
// under an identifier whose own parent gives the role (`SPAN G OVER` →
// column_list, `SCALE` → aesthetic_name, `PROJECT TO` → project_type,
// `SPAN a, b UNDER` → span_clause's id). Otherwise fall back to the node
// kind.
fn friendly_kind(node: Node) -> String {
    if let Some(grandparent) = node.parent().and_then(|p| p.parent()) {
        match grandparent.kind() {
            "column_list" | "aesthetic_name" | "project_type" => {
                if let Some(name) = symbol_display(grandparent.kind()) {
                    return name.into();
                }
            }
            "span_clause" => return "a spanner id".into(),
            _ => {}
        }
    }
    symbol_display(node.kind())
        .map(Into::into)
        .unwrap_or_else(|| node.kind().replace('_', " "))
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
    fn test_error_spanning_multiple_clauses_no_crash() {
        // Regression: the whole-symbol-space next_state scan in
        // look_past_accepted_token read out of bounds on this input.
        let diags =
            collect_diagnostics("SELECT a FROM t VISUALISE a AS x DRAW point POSITION stak");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
    }

    #[test]
    fn test_empty_title_value() {
        let diags =
            collect_diagnostics("SELECT * FROM t VISUALISE a AS x DRAW point TITLE main =>");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("TITLE assignment `main` requires a value"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_empty_title_value_mid_list() {
        let diags = collect_diagnostics(
            "SELECT * FROM t VISUALISE a AS x DRAW point TITLE main => , subtitle => 's'",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0].message.contains("TITLE assignment `main`"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_empty_label_value() {
        let diags =
            collect_diagnostics("SELECT * FROM t VISUALISE a AS x DRAW point SCALE x LABEL 'a' =>");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("LABEL assignment `'a'` requires a value"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_empty_setting_value() {
        let diags =
            collect_diagnostics("SELECT * FROM t VISUALISE a AS x DRAW point SETTING size =>");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0].message.contains("SETTING `size` requires a value"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_explicit_null_value_is_not_empty() {
        let diags =
            collect_diagnostics("SELECT * FROM t VISUALISE a AS x DRAW point TITLE main => NULL");
        assert!(diags.is_empty(), "expected no diagnostics, got: {diags:?}");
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
    fn test_missing_comma_between_list_items() {
        for (query, left, right) in [
            ("SELECT a, b FROM t VISUALISE a AS x b AS y", "x", "b"),
            (
                "SELECT a FROM t VISUALISE a AS x DRAW point MAPPING a AS foo bar",
                "foo",
                "bar",
            ),
            ("SELECT a, b FROM t TABULATE a b", "a", "b"),
            (
                "SELECT a FROM t VISUALISE a AS x TITLE main => 'm' sub => 's'",
                "'m'",
                "sub",
            ),
            (
                "SELECT a FROM t VISUALISE a AS x SCALE x LABEL 'a' => 'A' 'b' => 'B'",
                "'A'",
                "'b'",
            ),
        ] {
            let diags = collect_diagnostics(query);
            assert_eq!(diags.len(), 1, "{query}: expected one diagnostic");
            let msg = &diags[0].message;
            assert!(
                msg.contains("Missing `,`") && msg.contains(left) && msg.contains(right),
                "{query}: expected a missing-comma message naming `{left}` and `{right}`, got: {msg}"
            );
        }
    }

    #[test]
    fn test_missing_comma_not_blamed_for_stray_keyword() {
        // `FACET BY a, b` already has its commas; the mistake is the stray
        // BY, so no missing-comma report.
        let diags = collect_diagnostics("SELECT a, b FROM t VISUALISE a AS x FACET BY a, b");
        assert!(
            !diags.iter().any(|d| d.message.contains("Missing `,`")),
            "should not report a missing comma, got: {diags:?}"
        );
    }

    #[test]
    fn test_misplaced_facet_by() {
        for query in [
            "SELECT a, b FROM t VISUALISE a AS x FACET BY a, b",
            "SELECT a, b FROM t VISUALISE a AS x FACET BY a b",
            "SELECT a, b FROM t VISUALISE a AS x FACET BY a",
            "SELECT a, b FROM t VISUALISE a AS x FACET a, BY b",
        ] {
            let diags = collect_diagnostics(query);
            assert_eq!(diags.len(), 1, "{query}: expected one diagnostic");
            let msg = &diags[0].message;
            assert!(
                msg.contains("`BY` comes between"),
                "{query}: expected a misplaced-BY message, got: {msg}"
            );
        }
    }

    #[test]
    fn test_dangling_facet_by() {
        let diags = collect_diagnostics("SELECT a, b FROM t VISUALISE a AS x FACET a BY");
        assert!(
            diags
                .iter()
                .any(|d| d.message.contains("`BY` must be followed")),
            "expected a dangling-BY message, got: {diags:?}"
        );
    }

    #[test]
    fn test_facet_variables_not_blamed_when_by_is_well_placed() {
        // `FACET a BY b` is valid; an unrelated later error must not trigger
        // the facet-variable diagnostics.
        let diags = collect_diagnostics("SELECT a, b FROM t VISUALISE a AS x FACET a BY b foo");
        assert!(
            !diags.iter().any(|d| d.message.contains("BY")),
            "should not blame BY, got: {diags:?}"
        );
    }

    #[test]
    fn test_facet_trailing_junk_names_the_list() {
        // `FACET WRAP foo 1`: WRAP parses as the single variable; the tail
        // is junk no comma arrangement could repair (`1` is not a column).
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE a AS x FACET WRAP foo 1");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message.contains(
                "FACET variables must be column names, separated by commas (found `foo 1`)"
            ),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("foo 1"));
    }

    #[test]
    fn test_facet_missing_comma_still_wins() {
        // `FACET a b`: one comma repairs the list, so the more specific
        // missing-comma diagnostic reports it instead of the list message.
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE a AS x FACET a b");
        assert!(
            diags
                .iter()
                .any(|d| d.message.contains("Missing `,` between `a` and `b`")),
            "got: {diags:?}"
        );
    }

    #[test]
    fn test_absorbed_keyword_trimmed_from_found_text() {
        // `FROM` is anonymous in error trees; recovery absorbed it into the
        // ERROR span. Only `foo` is junk.
        let diags =
            collect_diagnostics("SELECT a FROM t VISUALISE a AS x SCALE x TO foo FROM [0, 1]");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0].message.ends_with("found `foo`"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_draw_reanchored_geom() {
        // Recovery keeps `bar` as the geom and ejects `point foo`.
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE a AS x DRAW point foo bar");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("DRAW takes a single geom type (found `point foo bar`)"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("point foo bar"));
    }

    #[test]
    fn test_draw_second_geom_ejected() {
        for (query, found) in [
            ("DRAW point bar", "point bar"),
            ("DRAW point line", "point line"),
            ("DRAW point, line", "point, line"),
        ] {
            let diags = collect_diagnostics(&format!("SELECT a FROM t VISUALISE a AS x {query}"));
            assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
            assert!(
                diags[0]
                    .message
                    .contains(&format!("DRAW takes a single geom type (found `{found}`)")),
                "got: {}",
                diags[0].message
            );
        }
    }

    #[test]
    fn test_draw_junk_before_geom_keeps_generic_message() {
        // `DRAW foo point`: `foo` is no geom, so the generic expectation
        // message is already accurate.
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE a AS x DRAW foo point");
        assert!(
            diags
                .iter()
                .any(|d| d.message.contains("Expected a geom type")),
            "got: {diags:?}"
        );
    }

    #[test]
    fn test_project_two_targets() {
        let diags =
            collect_diagnostics("SELECT a FROM t VISUALISE a AS x DRAW point PROJECT TO foo bar");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("PROJECT takes a single projection target (found `foo bar`)"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_scale_keyword_without_value() {
        // `TYPE` re-anchors as the aesthetic target; `FROM` ejects.
        for (query, kw, expectation) in [
            ("SCALE x TYPE", "TYPE", "a scale type"),
            ("SCALE x FROM", "FROM", "an array"),
        ] {
            let diags = collect_diagnostics(&format!("SELECT a FROM t VISUALISE a AS x {query}"));
            assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
            assert!(
                diags[0]
                    .message
                    .contains(&format!("`{kw}` must be followed by {expectation}")),
                "got: {}",
                diags[0].message
            );
        }
    }

    #[test]
    fn test_misspelled_geom() {
        // `ponit` stays an identifier child of the ejected ERROR; `pointt`
        // is re-anchored as a mapping after it.
        for (query, word) in [("DRAW ponit", "ponit"), ("DRAW pointt", "pointt")] {
            let diags = collect_diagnostics(&format!("SELECT a FROM t VISUALISE a AS x {query}"));
            assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
            assert!(
                diags[0].message.contains(&format!(
                    "Unknown geom type `{word}` — did you mean `point`?"
                )),
                "got: {}",
                diags[0].message
            );
            assert_eq!(diags[0].text.as_deref(), Some(word));
        }
    }

    #[test]
    fn test_misspelled_scale_type() {
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE a AS x SCALE x TYPE continuos");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("Unknown scale type `continuos` — did you mean `continuous`?"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_no_suggestion_for_distant_word() {
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE a AS x DRAW banana");
        assert!(
            diags.iter().all(|d| !d.message.contains("did you mean")),
            "got: {diags:?}"
        );
    }

    #[test]
    fn test_misspelled_summarise_scope() {
        let diags = collect_diagnostics("SELECT a FROM t TABULATE * SUMMARISE GRANDD MEAN OF a");
        assert_eq!(diags.len(), 1, "got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("Unknown summarise scope `GRANDD` — did you mean `grand`?"),
            "got: {}",
            diags[0].message
        );
        assert_eq!(diags[0].text.as_deref(), Some("GRANDD"));
    }

    // A SUMMARISE error with a valid scope is a different mistake: the probe
    // must leave it to the other diagnostics.
    #[test]
    fn test_summarise_scope_probe_declines_other_summarise_errors() {
        let diags = collect_diagnostics("SELECT a FROM t TABULATE * SUMMARISE GRAND MEAN a");
        assert!(
            diags.iter().all(|d| !d.message.contains("summarise scope")),
            "got: {diags:?}"
        );
    }

    #[test]
    fn test_misspelled_format_target() {
        let diags = collect_diagnostics("SELECT a FROM t TABULATE * FORMAT BODDY a");
        assert_eq!(diags.len(), 1, "got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("Unknown format target `BODDY` — did you mean `body`?"),
            "got: {}",
            diags[0].message
        );
        assert_eq!(diags[0].text.as_deref(), Some("BODDY"));
    }

    // Two columns without a comma: the first is no target near-miss, so the
    // probe declines.
    #[test]
    fn test_format_target_probe_declines_unrelated_format_errors() {
        let diags = collect_diagnostics("SELECT a, b FROM t TABULATE * FORMAT a b");
        assert!(
            diags.iter().all(|d| !d.message.contains("format target")),
            "got: {diags:?}"
        );
    }

    #[test]
    fn test_expected_list_excludes_visualise_only_clauses_in_tabulate() {
        let diags = collect_diagnostics("SELECT a FROM t TABULATE a TITLE main => 'x' foo");
        assert_eq!(diags.len(), 1, "got: {diags:?}");
        let msg = &diags[0].message;
        assert!(msg.starts_with("Expected"), "got: {msg}");
        for keyword in ["DRAW", "PLACE", "SCALE", "PROJECT"] {
            assert!(!msg.contains(keyword), "got: {msg}");
        }
    }

    #[test]
    fn test_expected_list_excludes_tabulate_only_clauses_in_visualise() {
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE a AS x DRAW point foo");
        assert_eq!(diags.len(), 1, "got: {diags:?}");
        let msg = &diags[0].message;
        assert!(msg.starts_with("Expected"), "got: {msg}");
        for keyword in ["SPAN", "FORMAT", "SUMMARISE"] {
            assert!(!msg.contains(keyword), "got: {msg}");
        }
    }

    // A missing OF breaks the SUMMARISE clause so badly that recovery
    // swallows the whole query; the stranded keyword names the mistake.
    #[test]
    fn test_clause_keyword_debris_names_the_unformed_clause() {
        let diags = collect_diagnostics("SELECT a FROM t TABULATE a SUMMARISE GRAND MEAN a");
        assert_eq!(diags.len(), 1, "got: {diags:?}");
        assert!(
            diags[0].message.contains("SUMMARISE requires an operation"),
            "got: {}",
            diags[0].message
        );
        assert_eq!(diags[0].text.as_deref(), Some("SUMMARISE"));
    }

    #[test]
    fn test_clause_keyword_debris_with_partial_clause_contents() {
        let diags = collect_diagnostics("SELECT a FROM t TABULATE a TITLE x");
        assert_eq!(diags.len(), 1, "got: {diags:?}");
        assert!(
            diags[0].message.contains("TITLE requires assignments"),
            "got: {}",
            diags[0].message
        );
    }

    // Keywords covered by a named node are text, not debris: `title` is a
    // column name here, so the report stays on the unformed SUMMARISE.
    #[test]
    fn test_clause_keyword_debris_skips_covered_keywords() {
        let diags = collect_diagnostics("SELECT a FROM t TABULATE a SUMMARISE GRAND MEAN title");
        assert!(
            diags[0].message.contains("SUMMARISE requires an operation"),
            "got: {}",
            diags[0].message
        );
    }

    // Same for keywords in the SQL portion: `span` is a column name.
    #[test]
    fn test_clause_keyword_debris_skips_sql_keywords() {
        let diags = collect_diagnostics("SELECT span FROM t TABULATE a SUMMARISE GRAND MEAN a");
        assert!(
            diags[0].message.contains("SUMMARISE requires an operation"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_misspellable_vocabularies_parse() {
        use crate::parser::builder::{parse_geom_type, parse_scale_type_identifier};
        for (_, label, names) in MISSPELLABLE_VALUES {
            for name in *names {
                let ok = match *label {
                    "geom type" => parse_geom_type(name).is_ok(),
                    "scale type" => parse_scale_type_identifier(name).is_ok(),
                    _ => unreachable!(),
                };
                assert!(ok, "{label} `{name}` no longer parses");
            }
        }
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

    // An ERROR opening a recovery-tainted clause has no parse state to
    // recover from siblings; the expected list comes from the clause's
    // post-keyword state instead.
    #[test]
    fn test_tainted_scale_clause_lists_scale_expectations() {
        let diags = collect_diagnostics(
            "SELECT * FROM t VISUALISE a AS x DRAW point SCALE TYPE continuous x",
        );
        assert_eq!(diags.len(), 1, "got: {diags:?}");
        assert!(
            diags[0].message.contains("a scale type")
                && diags[0].message.contains("an aesthetic name"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_tainted_draw_clause_lists_geom_type() {
        let diags = collect_diagnostics("SELECT * FROM t VISUALISE a AS x DRAW foo point");
        assert_eq!(diags.len(), 1, "got: {diags:?}");
        assert!(
            diags[0].message.contains("a geom type"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_tainted_scale_to_clause_lists_value_expectations() {
        let diags = collect_diagnostics(
            "SELECT * FROM t VISUALISE a AS x DRAW point SCALE x TO foo FROM [0, 1]",
        );
        assert!(!diags.is_empty());
        assert!(
            diags[0].message.contains("Expected"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_title_assignment_missing_arrow() {
        let diags =
            collect_diagnostics("SELECT a FROM t\nVISUALISE a AS x\nDRAW point\nTITLE foo 'x'");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("TITLE assignment `foo` requires `=>` before its value"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("'x'"));
        assert_eq!(d.line, 3);
    }

    #[test]
    fn test_title_assignment_missing_arrow_with_extra_word() {
        let diags = collect_diagnostics(
            "SELECT a FROM t\nVISUALISE a AS x\nDRAW point\nTITLE main foo 'x'",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("TITLE assignment `main` requires `=>`"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_setting_assignment_missing_arrow() {
        let diags =
            collect_diagnostics("SELECT a FROM t\nVISUALISE a AS x\nDRAW point SETTING size 2");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("SETTING assignment `size` requires `=>` before its value"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("2"));
        assert_eq!(d.line, 2);
    }

    #[test]
    fn test_scale_setting_assignment_missing_arrow() {
        let diags = collect_diagnostics(
            "SELECT a FROM t\nVISUALISE a AS x\nDRAW point\nSCALE x SETTING foo 2",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("SETTING assignment `foo` requires `=>`"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_setting_assignment_bare_value() {
        let diags = collect_diagnostics(
            "SELECT a FROM t\nVISUALISE a AS x\nDRAW point SETTING size => big",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("SETTING assignment `size` expects a literal value (found `big`)"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("big"));
        assert_eq!(d.line, 2);
    }

    #[test]
    fn test_setting_assignment_bare_value_in_list() {
        // First or later assignment in a comma list: same message, right
        // name. Recovery shapes differ between single-line and split
        // layouts; both are covered.
        for (query, name) in [
            (
                "SELECT a FROM t VISUALISE a AS x DRAW point SETTING size => big, opacity => 0.5",
                "size",
            ),
            (
                "SELECT a FROM t VISUALISE a AS x DRAW point SETTING opacity => 0.5, size => big",
                "size",
            ),
            (
                "SELECT a FROM t\nVISUALISE a AS x\nDRAW point SETTING size => big, opacity => 0.5",
                "size",
            ),
        ] {
            let diags = collect_diagnostics(query);
            assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
            assert!(
                diags[0].message.contains(&format!(
                    "SETTING assignment `{name}` expects a literal value"
                )),
                "got: {}",
                diags[0].message
            );
        }
    }

    #[test]
    fn test_label_assignment_missing_arrow() {
        let diags = collect_diagnostics(
            "SELECT a FROM t\nVISUALISE a AS x\nDRAW point\nSCALE x LABEL 'a' 'b'",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message.contains("Malformed LABEL assignment"),
            "got: {}",
            d.message
        );
        assert_eq!(d.line, 3);
    }

    #[test]
    fn test_label_assignment_null_name_missing_arrow() {
        // A NULL name ejects the whole query into a root ERROR; the stranded
        // aesthetic_name and value string still identify the broken LABEL.
        let diags = collect_diagnostics(
            "SELECT a FROM t VISUALISE a AS x DRAW point SCALE x LABEL NULL 'none'",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message.contains("Malformed LABEL assignment"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("NULL 'none'"));
        assert_eq!(d.column, 52);
    }

    #[test]
    fn test_label_assignment_unquoted_name() {
        let diags = collect_diagnostics(
            "SELECT a FROM t\nVISUALISE a AS x\nDRAW point\nSCALE x LABEL a => 'b'",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0].message.contains("Malformed LABEL assignment"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_title_assignment_unquoted_value() {
        let diags =
            collect_diagnostics("SELECT a FROM t\nVISUALISE a AS x\nDRAW point\nTITLE foo => x");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("TITLE assignment `foo` expects a string or NULL value"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_title_assignment_missing_arrow_mid_list() {
        let diags = collect_diagnostics(
            "SELECT a FROM t\nVISUALISE a AS x\nDRAW point\nTITLE main 'a', sub => 'b'",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("TITLE assignment `main` requires `=>`"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_setting_assignment_missing_arrow_mid_list() {
        let diags = collect_diagnostics(
            "SELECT a FROM t\nVISUALISE a AS x\nDRAW point SETTING size 2, alpha => 0.5",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("SETTING assignment `size` requires `=>`"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_label_assignment_broken_second_entry() {
        let diags = collect_diagnostics(
            "SELECT a FROM t\nVISUALISE a AS x\nDRAW point\nSCALE x LABEL 'a' => 'A', 'b' 'B'",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0].message.contains("Malformed LABEL assignment"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_label_assignment_in_format_clause() {
        let diags =
            collect_diagnostics("SELECT a FROM t\nTABULATE a FROM t\nFORMAT a LABEL 'x' 'y'");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0].message.contains("Malformed LABEL assignment"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_identifier_in_scale_from_array() {
        let diags = collect_diagnostics(
            "SELECT * FROM t VISUALISE a AS x DRAW point SCALE x FROM [0, foo]",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            !d.message.contains("not SQL expressions"),
            "an array element is not a column position, got: {}",
            d.message
        );
        assert!(
            d.message.contains("Expected") && d.message.contains("found `foo`"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("foo"));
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
            diags[0].message.contains("an aesthetic name"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_missing_span_over_column() {
        let diags = collect_diagnostics("TABULATE * FROM t SPAN G OVER");
        assert!(!diags.is_empty());
        assert!(
            diags[0].message.contains("a column name"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_missing_summarise_columns() {
        let diags = collect_diagnostics("TABULATE * FROM t SUMMARISE mean OF");
        assert!(!diags.is_empty());
        assert!(
            diags[0].message.contains("a column name"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_missing_spanner_id() {
        let diags = collect_diagnostics("TABULATE * FROM t SPAN a, b UNDER");
        assert!(!diags.is_empty());
        assert!(
            diags[0].message.contains("a spanner id"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_missing_project_type() {
        let diags = collect_diagnostics("SELECT * FROM t VISUALISE a AS x DRAW point PROJECT TO");
        assert!(!diags.is_empty());
        assert!(
            diags[0].message.contains("a coordinate type"),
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
    fn test_incomplete_mapping_clause() {
        for keyword in ["MAPPING", "REMAPPING"] {
            let source = format!("SELECT * FROM t VISUALISE a AS x DRAW point {keyword}");
            let diags = collect_diagnostics(&source);
            assert!(!diags.is_empty());
            assert!(
                diags[0]
                    .message
                    .contains(&format!("{keyword} requires mappings")),
                "got: {}",
                diags[0].message
            );
        }
    }

    #[test]
    fn test_incomplete_title_clause() {
        let diags = collect_diagnostics("SELECT * FROM t VISUALISE a AS x DRAW point TITLE");
        assert!(!diags.is_empty());
        assert!(
            diags[0].message.contains("TITLE requires assignments"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_tabulate_clause_after_visualise() {
        // Top-level ERROR shape: the keyword leads the tail.
        for tail in ["SPAN g OVER a", "FORMAT a"] {
            let source = format!("SELECT a FROM t VISUALISE a AS x DRAW point {tail}");
            let diags = collect_diagnostics(&source);
            let keyword = tail.split(' ').next().unwrap();
            assert!(
                diags[0]
                    .message
                    .contains(&format!("{keyword} is a TABULATE clause")),
                "got: {}",
                diags[0].message
            );
        }

        // Rolled-back shape: recovery swallowed the spec into an
        // in-statement ERROR — the keyword is still named and located.
        let diags =
            collect_diagnostics("SELECT a FROM t VISUALISE a AS x DRAW point SUMMARISE mean OF a");
        assert!(
            diags[0].message.contains("SUMMARISE is a TABULATE clause"),
            "got: {}",
            diags[0].message
        );
        assert_eq!((diags[0].line, diags[0].column), (0, 44));
    }

    #[test]
    fn test_visualise_clause_after_tabulate() {
        for tail in ["DRAW point", "PLACE x", "SCALE x"] {
            let source = format!("SELECT a FROM t TABULATE a {tail}");
            let diags = collect_diagnostics(&source);
            let keyword = tail.split(' ').next().unwrap();
            assert!(
                diags[0]
                    .message
                    .contains(&format!("{keyword} is a VISUALISE clause")),
                "got: {}",
                diags[0].message
            );
        }

        // Rolled-back shape: TABULATE can't close without a column
        // selection, so recovery wraps it into an in-statement ERROR.
        let diags = collect_diagnostics("SELECT a FROM t TABULATE a PROJECT TO polar");
        assert!(
            diags[0].message.contains("PROJECT is a VISUALISE clause"),
            "got: {}",
            diags[0].message
        );
        assert_eq!((diags[0].line, diags[0].column), (0, 27));
    }

    #[test]
    fn test_dangling_as() {
        // Head of a layer MAPPING: the ERROR is the AS itself.
        let diags =
            collect_diagnostics("SELECT a FROM t VISUALISE a AS x DRAW point MAPPING AS color");
        assert!(
            diags[0].message.contains("AS requires a column name"),
            "got: {}",
            diags[0].message
        );
        assert_eq!((diags[0].line, diags[0].column), (0, 52));

        // AS consumed as a column; the ERROR holds the aesthetic after it,
        // and the diagnostic points back at the AS.
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE AS x");
        assert!(
            diags[0].message.contains("AS requires a column name"),
            "got: {}",
            diags[0].message
        );
        assert_eq!((diags[0].line, diags[0].column), (0, 26));

        for source in [
            "SELECT a FROM t VISUALISE a AS x, AS y",
            "SELECT a FROM t VISUALISE a AS x DRAW point MAPPING a AS x, AS y",
            "SELECT a FROM t VISUALISE a AS x DRAW point REMAPPING AS y",
            "SELECT a FROM t TABULATE AS x",
        ] {
            let diags = collect_diagnostics(source);
            assert!(
                diags[0].message.contains("AS requires a column name"),
                "{source}: got: {}",
                diags[0].message
            );
        }
    }

    #[test]
    fn test_column_named_as_keeps_clause_hints() {
        // A trailing column literally named `as` must not steal the
        // incomplete-clause message.
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE a AS x, as DRAW");
        assert!(
            diags[0].message.contains("geom type"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_sql_side_error_is_left_to_the_reader() {
        // Broken SQL with a valid spec: no diagnostic, validation passes,
        // the reader reports the SQL error at execution.
        let source = "SELECT @@@ FROM t VISUALISE a AS x, b AS y DRAW point";
        assert!(collect_diagnostics(source).is_empty());
        assert!(SourceTree::new(source).unwrap().validate().is_empty());
    }

    #[test]
    fn test_multiline_locations() {
        // Positions are 0-based line/column of where the parse detected
        // the break: the ERROR's start, or the end of the keyword a
        // MISSING node follows.
        let diags = collect_diagnostics(
            "SELECT a FROM t\nVISUALISE a AS x\nDRAW point MAPPING b + 1 AS y\nSCALE",
        );
        assert_eq!(diags.len(), 2, "got: {diags:?}");
        assert_eq!((diags[0].line, diags[0].column), (2, 19));
        assert!(diags[0].message.contains("MAPPING entries"));
        assert_eq!((diags[1].line, diags[1].column), (3, 5));
        assert!(diags[1].message.contains("an aesthetic name"));

        let diags = collect_diagnostics("SELECT a, b\nFROM t\nVISUALISE a AS x\nDRAW");
        assert_eq!(diags.len(), 1, "got: {diags:?}");
        assert_eq!((diags[0].line, diags[0].column), (3, 0));
    }

    #[test]
    fn test_two_independent_mistakes_reported_in_source_order() {
        // collect() surfaces every mistake; validate() reports the first,
        // so fixing it reveals the next.
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE a + 1 AS x DRAW point SCALE");
        assert_eq!(diags.len(), 2, "got: {diags:?}");
        assert!(diags[0].message.contains("VISUALISE mappings"));
        assert_eq!((diags[0].line, diags[0].column), (0, 26));
        assert!(diags[1].message.contains("an aesthetic name"));
        assert_eq!((diags[1].line, diags[1].column), (0, 53));
    }

    #[test]
    fn test_independent_layer_errors_each_reported() {
        let diags = collect_diagnostics(
            "SELECT a, b FROM t VISUALISE a AS x DRAW point MAPPING sum(a) AS y DRAW line MAPPING sum(b) AS y",
        );
        assert_eq!(diags.len(), 2, "got: {diags:?}");
        assert!(diags[0].message.contains("MAPPING entries"));
        assert_eq!((diags[0].line, diags[0].column), (0, 58));
        assert!(diags[1].message.contains("MAPPING entries"));
        assert_eq!((diags[1].line, diags[1].column), (0, 88));
    }

    #[test]
    fn test_single_mistake_does_not_cascade() {
        // One mistake yields one diagnostic: recovery merges the
        // downstream text into the same error rather than manufacturing
        // further errors at it.
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE AS x DRAW point");
        assert_eq!(diags.len(), 1, "got: {diags:?}");

        let diags = collect_diagnostics("SELECT a FROM t VISUALISE AS x DRAW point SCALE");
        assert_eq!(diags.len(), 1, "got: {diags:?}");
    }

    #[test]
    fn test_sql_error_after_complete_statement_is_still_diagnosed() {
        // Trailing junk past a complete statement is not part of the SQL
        // portion and keeps its diagnostic.
        let diags = collect_diagnostics("SELECT a FROM t VISUALISE a AS x DRAW point; SELECT @@@");
        assert!(!diags.is_empty(), "expected a diagnostic");
    }

    #[test]
    fn test_expression_heading_mapping_list() {
        let diags = collect_diagnostics(
            "SELECT t, v FROM data VISUALISE date_trunc('day', t) AS x, v AS y DRAW line",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("VISUALISE mappings must be column names"),
            "got: {}",
            d.message
        );
        // Points at the identifier that headed the expression.
        assert_eq!(d.text.as_deref(), Some("date_trunc"));
    }

    #[test]
    fn test_expression_after_valid_mappings() {
        let diags = collect_diagnostics(
            "SELECT a, n FROM t VISUALISE a AS x, CAST(n AS VARCHAR) AS fill DRAW bar",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("VISUALISE mappings must be column names"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("CAST"));
    }

    #[test]
    fn test_infix_expression_in_column_selection() {
        let diags = collect_diagnostics("SELECT a, b FROM t TABULATE a + b");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("TABULATE column selections must be column names"),
            "got: {}",
            d.message
        );
    }

    #[test]
    fn test_expression_in_format_columns() {
        let diags = collect_diagnostics(
            "SELECT * FROM s\nTABULATE * FROM t\nFORMAT date_trunc('day', t) SETTING digits => 2",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message.contains("FORMAT columns must be column names"),
            "got: {}",
            d.message
        );
        // Anchored at the expression head in the FORMAT list, not at the
        // wildcard column selection.
        assert_eq!(d.text.as_deref(), Some("date_trunc"));
        assert_eq!(d.line, 2);
    }

    #[test]
    fn test_expression_in_span_columns_mid_list() {
        let diags = collect_diagnostics("SELECT * FROM s TABULATE * FROM t SPAN s OVER a, sum(b)");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message.contains("SPAN columns must be column names"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("sum"));
    }

    #[test]
    fn test_infix_expression_in_format_columns() {
        let diags = collect_diagnostics(
            "SELECT * FROM s TABULATE * FROM t FORMAT a + 1 SETTING digits => 2",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message.contains("FORMAT columns must be column names"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("+ 1"));
    }

    #[test]
    fn test_expression_in_facet_columns() {
        let diags =
            collect_diagnostics("SELECT * FROM s VISUALISE a AS x DRAW point FACET sum(g) BY h");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message.contains("FACET columns must be column names"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("sum"));
    }

    #[test]
    fn test_expression_in_partition_by() {
        let diags =
            collect_diagnostics("SELECT * FROM s VISUALISE a AS x DRAW point PARTITION BY sum(g)");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("PARTITION BY columns must be column names"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("sum"));
    }

    #[test]
    fn test_expression_trailing_after_summarise() {
        let diags =
            collect_diagnostics("SELECT * FROM s TABULATE * FROM t SUMMARISE mean OF a + 1");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message.contains("SUMMARISE columns must be column names"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("+ 1"));
    }

    #[test]
    fn test_trailing_junk_is_not_a_mapping_expression() {
        let diags = collect_diagnostics("SELECT * FROM t VISUALISE DRAW point BLARG");
        assert!(!diags.is_empty());
        assert!(
            !diags[0].message.contains("not SQL expressions"),
            "trailing junk should not get the expression message, got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_expression_in_layer_mapping() {
        let diags = collect_diagnostics(
            "SELECT * FROM t VISUALISE a AS x DRAW point MAPPING sum(b) AS color",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message.contains("MAPPING entries must be column names"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("(b)"));
    }

    #[test]
    fn test_infix_expression_heading_layer_mapping() {
        let diags = collect_diagnostics(
            "SELECT * FROM t VISUALISE a AS x DRAW point MAPPING a + 1 AS color",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message.contains("MAPPING entries must be column names"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("a +"));
    }

    #[test]
    fn test_infix_expression_in_layer_mapping_mid_list() {
        let diags = collect_diagnostics(
            "SELECT * FROM t VISUALISE a AS x DRAW point MAPPING a, b + 1 AS color",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        // Names the layer clause, not the global VISUALISE mappings.
        assert!(
            d.message.contains("MAPPING entries must be column names"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("b +"));
    }

    #[test]
    fn test_expression_in_remapping() {
        let diags = collect_diagnostics(
            "SELECT * FROM t VISUALISE a AS x DRAW point REMAPPING sum(b) AS color",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message.contains("REMAPPING entries must be column names"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("(b)"));
    }

    #[test]
    fn test_sql_after_from_is_not_a_list_expression() {
        let diags = collect_diagnostics("VISUALISE FROM a JOIN b ON a.k = b.k DRAW point");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            !d.message.contains("not SQL expressions"),
            "FROM-source SQL should not get the column-name message, got: {}",
            d.message
        );
        assert!(
            d.message
                .contains("VISUALISE FROM takes a single source name"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("a JOIN b ON a.k = b.k"));
    }

    #[test]
    fn test_from_comma_list() {
        let diags = collect_diagnostics("SELECT * FROM t VISUALISE FROM a, b DRAW point");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("VISUALISE FROM takes a single source name"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("a, b"));
    }

    #[test]
    fn test_from_alias() {
        let diags = collect_diagnostics("SELECT * FROM t VISUALISE FROM tbl AS t DRAW point");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("VISUALISE FROM takes a single source name"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("AS t"));
    }

    #[test]
    fn test_from_tabulate_join() {
        let diags = collect_diagnostics("SELECT * FROM t TABULATE * FROM a JOIN b ON a.k = b.k");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("TABULATE FROM takes a single source name"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_from_broken_dotted_name() {
        // `= v.k` chokes the dotted-name recovery: the ERROR nests inside
        // the source's qualified_name.
        let diags = collect_diagnostics("SELECT * FROM t VISUALISE FROM u.k = v.k DRAW point");
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("VISUALISE FROM takes a single source name"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("= v.k"));
    }

    #[test]
    fn test_layer_from_comma_list() {
        let diags = collect_diagnostics(
            "SELECT * FROM t VISUALISE a AS x DRAW point MAPPING b AS color FROM u, v",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        let d = &diags[0];
        assert!(
            d.message
                .contains("A layer's FROM takes a single source name"),
            "got: {}",
            d.message
        );
        assert_eq!(d.text.as_deref(), Some("u, v"));
    }

    #[test]
    fn test_layer_from_join() {
        let diags = collect_diagnostics(
            "SELECT * FROM t VISUALISE a AS x DRAW point MAPPING b AS color FROM u JOIN v ON u.k = v.k",
        );
        assert!(!diags.is_empty());
        // The break and the choked dotted-name recovery both point at FROM.
        for d in &diags {
            assert!(
                d.message
                    .contains("A layer's FROM takes a single source name"),
                "got: {}",
                d.message
            );
        }
    }

    #[test]
    fn test_layer_mapping_list_error_is_not_a_from_error() {
        // An expression in the mapping list of a layer that also has a
        // FROM keeps the column-name message.
        let diags = collect_diagnostics(
            "SELECT * FROM t VISUALISE a AS x DRAW point MAPPING sum(b) AS color FROM u",
        );
        assert_eq!(diags.len(), 1, "expected one diagnostic, got: {diags:?}");
        assert!(
            diags[0]
                .message
                .contains("MAPPING entries must be column names"),
            "got: {}",
            diags[0].message
        );
    }

    #[test]
    fn test_bare_word_in_column_list_is_not_an_expression() {
        let diags = collect_diagnostics(
            "SELECT * FROM s TABULATE * FROM t FORMAT a BLARG SETTING digits => 2",
        );
        assert!(!diags.is_empty());
        assert!(
            !diags[0].message.contains("not SQL expressions"),
            "a stray word should not get the expression message, got: {}",
            diags[0].message
        );
    }
}
