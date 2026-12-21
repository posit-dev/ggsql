//! Tree-sitter source tree wrapper with declarative query support.
//!
//! The `SourceTree` struct wraps a tree-sitter parse tree along with the source text
//! and language, providing high-level query operations for tree traversal and text extraction.

use crate::{GgsqlError, Result};
use tree_sitter::{Language, Node, Parser, Query, QueryCursor, StreamingIterator, Tree};

/// The source tree - holds a parsed syntax tree, source text, and language together.
/// Like Yggdrasil, it connects all parsing operations with a single root.
#[derive(Debug)]
pub struct SourceTree {
    pub tree: Tree,
    pub source: String,
    pub language: Language,
}

/// Strip a trailing statement terminator (`;`) from SQL text. Some backends
/// (e.g. Presto/Trino) reject a terminator sent as part of the statement.
fn strip_trailing_terminator(sql: &str) -> &str {
    let trimmed = sql.trim_end();
    match trimmed.strip_suffix(';') {
        Some(rest) => rest.trim_end(),
        None => trimmed,
    }
}

impl SourceTree {
    /// Parse source and create a new SourceTree
    pub fn new(source: impl Into<String>) -> Result<Self> {
        let source = source.into();
        let language = tree_sitter_ggsql::language();

        let mut parser = Parser::new();
        parser
            .set_language(&language)
            .map_err(|e| GgsqlError::internal(format!("Failed to set language: {}", e)))?;

        let tree = parser
            .parse(&source, None)
            .ok_or_else(|| GgsqlError::parse("Failed to parse query".to_string()))?;

        Ok(Self {
            tree,
            source,
            language,
        })
    }

    // (row, column) of a byte offset, both 0-based, column in bytes —
    // matching tree-sitter's Point.
    pub(crate) fn position_at(&self, byte: usize) -> (usize, usize) {
        let mut row = 0;
        let mut row_start = 0;
        for (i, b) in self.source.bytes().enumerate() {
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

    // Reject ambiguous double-FROM: `FROM a VISUALISE FROM b …` has two
    // data sources for one statement. Runs in validate() (not new()) so
    // that all error-tree checks have a single entry point; a clean-parse
    // double-FROM must therefore be checked before the has_error() early
    // return.
    fn check_no_double_from(&self) -> Result<()> {
        let root = self.root();
        let has_sql_from = self
            .find_node(&root, "(sql_statement (from_statement) @stmt)")
            .is_some();
        // single_source_from is shared by visualise_statement and
        // tabulate_statement, so this covers both `FROM a VISUALISE FROM b`
        // and `FROM a TABULATE FROM b` in one check.
        let stmt_from = self.find_node(&root, "(single_source_from) @t");
        if let (true, Some(node)) = (has_sql_from, stmt_from) {
            return Err(node.error_at(
                "Query has two FROM clauses (one before VISUALISE/TABULATE and one after). \
                 Use only one.",
            ));
        }
        Ok(())
    }

    /// Validate the parse tree, returning its parse errors in source
    /// order — empty when valid. Capped at three: enough to show
    /// independent mistakes without recovery noise. The check_* special
    /// cases short-circuit with their single error.
    pub fn validate(&self) -> Vec<GgsqlError> {
        if let Err(e) = self.check_no_double_from() {
            return vec![e];
        }

        let root = self.tree.root_node();
        if !root.has_error() {
            return Vec::new();
        }
        if let Err(e) = self
            .check_tabulate_from()
            .and_then(|()| self.check_dead_clauses())
        {
            return vec![e];
        }
        // SQL-side errors yield no diagnostics; the reader reports them at
        // execution.
        crate::parser::diagnostics::collect(self)
            .into_iter()
            .take(3)
            .collect()
    }

    // `TABULATE FROM t`: FROM can't open a column selection. Recovery
    // either wraps FROM in an ERROR (the real source parsing as the
    // selection) or lexes FROM as a column name, stranding the source in a
    // top-level ERROR right after the statement.
    fn check_tabulate_from(&self) -> Result<()> {
        let root = self.root();
        let node = self
            .find_node(&root, "(tabulate_statement (ERROR (bare_identifier) @col))")
            .or_else(|| {
                self.find_nodes(
                    &root,
                    "(query (tabulate_statement (column_selection (mapping_list . (mapping_element (implicit_mapping (identifier (bare_identifier) @col)))))) . (ERROR))",
                )
                .into_iter()
                .find(|node| {
                    // `from` is a legitimate column name when the statement
                    // has a FROM of its own.
                    let mut stmt = *node;
                    while stmt.kind() != "tabulate_statement" {
                        stmt = match stmt.parent() {
                            Some(parent) => parent,
                            None => return false,
                        };
                    }
                    let mut cursor = stmt.walk();
                    let has_from = stmt
                        .named_children(&mut cursor)
                        .any(|c| c.kind() == "single_source_from");
                    !has_from
                })
            })
            .filter(|n| self.get_text(n).eq_ignore_ascii_case("from"));
        if let Some(node) = node {
            return Err(node.error_at("TABULATE needs a column selection before FROM. Did you mean `TABULATE * FROM ...`?"));
        }
        Ok(())
    }

    /// Recognise pre-rename spellings in an error tree and name their
    /// replacements.
    fn check_dead_clauses(&self) -> Result<()> {
        let root = self.root();
        // `LABEL ...` as a clause (now TITLE) and `RENAMING` as a
        // SCALE/FORMAT subclause (now LABEL) each land in an ERROR node
        // headed by the old keyword.
        for node in self.find_nodes(&root, "(ERROR . (bare_identifier) @kw)") {
            let text = self.get_text(&node);
            if text.eq_ignore_ascii_case("label") {
                return Err(
                    node.error_at("The LABEL clause is now TITLE — use `TITLE main => '...'`")
                );
            }
            if text.eq_ignore_ascii_case("renaming") {
                return Err(node.error_at(
                    "The RENAMING subclause is now LABEL — use `LABEL 'value' => 'display'`",
                ));
            }
        }
        Ok(())
    }

    /// Get the root node
    pub fn root(&self) -> Node<'_> {
        self.tree.root_node()
    }

    /// Extract text from a node
    pub fn get_text(&self, node: &Node) -> String {
        self.source[node.start_byte()..node.end_byte()].to_string()
    }

    /// Find all nodes matching a tree-sitter query
    pub fn find_nodes<'b>(&self, node: &Node<'b>, query_source: &str) -> Vec<Node<'b>> {
        let query = match Query::new(&self.language, query_source) {
            Ok(q) => q,
            Err(_) => return Vec::new(),
        };

        let mut cursor = QueryCursor::new();
        let mut matches = cursor.matches(&query, *node, self.source.as_bytes());

        let mut results = Vec::new();
        while let Some(match_result) = matches.next() {
            for capture in match_result.captures {
                results.push(capture.node);
            }
        }
        results
    }

    /// Find first node matching query
    pub fn find_node<'b>(&self, node: &Node<'b>, query_source: &str) -> Option<Node<'b>> {
        let query = match Query::new(&self.language, query_source) {
            Ok(q) => q,
            Err(_) => return None,
        };

        let mut cursor = QueryCursor::new();
        let mut matches = cursor.matches(&query, *node, self.source.as_bytes());

        // Return the first capture immediately without collecting all results
        if let Some(match_result) = matches.next() {
            if let Some(capture) = match_result.captures.first() {
                return Some(capture.node);
            }
        }
        None
    }

    /// Find first node text matching query
    pub fn find_text(&self, node: &Node, query: &str) -> Option<String> {
        self.find_node(node, query).map(|n| self.get_text(&n))
    }

    /// Find all node texts matching query
    pub fn find_texts(&self, node: &Node, query: &str) -> Vec<String> {
        self.find_nodes(node, query)
            .iter()
            .map(|n| self.get_text(n))
            .collect()
    }

    /// The first VISUALISE or TABULATE statement node, whichever comes first.
    /// `None` if the query has neither.
    ///
    /// This is the statement `Reader::execute()`'s dispatch actually resolves
    /// — it always acts on the first top-level `Spec`, of whichever kind — so
    /// it is also the only statement `extract_sql`'s FROM-injection should
    /// ever look inside. `pub(crate)` for `execute::table::build_table_sql`,
    /// which scopes its own `TABULATE FROM` lookup the same way.
    pub(crate) fn first_stmt<'b>(&self, root: &Node<'b>) -> Option<Node<'b>> {
        let viz = self.find_node(root, "(visualise_statement) @viz");
        let tab = self.find_node(root, "(tabulate_statement) @tab");
        match (viz, tab) {
            (Some(a), Some(b)) => Some(if a.start_byte() <= b.start_byte() {
                a
            } else {
                b
            }),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    /// Extract the SQL portion of the query (before VISUALISE/TABULATE).
    ///
    /// Two rewrites happen here so the returned SQL is always something a
    /// plain SQL reader can execute:
    ///
    /// - DuckDB-style FROM-first: the grammar parses bare `FROM t` as a
    ///   `from_statement`. Each such statement is rewritten by prepending
    ///   `SELECT * ` — so `FROM sales VISUALISE …` becomes
    ///   `SELECT * FROM sales`.
    /// - `VISUALISE FROM <source>` / `TABULATE FROM <source>`: the FROM
    ///   appears on the statement itself rather than as SQL. We append
    ///   `SELECT * FROM <source>` to the SQL so the reader sees an
    ///   executable query. Plots and tables share this extraction exactly —
    ///   the only difference between them is that a table has no per-layer
    ///   granular sources to also account for.
    ///
    /// Returns `None` if there's no SQL portion and no FROM (on either
    /// VISUALISE or TABULATE) to inject. The ambiguous double-FROM case
    /// (`FROM a VISUALISE FROM b …`) is rejected by `validate()`, so any
    /// validated tree reaching here has at most one of the two FROMs.
    pub fn extract_sql(&self) -> Option<String> {
        let root = self.root();

        // The statement `Reader::execute()` will actually resolve — the only
        // one a FROM belonging to some *other*, later statement should ever
        // be allowed to feed into.
        let Some(first_stmt) = self.first_stmt(&root) else {
            // Neither VISUALISE nor TABULATE at all - return entire source as SQL
            return Some(strip_trailing_terminator(&self.source).to_string());
        };

        // Find sql_portion node and extract its text
        let sql_portion_node = self.find_node(&root, "(sql_portion) @sql");
        let mut sql_text = sql_portion_node
            .map(|node| self.get_text(&node))
            .unwrap_or_default();

        // DuckDB-style FROM-first: the grammar recognizes bare `FROM t` as an
        // sql_statement variant. Rewrite each such occurrence by prepending
        // `SELECT * `.
        if let Some(sql_portion) = sql_portion_node {
            let from_stmts = self.find_nodes(&sql_portion, "(from_statement) @from_stmt");
            if !from_stmts.is_empty() {
                let portion_start = sql_portion.start_byte();
                let portion_end = sql_portion.end_byte();
                let mut stmts: Vec<Node> = from_stmts;
                stmts.sort_by_key(|n| n.start_byte());
                let mut out = String::with_capacity(sql_text.len() + stmts.len() * 9);
                let mut cursor = portion_start;
                for stmt in stmts {
                    let s = stmt.start_byte();
                    out.push_str(&self.source[cursor..s]);
                    out.push_str("SELECT * ");
                    cursor = s;
                }
                out.push_str(&self.source[cursor..portion_end]);
                sql_text = out;
            }
        }

        // VISUALISE FROM <source> / TABULATE FROM <source>: append
        // "SELECT * FROM <source>". Explicitly anchored to both statement
        // kinds (rather than a bare `(single_source_from …)`) so this can't
        // silently start matching some unrelated future use of
        // single_source_from — today it's only ever a child of one of these
        // two, but this doesn't rely on that staying true.
        //
        // Scoped to `first_stmt` specifically, not `root`: a query can have
        // several VISUALISE/TABULATE statements (interleaved, even), and only
        // the first one is ever actually resolved. Searching the whole tree
        // here would let a *later* statement's FROM leak into the one being
        // resolved — e.g. `TABULATE VISUALISE FROM sales DRAW point` would
        // silently pick up the VISUALISE's `FROM sales` for the source-less
        // TABULATE instead of correctly reporting no data source.
        let stmt_from = self.find_text(
            &first_stmt,
            r#"
                [
                  (visualise_statement (single_source_from source: (_) @source))
                  (tabulate_statement (single_source_from source: (_) @source))
                ]
            "#,
        );

        if let Some(from_identifier) = stmt_from {
            // Keep a trailing `;` here: it separates the existing
            // statement(s) from the appended SELECT.
            let result = if sql_text.trim().is_empty() {
                format!("SELECT * FROM {}", from_identifier)
            } else {
                format!("{} SELECT * FROM {}", sql_text.trim(), from_identifier)
            };
            Some(result)
        } else {
            let trimmed = strip_trailing_terminator(&sql_text);
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
    }

    /// Extract the `Spec` portion of the query — the VISUALISE/TABULATE
    /// statement(s), from whichever comes first onwards.
    pub fn extract_spec(&self) -> Option<String> {
        let root = self.root();

        let spec_start = self.first_stmt(&root)?.start_byte();

        // Extract spec text from first VISUALISE/TABULATE onwards
        let spec_text = &self.source[spec_start..];
        Some(spec_text.trim().to_string())
    }

    /// Whether the subtree rooted at `node` contains a node of one of the
    /// given kinds. A recursive kind walk; compiles no `tree_sitter::Query`.
    pub fn has_node(&self, node: &Node, kinds: &[&str]) -> bool {
        if kinds.contains(&node.kind()) {
            return true;
        }
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if self.has_node(&child, kinds) {
                return true;
            }
        }
        false
    }

    /// Whether the query contains a Spec (a VISUALISE or TABULATE clause).
    pub fn has_spec(&self) -> bool {
        self.has_node(
            &self.tree.root_node(),
            &["visualise_statement", "tabulate_statement"],
        )
    }
}

/// A parse error located at a node's span. A missing node has zero width,
/// so it produces a point location.
pub(crate) trait NodeErrorExt {
    fn error_at(&self, message: impl Into<String>) -> GgsqlError;
}

impl NodeErrorExt for Node<'_> {
    fn error_at(&self, message: impl Into<String>) -> GgsqlError {
        GgsqlError::parse_location(
            message,
            self.start_position().row..self.end_position().row + 1,
            self.start_position().column..self.end_position().column,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod dead_clauses {
        use super::*;

        fn validate_error(query: &str) -> String {
            match SourceTree::new(query)
                .unwrap()
                .validate()
                .into_iter()
                .next()
            {
                Some(GgsqlError::ParseError(msg, _)) => msg,
                other => panic!("expected ParseError, got: {:?}", other.is_none()),
            }
        }

        #[test]
        fn test_errors_carry_node_locations() {
            let query = "SELECT a FROM t VISUALISE a AS x DRAW point LABEL main => 'hi'";
            let Some(GgsqlError::ParseError(_, ctx)) = SourceTree::new(query)
                .unwrap()
                .validate()
                .into_iter()
                .next()
            else {
                panic!("expected ParseError");
            };
            let loc = ctx.location.expect("error should be located");
            // The error spans the dead LABEL keyword.
            assert_eq!(loc.line, 0..1);
            assert_eq!(
                loc.column.start,
                query.find("LABEL").expect("LABEL in query")
            );
            assert_eq!(loc.column.end - loc.column.start, "LABEL".len());
        }

        #[test]
        fn test_old_label_clause() {
            let msg =
                validate_error("SELECT a FROM t VISUALISE a AS x DRAW point LABEL main => 'hi'");
            assert!(msg.contains("LABEL clause is now TITLE"), "got: {}", msg);

            let msg =
                validate_error("SELECT a FROM t VISUALISE a AS x DRAW point label main => 'hi'");
            assert!(msg.contains("LABEL clause is now TITLE"), "got: {}", msg);
        }

        #[test]
        fn test_old_renaming_subclause() {
            let msg = validate_error(
                "SELECT a FROM t VISUALISE a AS x DRAW point SCALE y RENAMING 'a' => 'A'",
            );
            assert!(
                msg.contains("RENAMING subclause is now LABEL"),
                "got: {}",
                msg
            );

            let msg = validate_error(
                "SELECT a FROM t VISUALISE a AS x DRAW point SCALE CONTINUOUS y TO viridis RENAMING 'a' => 'A'",
            );
            assert!(
                msg.contains("RENAMING subclause is now LABEL"),
                "got: {}",
                msg
            );

            let msg = validate_error("SELECT a FROM t TABULATE a FORMAT a RENAMING 'x' => 'y'");
            assert!(
                msg.contains("RENAMING subclause is now LABEL"),
                "got: {}",
                msg
            );
        }
    }

    fn validate_error_with_location(query: &str) -> (String, Option<crate::Location>) {
        match SourceTree::new(query)
            .unwrap()
            .validate()
            .into_iter()
            .next()
        {
            Some(GgsqlError::ParseError(msg, ctx)) => (msg, ctx.location),
            other => panic!("expected ParseError, got: {:?}", other.is_none()),
        }
    }

    #[test]
    fn test_visualise_expression_not_recognized() {
        let (msg, loc) = validate_error_with_location(
            "SELECT t, v FROM data VISUALISE date_trunc('day', t) AS x, v AS y DRAW line",
        );
        assert!(
            msg.contains("VISUALISE mappings must be column names"),
            "got: {}",
            msg
        );
        assert!(loc.is_some(), "error should be located");
    }

    #[test]
    fn test_tabulate_expression_not_recognized() {
        let (msg, loc) = validate_error_with_location("SELECT a, b FROM t TABULATE a + b");
        assert!(
            msg.contains("TABULATE column selections must be column names"),
            "got: {}",
            msg
        );
        assert!(loc.is_some(), "error should be located");
    }

    #[test]
    fn test_validate_reports_errors_in_source_order() {
        let errors = SourceTree::new("SELECT a FROM t VISUALISE a + 1 AS x DRAW point SCALE")
            .unwrap()
            .validate();
        assert_eq!(errors.len(), 2, "got: {errors:?}");
        assert!(errors[0].contains("VISUALISE mappings"));
    }

    #[test]
    fn test_sql_side_error_passes_validation() {
        // Broken SQL with a recovered spec: the reader reports the error at
        // execution.
        assert!(
            SourceTree::new("SELECT @@@ FROM t VISUALISE a AS x, b AS y DRAW point")
                .unwrap()
                .validate()
                .is_empty()
        );
    }

    #[test]
    fn test_extract_sql_simple() {
        let query = "SELECT * FROM data VISUALISE  DRAW point MAPPING x AS x, y AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert_eq!(sql, "SELECT * FROM data");

        let viz = tree.extract_spec().unwrap();
        assert!(viz.starts_with("VISUALISE"));
        assert!(viz.contains("DRAW point"));
    }

    #[test]
    fn test_extract_sql_case_insensitive() {
        let query = "SELECT * FROM data visualise x, y DRAW point";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert_eq!(sql, "SELECT * FROM data");

        let viz = tree.extract_spec().unwrap();
        assert!(viz.starts_with("visualise"));
    }

    #[test]
    fn test_extract_sql_preserves_jinja_ref() {
        let query = "SELECT order_date, region, revenue FROM {{ ref('fct_orders') }}\nVISUALISE order_date AS x, revenue AS y, region AS color\nDRAW point";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert_eq!(
            sql,
            "SELECT order_date, region, revenue FROM {{ ref('fct_orders') }}"
        );
    }

    #[test]
    fn test_extract_sql_no_visualise() {
        let query = "SELECT * FROM data WHERE x > 5";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert_eq!(sql, query);

        let viz = tree.extract_spec();
        assert!(viz.is_none());
    }

    #[test]
    fn test_extract_sql_strips_trailing_semicolon() {
        // Backends like Presto/Trino reject a terminator sent with the SQL
        let query = "SELECT * FROM data WHERE x > 5;";
        let tree = SourceTree::new(query).unwrap();
        assert_eq!(
            tree.extract_sql().unwrap(),
            "SELECT * FROM data WHERE x > 5"
        );

        let query = "SELECT * FROM data WHERE x > 5;  \n";
        let tree = SourceTree::new(query).unwrap();
        assert_eq!(
            tree.extract_sql().unwrap(),
            "SELECT * FROM data WHERE x > 5"
        );

        // Between SQL and VISUALISE the grammar already consumes the `;`,
        // but the sql_portion text can still carry one
        let query = "SELECT * FROM data; VISUALISE x AS x DRAW point";
        let tree = SourceTree::new(query).unwrap();
        assert_eq!(tree.extract_sql().unwrap(), "SELECT * FROM data");

        // A `;` inside a string literal is not a terminator
        let query = "SELECT ';' FROM data";
        let tree = SourceTree::new(query).unwrap();
        assert_eq!(tree.extract_sql().unwrap(), query);
    }

    #[test]
    fn test_extract_sql_visualise_from_no_sql() {
        let query = "VISUALISE FROM mtcars  DRAW point MAPPING mpg AS x, hp AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        // Should inject SELECT * FROM mtcars
        assert_eq!(sql, "SELECT * FROM mtcars");

        let viz = tree.extract_spec().unwrap();
        assert!(viz.starts_with("VISUALISE FROM mtcars"));
    }

    #[test]
    fn test_extract_sql_tabulate_from_matches_bare_select() {
        // TABULATE FROM <source> and SELECT * FROM <source> TABULATE should
        // extract to the identical SQL, the same equivalence VISUALISE FROM
        // already has with a bare SELECT.
        let from_only = SourceTree::new("TABULATE * FROM ggsql:penguins").unwrap();
        let select_then_tabulate =
            SourceTree::new("SELECT * FROM ggsql:penguins TABULATE *").unwrap();

        assert_eq!(
            from_only.extract_sql().unwrap(),
            select_then_tabulate.extract_sql().unwrap()
        );
        assert_eq!(
            from_only.extract_sql().unwrap(),
            "SELECT * FROM ggsql:penguins"
        );
    }

    #[test]
    fn test_extract_sql_does_not_borrow_a_later_statements_from() {
        // A source-less TABULATE followed by an unrelated VISUALISE FROM must
        // not pick up the VISUALISE's FROM — extract_sql is scoped to the
        // first statement (the one Reader::execute() actually resolves), not
        // the whole tree.
        let tree = SourceTree::new("TABULATE * VISUALISE FROM sales DRAW point").unwrap();
        assert_eq!(tree.extract_sql(), None);

        // Same in the other order: a source-less VISUALISE must not borrow a
        // later TABULATE's FROM either.
        let tree = SourceTree::new("VISUALISE DRAW point TABULATE * FROM sales").unwrap();
        assert_eq!(tree.extract_sql(), None);
    }

    #[test]
    fn test_extract_sql_visualise_from_jinja_ref() {
        let query = "VISUALISE FROM {{ ref('fct_orders') }} DRAW point MAPPING x AS x, y AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert_eq!(sql, "SELECT * FROM {{ ref('fct_orders') }}");

        let viz = tree.extract_spec().unwrap();
        assert!(viz.starts_with("VISUALISE FROM {{ ref('fct_orders') }}"));
    }

    #[test]
    fn test_extract_sql_visualise_from_with_cte() {
        let query =
            "WITH cte AS (SELECT * FROM x) VISUALISE FROM cte DRAW point MAPPING a AS x, b AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        // Should inject SELECT * FROM cte after the WITH
        assert!(sql.contains("WITH cte AS (SELECT * FROM x)"));
        assert!(sql.contains("SELECT * FROM cte"));

        let viz = tree.extract_spec().unwrap();
        assert!(viz.starts_with("VISUALISE FROM cte"));
    }

    #[test]
    fn test_extract_sql_visualise_from_after_create() {
        let query = "CREATE TABLE x AS SELECT 1; VISUALISE FROM x";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert!(sql.contains("CREATE TABLE x AS SELECT 1;"));
        assert!(sql.contains("SELECT * FROM x"));

        let viz = tree.extract_spec().unwrap();
        assert!(viz.starts_with("VISUALISE FROM x"));

        // Without semicolon, the visualise statement should also be recognised
        let query2 = "CREATE TABLE x AS SELECT 1 VISUALISE FROM x";
        let tree2 = SourceTree::new(query2).unwrap();

        let sql2 = tree2.extract_sql().unwrap();
        assert!(sql2.contains("CREATE TABLE x AS SELECT 1"));
        assert!(sql2.contains("SELECT * FROM x"));

        let viz2 = tree2.extract_spec().unwrap();
        assert!(viz2.starts_with("VISUALISE FROM x"));
    }

    #[test]
    fn test_extract_sql_visualise_from_after_insert() {
        let query = "INSERT INTO x VALUES (1) VISUALISE FROM x DRAW";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert!(sql.contains("INSERT"));

        let viz = tree.extract_spec().unwrap();
        assert!(viz.contains("DRAW"));
    }

    #[test]
    fn test_extract_sql_no_injection_with_select() {
        let query = "SELECT * FROM x VISUALISE DRAW point MAPPING a AS x, b AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        // Should NOT inject anything - just extract SQL normally
        assert_eq!(sql, "SELECT * FROM x");
        assert!(!sql.contains("SELECT * FROM SELECT")); // Make sure we didn't double-inject
    }

    // ========================================================================
    // FROM-first (DuckDB-style) tests
    // ========================================================================

    #[test]
    fn test_extract_sql_from_first_simple() {
        let query = "FROM mtcars VISUALISE DRAW point MAPPING mpg AS x, hp AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert!(sql.contains("SELECT * FROM mtcars"));

        let viz = tree.extract_spec().unwrap();
        assert!(viz.starts_with("VISUALISE"));
    }

    #[test]
    fn test_extract_sql_from_first_with_where() {
        let query = "FROM sales WHERE year = 2024 VISUALISE DRAW point MAPPING x AS x, y AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert!(sql.contains("SELECT * FROM sales WHERE year = 2024"));
    }

    #[test]
    fn test_extract_sql_from_first_with_cte() {
        let query =
            "WITH cte AS (SELECT * FROM x) FROM cte VISUALISE DRAW point MAPPING a AS x, b AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert!(sql.contains("WITH cte AS (SELECT * FROM x)"));
        assert!(sql.contains("SELECT * FROM cte"));
    }

    #[test]
    fn test_extract_sql_from_first_after_create() {
        let query =
            "CREATE TABLE x AS SELECT 1; FROM x VISUALISE DRAW point MAPPING a AS x, b AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert!(sql.contains("CREATE TABLE x AS SELECT 1"));
        assert!(sql.contains("SELECT * FROM x"));
    }

    #[test]
    fn test_extract_sql_from_first_file_path() {
        let query = "FROM 'mtcars.csv' VISUALISE DRAW point MAPPING mpg AS x, hp AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert!(sql.contains("SELECT * FROM 'mtcars.csv'"));
    }

    #[test]
    fn test_extract_sql_from_first_jinja_ref() {
        let query = "FROM {{ ref('fct_orders') }} VISUALISE DRAW point MAPPING x AS x, y AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert_eq!(sql, "SELECT * FROM {{ ref('fct_orders') }}");
    }

    #[test]
    fn test_extract_sql_from_first_case_insensitive() {
        let query = "from sales visualise DRAW point MAPPING x AS x, y AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert!(sql.contains("SELECT * from sales"));
    }

    #[test]
    fn test_extract_sql_no_rewrite_when_select_precedes_from() {
        // Regression: `SELECT a, b FROM t VISUALISE ...` must NOT trigger
        // SELECT * injection — the FROM belongs to the SELECT.
        let query = "SELECT a, b FROM t VISUALISE DRAW point MAPPING a AS x, b AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert_eq!(sql, "SELECT a, b FROM t");
    }

    #[test]
    fn test_double_from_rejected_at_validate() {
        // Leading FROM + VISUALISE FROM is ambiguous and must fail
        // validation (before any extract_sql call).
        let query = "FROM a VISUALISE FROM b DRAW point MAPPING x AS x, y AS y";
        let tree = SourceTree::new(query).unwrap();
        let msg = format!("{}", tree.validate().into_iter().next().unwrap());
        assert!(
            msg.contains("two FROM clauses"),
            "expected double-FROM rejection, got: {}",
            msg
        );
    }

    #[test]
    fn test_tabulate_from_without_column_selection_names_the_mistake() {
        // FROM can't open a column selection, so it lands in an ERROR node
        // — validate() should point at the missing column selection.
        let tree = SourceTree::new("TABULATE FROM t").unwrap();
        let msg = format!("{}", tree.validate().into_iter().next().unwrap());
        assert!(
            msg.contains("TABULATE * FROM"),
            "expected a TABULATE-specific hint, got: {msg}"
        );

        // A bare column named `from` is unusual but parses without errors,
        // so it must not trip the hint — not even when a later clause has
        // an error of its own.
        let tree = SourceTree::new("TABULATE from, x FROM t").unwrap();
        assert!(tree.validate().is_empty());
        let tree = SourceTree::new("TABULATE from, x FROM t TITLE").unwrap();
        let msg = format!("{}", tree.validate().into_iter().next().unwrap());
        assert!(
            msg.contains("TITLE requires assignments"),
            "expected the TITLE error, not the FROM hint, got: {msg}"
        );

        // Other malformed queries fall through to the parse diagnostics.
        let tree = SourceTree::new("TABULATE * DRAW").unwrap();
        let msg = format!("{}", tree.validate().into_iter().next().unwrap());
        assert!(msg.contains("DRAW"), "got: {}", msg);
    }

    #[test]
    fn test_visualise_from_takes_exactly_one_bare_source() {
        // A VISUALISE-level FROM names a single source. Anything else — a join,
        // a comma list, an alias — would have only its first source read, so it
        // is rejected rather than silently narrowed.
        for query in [
            "VISUALISE FROM a JOIN b ON a.k = b.k DRAW point",
            "VISUALISE FROM a, b DRAW point",
            "VISUALISE FROM tbl AS t DRAW point",
            "VISUALISE FROM tbl t DRAW point",
        ] {
            let tree = SourceTree::new(query).expect("tree should build even when invalid");
            let errors = tree.validate();
            assert!(!errors.is_empty(), "expected `{query}` to be rejected");
            let msg = format!("{}", errors[0]);
            assert!(
                msg.contains("takes a single source name"),
                "expected `{query}` to mention the single-source rule, got: {msg}"
            );
        }

        // The single-source forms still parse, one per source_ref kind.
        for query in [
            "VISUALISE FROM tbl DRAW point",
            "VISUALISE FROM schema.tbl DRAW point",
            "VISUALISE FROM 'data.csv' DRAW point",
            "VISUALISE FROM ggsql:penguins DRAW point",
        ] {
            let tree = SourceTree::new(query).expect("valid query should build a tree");
            assert!(
                tree.validate().is_empty(),
                "expected `{query}` to be accepted"
            );
        }
    }

    #[test]
    fn test_extract_sql_from_first_skips_string_contents() {
        // A FROM inside a string literal in a preceding statement should be
        // parsed as part of the string, not mistaken for a bare FROM.
        let query =
            "CREATE TABLE x AS SELECT 'FROM fake' AS col; FROM x VISUALISE DRAW point MAPPING a AS x, b AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        // Injected SELECT * precedes the real FROM, not the string one.
        assert!(sql.contains("'FROM fake'"));
        assert!(sql.contains("SELECT * FROM x"));
    }

    #[test]
    fn test_extract_sql_from_first_skips_line_comment() {
        let query = "-- FROM fake\nFROM real VISUALISE DRAW point MAPPING a AS x, b AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        assert!(sql.contains("SELECT * FROM real"));
        assert!(!sql.contains("SELECT * -- FROM fake"));
    }

    #[test]
    fn test_extract_sql_visualise_from_file_path_single_quotes() {
        let query = "VISUALISE FROM 'mtcars.csv'  DRAW point MAPPING mpg AS x, hp AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        // Should inject SELECT * FROM 'mtcars.csv' with quotes preserved
        assert_eq!(sql, "SELECT * FROM 'mtcars.csv'");

        let viz = tree.extract_spec().unwrap();
        assert!(viz.starts_with("VISUALISE FROM 'mtcars.csv'"));
    }

    #[test]
    fn test_extract_sql_visualise_from_file_path_double_quotes() {
        let query =
            r#"VISUALISE FROM "data/sales.parquet"  DRAW bar MAPPING region AS x, total AS y"#;
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        // Should inject SELECT * FROM "data/sales.parquet" with quotes preserved
        assert_eq!(sql, r#"SELECT * FROM "data/sales.parquet""#);

        let viz = tree.extract_spec().unwrap();
        assert!(viz.starts_with(r#"VISUALISE FROM "data/sales.parquet""#));
    }

    #[test]
    fn test_extract_sql_visualise_from_file_path_with_cte() {
        let query = "WITH prep AS (SELECT * FROM 'raw.csv' WHERE year = 2024) VISUALISE FROM prep  DRAW line MAPPING date AS x, value AS y";
        let tree = SourceTree::new(query).unwrap();

        let sql = tree.extract_sql().unwrap();
        // Should inject SELECT * FROM prep after WITH
        assert!(sql.contains("WITH prep AS"));
        assert!(sql.contains("SELECT * FROM prep"));
        // The file path inside the CTE should remain as-is (part of the WITH clause)
        assert!(sql.contains("'raw.csv'"));
    }

    // ========================================================================
    // Query Method Tests: find_node()
    // ========================================================================

    #[test]
    fn test_find_node_basic() {
        let query = "SELECT x, y FROM data VISUALISE DRAW point MAPPING x AS x, y AS y";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Find visualise_statement
        let viz_query = "(visualise_statement) @viz";
        let viz_node = tree.find_node(&root, viz_query);
        assert!(viz_node.is_some());
        assert_eq!(viz_node.unwrap().kind(), "visualise_statement");
    }

    #[test]
    fn test_find_node_returns_first_match() {
        let query = "SELECT x, y FROM data VISUALISE DRAW point DRAW line";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Find draw_clause - should return first one
        let draw_query = "(draw_clause) @draw";
        let draw_node = tree.find_node(&root, draw_query);
        assert!(draw_node.is_some());

        // Verify it's the first draw clause by checking it contains "point"
        let text = tree.get_text(&draw_node.unwrap());
        assert!(text.contains("point"));
    }

    #[test]
    fn test_find_node_not_found() {
        let query = "SELECT x, y FROM data";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Try to find visualise_statement in query without VISUALISE
        let viz_query = "(visualise_statement) @viz";
        let viz_node = tree.find_node(&root, viz_query);
        assert!(viz_node.is_none());
    }

    #[test]
    fn test_find_node_with_alternation() {
        let query = "SELECT x, y FROM data VISUALISE DRAW point";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Use alternation pattern to match any identifier type (like in scale parsers)
        let ident_query = "[(identifier) (bare_identifier) (quoted_identifier)] @id";
        let ident_nodes = tree.find_nodes(&root, ident_query);

        // Should find multiple identifiers (x, y, data, point, etc.)
        assert!(!ident_nodes.is_empty());

        // Verify find_node returns the first one
        let first_ident = tree.find_node(&root, ident_query);
        assert!(first_ident.is_some());
    }

    // ========================================================================
    // Query Method Tests: find_nodes()
    // ========================================================================

    #[test]
    fn test_find_nodes_multiple_matches() {
        let query = "SELECT x, y FROM data VISUALISE DRAW point DRAW line DRAW bar";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Find all draw_clause nodes
        let draw_query = "(draw_clause) @draw";
        let draw_nodes = tree.find_nodes(&root, draw_query);
        assert_eq!(draw_nodes.len(), 3);

        // Verify they contain the expected geoms
        let texts: Vec<String> = draw_nodes.iter().map(|n| tree.get_text(n)).collect();
        assert!(texts[0].contains("point"));
        assert!(texts[1].contains("line"));
        assert!(texts[2].contains("bar"));
    }

    #[test]
    fn test_find_nodes_empty() {
        let query = "SELECT x, y FROM data";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Try to find draw_clause in query without VISUALISE
        let draw_query = "(draw_clause) @draw";
        let draw_nodes = tree.find_nodes(&root, draw_query);
        assert!(draw_nodes.is_empty());
    }

    #[test]
    fn test_find_nodes_with_alternation() {
        let query = "VISUALISE DRAW point MAPPING 'red' AS color, x AS x";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Match both string and identifier nodes using alternation (like in TO clause parsing)
        let value_query = "[(string) (identifier)] @val";
        let value_nodes = tree.find_nodes(&root, value_query);

        // Should find multiple nodes
        assert!(
            !value_nodes.is_empty(),
            "Should find string and identifier nodes"
        );

        let texts: Vec<String> = value_nodes.iter().map(|n| tree.get_text(n)).collect();
        // Verify alternation pattern works - should find both string and identifier values
        assert!(
            texts.iter().any(|t| t.contains("red")),
            "Should find string 'red'"
        );
        assert!(texts.iter().any(|t| t == "x"), "Should find identifier x");
    }

    // ========================================================================
    // Query Method Tests: find_text() and find_texts()
    // ========================================================================

    #[test]
    fn test_find_text_basic() {
        let query = "SELECT x, y FROM data VISUALISE DRAW point";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Find geom_type text
        let geom_query = "(geom_type) @geom";
        let geom_text = tree.find_text(&root, geom_query);
        assert_eq!(geom_text, Some("point".to_string()));
    }

    #[test]
    fn test_find_text_not_found() {
        let query = "SELECT x, y FROM data";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Try to find geom_type in query without VISUALISE
        let geom_query = "(geom_type) @geom";
        let geom_text = tree.find_text(&root, geom_query);
        assert!(geom_text.is_none());
    }

    #[test]
    fn test_find_texts_multiple() {
        let query = "SELECT x, y FROM data VISUALISE DRAW point DRAW line DRAW bar";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Find all geom_type texts
        let geom_query = "(geom_type) @geom";
        let geom_texts = tree.find_texts(&root, geom_query);
        assert_eq!(geom_texts.len(), 3);
        assert_eq!(geom_texts, vec!["point", "line", "bar"]);
    }

    #[test]
    fn test_find_texts_empty() {
        let query = "SELECT x, y FROM data";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Try to find geom_type in query without VISUALISE
        let geom_query = "(geom_type) @geom";
        let geom_texts = tree.find_texts(&root, geom_query);
        assert!(geom_texts.is_empty());
    }

    #[test]
    fn test_find_texts_with_alternation() {
        let query = "SELECT col1, col2 FROM data";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Match multiple identifier types (commonly used pattern in scale parsers)
        let ident_query = "[(identifier) (bare_identifier) (quoted_identifier)] @id";
        let ident_texts = tree.find_texts(&root, ident_query);

        // Should find identifiers: col1, col2, data
        assert!(ident_texts.len() >= 3);
        assert!(ident_texts.contains(&"col1".to_string()));
        assert!(ident_texts.contains(&"col2".to_string()));
        assert!(ident_texts.contains(&"data".to_string()));
    }

    // ========================================================================
    // Query Method Tests: get_text()
    // ========================================================================

    #[test]
    fn test_get_text_with_identifiers() {
        let query = "SELECT column_name FROM table_name";
        let tree = SourceTree::new(query).unwrap();
        let root = tree.root();

        // Find identifier nodes and extract text
        let ident_query = "(identifier) @id";
        let ident_texts = tree.find_texts(&root, ident_query);
        assert!(ident_texts.len() >= 2);
        assert!(ident_texts.contains(&"column_name".to_string()));
        assert!(ident_texts.contains(&"table_name".to_string()));
    }
}
