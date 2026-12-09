//! Table resolution: turns a TABULATE query + Reader into a ResolvedTable.
//!
//! A Table has no layers, so there's no per-layer CTE materialization, scale
//! resolution, or facet handling here — just the one data query, plus
//! resolving that data into positioned `TableCell`s. `FORMAT STUB` lives in
//! `stub`, `FORMAT` values and settings in `format`, and cell/row grid
//! construction in `layout`; the `TableLayout` assembly and `SPAN` resolution
//! it composes live in `crate::table`.

mod facet;
mod format;
mod layout;
mod stub;
mod summary;

use facet::collapse_group_columns;
use format::{apply_formatting, setup_formats};
use layout::{build_cells, setup_columns, setup_rows};
use summary::{compute_summaries, setup_summaries};

use crate::table::extract_table_titles;

use super::cte::split_with_query;
use crate::naming;
use crate::parser::SourceTree;
use crate::reader::SqlDialect;
use crate::reader::{Reader, ResolvedTable};
use crate::sql;
use crate::validate::{ResolvedQuery, ValidationWarning};
use crate::{DataFrame, GgsqlError, Result, SelectionItem, Spec};

/// Resolve the TABULATE spec of a `validate()`d query into a `ResolvedTable`.
///
/// Takes the query's first spec, which must be a `Table`. Setup (INSTALL,
/// LOAD, SET) and side-effect DML (CREATE, INSERT, UPDATE, DELETE) ahead of a
/// TABULATE run here.
pub(crate) fn resolve_table_with_reader(
    resolved: ResolvedQuery,
    reader: &dyn Reader,
) -> Result<ResolvedTable> {
    resolved.diagnostics.check()?;
    let warnings: Vec<ValidationWarning> = resolved.warnings().to_vec();

    // `None` only accompanies a diagnostics error, which check() returned.
    let source_tree = resolved
        .tree
        .ok_or_else(|| GgsqlError::ValidationError("Query could not be parsed".to_string()))?;
    // Dispatch is on the first spec, matching `execute_with_reader`.
    let table = resolved
        .specs
        .and_then(|specs| specs.into_iter().next().and_then(Spec::into_table))
        .ok_or_else(|| {
            GgsqlError::ValidationError(
                "Query does not start with a TABULATE statement".to_string(),
            )
        })?;

    // Settings validated by Table::validate; this fills defaults.
    let facet = crate::table::resolve_facet_settings(&table.facet)
        .expect("FACET settings validated by Table::validate");
    let mut titles_map = table.titles.clone();
    let titles = extract_table_titles(&mut titles_map);

    super::execute_setup_statements(&source_tree, reader)?;

    // Run structured DML (CREATE, INSERT, UPDATE, DELETE) so any table it
    // creates exists before the TABULATE query reads it.
    for stmt in super::cte::extract_side_effects(&source_tree) {
        reader.execute_sql(&stmt)?;
    }

    // `None` only when the query has no data source, which validate()
    // already rejected.
    let sql = build_table_sql(&source_tree, &table.selection, reader.dialect())
        .expect("validate() rejects a TABULATE with no data source");

    let df = resolve_selection(reader.execute_sql(&sql)?, &table.selection)?;

    let (mut df, rows) = setup_rows(df, facet.as_ref())?;

    let column_names = df.get_column_names();
    let spans = table
        .setup_spanners(&titles_map, &column_names)
        .map_err(GgsqlError::ValidationError)?;
    // The shape both create_table_columns (SETTING) and apply_formatting
    // (LABEL) read from. Resolved after spans so a FORMAT column entry
    // can name a SPAN id in place of the columns it covers.
    let formats = setup_formats(&df, &table.formats, &spans)?;
    let summaries = setup_summaries(&mut df, &formats, &table.summaries)?;
    let columns = setup_columns(&df, &spans, &titles_map, &formats, facet.as_ref());
    // A `place => 'left'` facet keeps its columns as group stubs, so check
    // for body columns rather than emptiness.
    if columns.iter().all(|c| c.is_group_stub()) {
        return Err(GgsqlError::ValidationError(
            "TABULATE FACET covers every column: no body columns left to show".to_string(),
        ));
    }
    // Summaries compute on the raw values, before FORMAT stringifies them.
    let computed = compute_summaries(&df, &rows, &summaries, &formats)?;
    let df = apply_formatting(&df, &formats)?;
    // A separated facet collapses to one variable once its labels are
    // formatted; everything downstream sees a single-level facet.
    let (df, columns, facet) =
        collapse_group_columns(df, columns, facet.as_ref()).map_err(GgsqlError::ValidationError)?;
    let layout = build_cells(
        &df,
        columns,
        rows,
        &spans,
        &titles,
        facet.as_ref(),
        &computed,
    )?;

    Ok(ResolvedTable::new(layout, sql, warnings))
}

/// Resolves a mixed selection like `TABULATE foo, bar AS Baz, *`: named
/// columns are kept only at the position they were written (a rename
/// included), the wildcard contributes the rest of the source columns.
/// Selections without both a wildcard and a named column pass through
/// unchanged. Duplicate output column names are an error.
fn resolve_selection(df: DataFrame, selection: &[SelectionItem]) -> Result<DataFrame> {
    let n_named_items = selection
        .iter()
        .filter(|item| !matches!(item, SelectionItem::Wildcard))
        .count();
    let n_wildcards = selection.len() - n_named_items;

    let df = if n_named_items == 0 || n_wildcards == 0 {
        df
    } else {
        let names = df.get_column_names();
        let wildcard_width = names
            .len()
            .checked_sub(n_named_items)
            .filter(|remaining| remaining % n_wildcards == 0)
            .map(|remaining| remaining / n_wildcards)
            .ok_or_else(|| {
                GgsqlError::ValidationError(
                    "TABULATE selection resolved an unexpected number of SQL columns".to_string(),
                )
            })?;

        // A column item — bare or renamed — already surfaces its source
        // column once, at its written position; drop the wildcard's copy of
        // that same source column so a rename doesn't show it twice. A
        // constant column (`'x' AS label`, no source) has nothing to drop.
        let claimed_sources: std::collections::HashSet<String> = selection
            .iter()
            .filter_map(|item| match item {
                SelectionItem::Column { id, .. } => Some(id.clone()),
                _ => None,
            })
            .collect();

        let mut columns: Vec<(String, arrow::array::ArrayRef)> = Vec::new();
        let mut cursor = 0usize;
        for item in selection {
            match item {
                SelectionItem::Wildcard => {
                    for (idx, name) in names.iter().enumerate().skip(cursor).take(wildcard_width) {
                        if !claimed_sources.contains(name) {
                            columns.push((name.clone(), df.inner().column(idx).clone()));
                        }
                    }
                    cursor += wildcard_width;
                }
                _ => {
                    columns.push((
                        item.name().unwrap().to_string(),
                        df.inner().column(cursor).clone(),
                    ));
                    cursor += 1;
                }
            }
        }
        DataFrame::new(columns)?
    };

    // Downstream steps look columns up by name, so a duplicate output name
    // would silently shadow rather than error.
    let mut seen = std::collections::HashSet::new();
    if let Some(dup) = df
        .get_column_names()
        .into_iter()
        .find(|name| !seen.insert(name.clone()))
    {
        return Err(GgsqlError::ValidationError(format!(
            "TABULATE selection produces the column '{dup}' more than once: give each occurrence a distinct name"
        )));
    }

    Ok(df)
}

/// The selection as a SQL select list (e.g. `"foo", "bar" AS "Baz", *`).
/// Identifiers are quoted per dialect; constant literals pass through
/// verbatim.
fn selection_sql(dialect: &dyn SqlDialect, selection: &[SelectionItem]) -> String {
    selection
        .iter()
        .map(|item| match item {
            SelectionItem::Wildcard => "*".to_string(),
            SelectionItem::Column { id, alias: None } => dialect.quote_ident(id),
            SelectionItem::Column {
                id,
                alias: Some(alias),
            } => format!(
                "{} AS {}",
                dialect.quote_ident(id),
                dialect.quote_ident(alias)
            ),
            SelectionItem::Constant { value, alias } => {
                format!("{} AS {}", value, dialect.quote_ident(alias))
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Builds the SQL a `TABULATE` query executes, folding `selection` in as
/// the outer projection. Table-side counterpart to
/// `execute::cte::transform_global_sql`, without CTE-rewriting or
/// cache-staging.
fn build_table_sql(
    source_tree: &SourceTree,
    selection: &[SelectionItem],
    dialect: &dyn SqlDialect,
) -> Option<String> {
    let wildcard_only = matches!(selection, [SelectionItem::Wildcard]);
    let root = source_tree.root();

    // A WITH...SELECT tail, or a plain trailing SELECT.
    let select_sql = split_with_query(source_tree)
        .map(|(_, select)| select)
        .or_else(|| source_tree.find_text(&root, "(sql_statement (select_statement) @select)"));

    if let Some(select_sql) = select_sql {
        return Some(if wildcard_only {
            select_sql
        } else {
            wrap_selection(dialect, selection, &select_sql)
        });
    }

    // No trailing SELECT: fall back to TABULATE FROM <source>.
    let first_stmt = source_tree.first_stmt(&root)?;
    let from_source = source_tree.find_text(
        &first_stmt,
        r#"(tabulate_statement (single_source_from source: (_) @source))"#,
    );

    if let Some(source) = from_source {
        return Some(format!(
            "SELECT {} FROM {source}",
            selection_sql(dialect, selection)
        ));
    }

    // Neither: e.g. a bare DuckDB-style `FROM t`. The text may carry a
    // leading setup-statement prefix (INSTALL/LOAD/SET), which a non-"*"
    // selection then wraps into an invalid subquery — a known gap.
    let fallback = source_tree.extract_sql()?;
    Some(if wildcard_only {
        fallback
    } else {
        wrap_selection(dialect, selection, &fallback)
    })
}

/// `SELECT <selection> FROM (<query>)`, aliased as the dialect requires and
/// with a leading WITH hoisted out where the dialect forbids CTEs in a
/// derived table.
fn wrap_selection(dialect: &dyn SqlDialect, selection: &[SelectionItem], query: &str) -> String {
    sql::select_from(
        dialect,
        &selection_sql(dialect, selection),
        sql::FromItem::Query(query),
        naming::TABLE_ALIAS,
    )
}

#[cfg(test)]
#[cfg(feature = "duckdb")]
mod integration_tests {
    use super::*;
    use crate::reader::DuckDBReader;
    use crate::table::{TableCellKind, TableClass};
    use crate::validate::validate;

    fn reader_with_sales() -> DuckDBReader {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql("CREATE TABLE sales AS SELECT * FROM (VALUES (1, 'a'), (2, 'b'), (3, 'c')) AS t(id, name)")
            .unwrap();
        reader
    }

    #[test]
    fn test_tabulate_from() {
        let reader = reader_with_sales();
        let resolved =
            resolve_table_with_reader(validate("TABULATE * FROM sales"), &reader).unwrap();

        assert_eq!(resolved.sql(), "SELECT * FROM sales");
        // 3 data rows + 1 column-label row: nrow() is the whole grid, not
        // just the data rows.
        assert_eq!(resolved.nrow(), 4);
        assert_eq!(resolved.ncol(), 2);
    }

    #[test]
    fn test_tabulate_selection_picks_and_renames_columns() {
        let reader = reader_with_sales();

        let picked =
            resolve_table_with_reader(validate("TABULATE name, id AS Number FROM sales"), &reader)
                .unwrap();
        assert_eq!(
            picked.sql(),
            "SELECT \"name\", \"id\" AS \"Number\" FROM sales"
        );
        assert_eq!(picked.ncol(), 2);
    }

    #[test]
    fn test_tabulate_selection_wildcard_with_rename_does_not_duplicate_the_source_column() {
        let reader = reader_with_sales();

        // sales is (id, name): `id AS Number` renames `id`, so the
        // wildcard's own copy of `id` is dropped rather than shown twice.
        let trailing =
            resolve_table_with_reader(validate("TABULATE *, id AS Number FROM sales"), &reader)
                .unwrap();
        assert_eq!(trailing.sql(), "SELECT *, \"id\" AS \"Number\" FROM sales");
        assert_eq!(trailing.ncol(), 2);
        let order: Vec<_> = trailing.columns().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(order, ["name", "Number"]);

        let leading =
            resolve_table_with_reader(validate("TABULATE id AS Number, * FROM sales"), &reader)
                .unwrap();
        assert_eq!(leading.ncol(), 2);
        let order: Vec<_> = leading.columns().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(order, ["Number", "name"]);
    }

    #[test]
    fn test_tabulate_selection_wildcard_dedupes_named_columns() {
        let reader = reader_with_sales();

        let resolved =
            resolve_table_with_reader(validate("TABULATE name, * FROM sales"), &reader).unwrap();
        assert_eq!(resolved.sql(), "SELECT \"name\", * FROM sales");
        // sales is (id, name): the wildcard's second `name` is dropped.
        assert_eq!(resolved.ncol(), 2);

        let trailing =
            resolve_table_with_reader(validate("TABULATE *, name FROM sales"), &reader).unwrap();
        assert_eq!(trailing.ncol(), 2);
        // The named column keeps its written position.
        let order: Vec<_> = trailing.columns().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(order, ["id", "name"]);
    }

    #[test]
    fn test_tabulate_selection_duplicate_alias_without_wildcard_errors() {
        let reader = reader_with_sales();
        match resolve_table_with_reader(validate("TABULATE id AS x, name AS x FROM sales"), &reader)
        {
            Ok(_) => panic!("expected a duplicate output column to error"),
            Err(GgsqlError::ValidationError(msg)) => assert!(msg.contains("'x'")),
            Err(e) => panic!("expected a ValidationError, got {e:?}"),
        }
    }

    #[test]
    fn test_tabulate_selection_rename_colliding_with_wildcard_column_name_errors() {
        let reader = reader_with_sales();
        match resolve_table_with_reader(validate("TABULATE id AS name, * FROM sales"), &reader) {
            Ok(_) => panic!("expected a duplicate output column to error"),
            Err(GgsqlError::ValidationError(msg)) => assert!(msg.contains("'name'")),
            Err(e) => panic!("expected a ValidationError, got {e:?}"),
        }
    }

    #[test]
    fn test_tabulate_from_table_created_by_preceding_create() {
        let reader = reader_with_sales();
        let resolved = resolve_table_with_reader(
            validate(
                "CREATE TEMP TABLE my_data AS SELECT * FROM sales LIMIT 2 TABULATE * FROM my_data",
            ),
            &reader,
        )
        .unwrap();
        // 2 data rows + 1 column-label row.
        assert_eq!(resolved.nrow(), 3);
    }

    #[test]
    fn test_tabulate_selection_with_no_tabulate_from() {
        // StubReader with the ANSI dialect pins the aliasing assertion to a
        // known dialect rather than whatever DuckDB happens to use.
        let (reader, _log) =
            crate::reader::test_support::StubReader::new(&crate::reader::AnsiDialect);

        let no_from = resolve_table_with_reader(
            validate("SELECT * FROM sales TABULATE name, id AS Number"),
            &reader,
        )
        .unwrap();
        assert_eq!(
            no_from.sql(),
            "SELECT \"name\", \"id\" AS \"Number\" FROM (SELECT * FROM sales) AS \"__table__\""
        );
        assert_eq!(no_from.ncol(), 2);
    }

    #[test]
    fn test_bare_tabulate_uses_preceding_select() {
        let reader = reader_with_sales();

        let from_only =
            resolve_table_with_reader(validate("TABULATE * FROM sales"), &reader).unwrap();
        let select_then_tabulate =
            resolve_table_with_reader(validate("SELECT * FROM sales TABULATE *"), &reader).unwrap();

        assert_eq!(from_only.sql(), select_then_tabulate.sql());
        assert_eq!(from_only.nrow(), select_then_tabulate.nrow());
    }

    #[test]
    fn test_tabulate_does_not_borrow_a_later_visualise_from() {
        // A source-less TABULATE followed by an unrelated VISUALISE FROM must
        // still error "no data source", not silently resolve against the
        // VISUALISE's FROM.
        let reader = reader_with_sales();
        let result = resolve_table_with_reader(
            validate("TABULATE * VISUALISE FROM sales DRAW point"),
            &reader,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_resolve_table_visualise_first_is_an_error() {
        // Dispatch is on the first spec: a VISUALISE-first query is rejected,
        // not skipped ahead to a later TABULATE.
        let reader = reader_with_sales();
        let result = resolve_table_with_reader(
            validate("VISUALISE FROM sales DRAW point TABULATE * FROM sales"),
            &reader,
        );
        match result {
            Err(e) => assert!(e
                .to_string()
                .contains("Query does not start with a TABULATE statement")),
            Ok(_) => panic!("expected an error for a VISUALISE-first query"),
        }
    }

    #[test]
    fn test_tabulate_title_applies_under_the_tab_clause_wrapper() {
        // title_clause is nested under tab_clause in the grammar (so TITLE
        // and SPAN can appear in any order) — build_tabulate_statement must
        // unwrap it, not match "title_clause" as a direct child.
        let reader = reader_with_sales();
        let resolved =
            resolve_table_with_reader(validate("TABULATE * FROM sales TITLE id => 'ID'"), &reader)
                .unwrap();

        let label_cell = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::ColumnLabel && c.left == 0)
            .unwrap();
        assert_eq!(label_cell.content, "ID");
    }

    #[test]
    fn test_tabulate_format_wildcard_formats_every_column() {
        let reader = reader_with_sales();
        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM sales FORMAT * LABEL * => '[{}]'"),
            &reader,
        )
        .unwrap();

        let mut body: Vec<_> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::Body)
            .map(|c| c.content.as_str())
            .collect();
        body.sort_unstable();
        assert_eq!(body, ["[1]", "[2]", "[3]", "[a]", "[b]", "[c]"]);
    }

    #[test]
    fn test_tabulate_format_stub_moves_the_column_to_the_front() {
        let reader = reader_with_sales();
        let resolved =
            resolve_table_with_reader(validate("TABULATE * FROM sales FORMAT STUB name"), &reader)
                .unwrap();

        let columns = resolved.columns();
        assert_eq!(columns[0].name, "name");
        assert_eq!(columns[0].target, crate::ColumnSection::Stub);
        assert_eq!(columns[1].name, "id");
        assert_eq!(columns[1].target, crate::ColumnSection::Body);

        let stub_cell = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::StubRowLabel)
            .unwrap();
        assert_eq!(stub_cell.left, 0);
        let stub_head = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::StubHead)
            .unwrap();
        assert_eq!(stub_head.left, 0);
    }

    #[test]
    fn test_tabulate_format_stub_head_is_blank_by_default_but_label_can_override() {
        let reader = reader_with_sales();
        let resolved =
            resolve_table_with_reader(validate("TABULATE * FROM sales FORMAT STUB name"), &reader)
                .unwrap();
        let stub_head = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::StubHead)
            .unwrap();
        assert_eq!(stub_head.content, "");

        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM sales FORMAT STUB name TITLE name => 'Name'"),
            &reader,
        )
        .unwrap();
        let stub_head = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::StubHead)
            .unwrap();
        assert_eq!(stub_head.content, "Name");
    }

    #[test]
    fn test_tabulate_span_over_a_stub_column_errors() {
        let reader = reader_with_sales();
        let result = resolve_table_with_reader(
            validate("TABULATE * FROM sales FORMAT STUB name SPAN G OVER name, id"),
            &reader,
        );

        assert!(result.is_err());
    }

    #[test]
    fn test_tabulate_facet_interleaves_group_heading_rows() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE t AS SELECT * FROM (VALUES \
                 ('north', 'q1', 1), ('north', 'q2', 2), ('south', 'q1', 3)) \
                 AS t(region, quarter, sales)",
            )
            .unwrap();

        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM t FACET region SETTING place => 'top'"),
            &reader,
        )
        .unwrap();

        // FACET consumes its column: only quarter and sales remain.
        let names: Vec<&str> = resolved.columns().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["quarter", "sales"]);

        let mut headings: Vec<_> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::GroupHeading)
            .collect();
        headings.sort_by_key(|c| c.top);
        assert_eq!(headings.len(), 2);
        // Row 0 is the column-label row; each heading spans both columns.
        assert_eq!(
            (headings[0].top, headings[0].left, headings[0].right),
            (1, 0, 1)
        );
        assert_eq!(headings[0].content, "north");
        // north has two data rows, so south's heading sits at row 4.
        assert_eq!(headings[1].top, 4);
        assert_eq!(headings[1].content, "south");

        assert_eq!(
            resolved
                .cells()
                .iter()
                .filter(|c| c.kind == TableCellKind::Body)
                .count(),
            6
        );
    }

    #[test]
    fn test_tabulate_facet_nests_label_rows_for_multiple_variables() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE t AS SELECT * FROM (VALUES \
                 ('north', 'q1', 1), ('north', 'q2', 2), ('south', 'q1', 3)) \
                 AS t(region, quarter, sales)",
            )
            .unwrap();

        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM t FACET region, quarter SETTING place => 'top'"),
            &reader,
        )
        .unwrap();

        let mut headings: Vec<_> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::GroupHeading)
            .collect();
        headings.sort_by_key(|c| c.top);
        let texts: Vec<&str> = headings.iter().map(|c| c.content.as_str()).collect();
        // q1 is not restated while region stays north; south restates q1
        // under it. One data row per group: headings interleave singly.
        assert_eq!(texts, ["north", "q1", "q2", "south", "q1"]);
        let tops: Vec<usize> = headings.iter().map(|c| c.top).collect();
        assert_eq!(tops, [1, 2, 4, 6, 7]);
    }

    #[test]
    fn test_tabulate_facet_separator_joins_label_rows() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE t AS SELECT * FROM (VALUES \
                 ('north', 'q1', 1), ('north', 'q2', 2), ('south', 'q1', 3)) \
                 AS t(region, quarter, sales)",
            )
            .unwrap();

        let resolved = resolve_table_with_reader(validate(
            "TABULATE * FROM t FACET region, quarter SETTING place => 'top', separator => ' - '"),
            &reader,
        )
        .unwrap();

        let mut headings: Vec<_> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::GroupHeading)
            .collect();
        headings.sort_by_key(|c| c.top);
        let texts: Vec<&str> = headings.iter().map(|c| c.content.as_str()).collect();
        // One joined heading per group, full key every time.
        assert_eq!(texts, ["north - q1", "north - q2", "south - q1"]);
    }

    #[test]
    fn test_tabulate_facet_place_left_separator_collapses_group_columns() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE t AS SELECT * FROM (VALUES \
                 ('north', 'q1', 1), ('north', 'q1', 2), ('north', 'q2', 3), ('south', 'q1', 4)) \
                 AS t(region, quarter, sales)",
            )
            .unwrap();

        let resolved = resolve_table_with_reader(validate(
            "TABULATE * FROM t FACET region, quarter SETTING place => 'left', separator => ' - '"),
            &reader,
        )
        .unwrap();

        // The facet collapses to one stub column; quarter is consumed.
        let names: Vec<&str> = resolved.columns().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["region", "sales"]);

        let mut headings: Vec<_> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::GroupHeading)
            .collect();
        headings.sort_by_key(|c| c.top);
        let extents: Vec<(&str, usize, usize)> = headings
            .iter()
            .map(|c| (c.content.as_str(), c.top, c.bottom))
            .collect();
        // Cells merge on the full key: north's two rows share one cell, but
        // north - q2 and south - q1 stand alone.
        assert_eq!(
            extents,
            [
                ("north - q1", 1, 2),
                ("north - q2", 3, 3),
                ("south - q1", 4, 4)
            ]
        );
    }

    #[test]
    fn test_tabulate_facet_place_left_splits_groups_with_equal_labels() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE t AS SELECT * FROM (VALUES ('null', 1), (NULL, 2)) \
                 AS t(name, sales)",
            )
            .unwrap();

        // NULL and the string 'null' render identically but are distinct
        // groups; their cells must not merge into one rowspan.
        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM t FACET name SETTING place => 'left'"),
            &reader,
        )
        .unwrap();

        let mut labels: Vec<_> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::GroupHeading)
            .collect();
        labels.sort_by_key(|c| c.top);
        let extents: Vec<(&str, usize, usize)> = labels
            .iter()
            .map(|c| (c.content.as_str(), c.top, c.bottom))
            .collect();
        assert_eq!(extents, [("null", 1, 1), ("null", 2, 2)]);
    }

    #[test]
    fn test_tabulate_facet_missing_drop_removes_null_rows() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE t AS SELECT * FROM (VALUES ('a', 1), (NULL, 2), ('b', 3)) \
                 AS t(name, sales)",
            )
            .unwrap();

        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM t FACET name SETTING place => 'top', missing => 'drop'"),
            &reader,
        )
        .unwrap();

        // Header row, and per surviving group a heading row plus one body row.
        assert_eq!(resolved.rows().len(), 5);
        let headings: Vec<_> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::GroupHeading)
            .map(|c| c.content.as_str())
            .collect();
        assert_eq!(headings, ["a", "b"]);
    }

    #[test]
    fn test_tabulate_facet_covering_every_column_errors() {
        let reader = reader_with_sales();
        let result =
            resolve_table_with_reader(validate("TABULATE name FROM sales FACET name"), &reader);
        assert!(result.is_err());
    }

    #[test]
    fn test_tabulate_facet_rejects_a_spanner_over_a_facet_column() {
        let reader = reader_with_sales();
        let result = resolve_table_with_reader(
            validate("TABULATE * FROM sales FACET name SPAN G OVER name"),
            &reader,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_tabulate_facet_place_left_merges_group_labels_into_rowspans() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE t AS SELECT * FROM (VALUES \
                 ('north', 'q1', 1), ('north', 'q2', 2), ('south', 'q2', 3), \
                 ('south', 'q2', 4)) \
                 AS t(region, quarter, sales)",
            )
            .unwrap();

        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM t FACET region, quarter SETTING place => 'left'"),
            &reader,
        )
        .unwrap();

        // Facet columns lead as group stubs, in nesting order.
        let names: Vec<&str> = resolved.columns().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["region", "quarter", "sales"]);
        assert!(resolved.columns()[0].is_stub());
        assert!(resolved.columns()[1].is_stub());

        let mut labels: Vec<_> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::GroupHeading)
            .collect();
        labels.sort_by_key(|c| (c.left, c.top));
        let extents: Vec<(&str, usize, usize, usize)> = labels
            .iter()
            .map(|c| (c.content.as_str(), c.left, c.top, c.bottom))
            .collect();
        // Row 0 is the column-label row. region spans both north rows and
        // both south rows; quarter's q2 splits at the region boundary even
        // though the label repeats, and merges within south's group.
        assert_eq!(
            extents,
            [
                ("north", 0, 1, 2),
                ("south", 0, 3, 4),
                ("q1", 1, 1, 1),
                ("q2", 1, 2, 2),
                ("q2", 1, 3, 4),
            ]
        );

        // The first body row of each group carries the group separator.
        let firsts: Vec<usize> = resolved
            .rows()
            .iter()
            .enumerate()
            .filter(|(_, row)| row.classes.contains(&TableClass::RowGroupFirst))
            .map(|(index, _)| index)
            .collect();
        assert_eq!(firsts, [1, 2, 3]);
    }

    #[test]
    fn test_tabulate_span_unknown_column_errors_even_with_gather_disabled() {
        // Table::setup_spanners checks every OVER entry regardless of
        // gather, so this errors even though gather_columns itself (the
        // only place that also checks column existence) is skipped here.
        let reader = reader_with_sales();
        match resolve_table_with_reader(
            validate("TABULATE * FROM sales SPAN G OVER nope, id SETTING gather => false"),
            &reader,
        ) {
            Ok(_) => panic!("expected an unknown OVER column to error"),
            Err(GgsqlError::ValidationError(msg)) => {
                assert!(msg.contains("SPAN references unknown column 'nope'"))
            }
            Err(e) => panic!("expected a ValidationError, got {e:?}"),
        }
    }

    fn reader_with_region_sales() -> DuckDBReader {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE t AS SELECT * FROM (VALUES \
                 ('north', 'q1', 1), ('north', 'q2', 2), ('south', 'q1', 3)) \
                 AS t(region, quarter, sales)",
            )
            .unwrap();
        reader
    }

    fn summary_row_indices(resolved: &ResolvedTable) -> Vec<usize> {
        resolved
            .rows()
            .iter()
            .enumerate()
            .filter(|(_, row)| row.classes.contains(&TableClass::SummaryRow))
            .map(|(index, _)| index)
            .collect()
    }

    #[test]
    fn test_tabulate_summarise_grand_without_facet_appends_one_row() {
        let reader = reader_with_sales();
        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM sales SUMMARISE mean OF id"),
            &reader,
        )
        .unwrap();

        // Header row + 3 body rows + 1 summary row.
        assert_eq!(resolved.rows().len(), 5);
        // The summary row gets a synthetic stub column for its label.
        assert_eq!(
            resolved.columns()[0].name,
            crate::naming::SUMMARY_LABEL_COLUMN
        );
        assert_eq!(resolved.columns()[0].target, crate::ColumnSection::Stub);

        let label = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryLabel && c.top == 4)
            .unwrap();
        assert_eq!(label.content, "mean");
        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue && c.top == 4 && c.left == 1)
            .unwrap();
        assert_eq!(value.content, "2");
        // The non-summarised column's cell shows the blank fill, an em dash
        // by default.
        let blank = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue && c.top == 4 && c.left == 2)
            .unwrap();
        assert_eq!(blank.content, "—");
    }

    #[test]
    fn test_tabulate_summarise_group_rows_follow_their_group() {
        let reader = reader_with_region_sales();
        let resolved = resolve_table_with_reader(
            validate(
                "TABULATE * FROM t FACET region SETTING place => 'top' SUMMARISE mean OF sales",
            ),
            &reader,
        )
        .unwrap();

        // Header; per group: heading, data rows, summary row.
        assert_eq!(summary_row_indices(&resolved), [4, 7]);

        let last = resolved.columns().len() - 1;
        let values: Vec<&str> = resolved
            .cells()
            .iter()
            .filter(|c| {
                c.kind == TableCellKind::SummaryValue && c.left == last && [4, 7].contains(&c.top)
            })
            .map(|c| c.content.as_str())
            .collect();
        assert_eq!(values, ["1.5", "3"]);
    }

    #[test]
    fn test_tabulate_summarise_place_top_sits_before_the_group_rows() {
        let reader = reader_with_region_sales();
        let resolved = resolve_table_with_reader(
            validate(
                "TABULATE * FROM t FACET region SETTING place => 'top' \
             SUMMARISE mean OF sales SETTING place => 'top'",
            ),
            &reader,
        )
        .unwrap();

        // Header at 0, north's heading at 1, then north's summary row.
        assert_eq!(summary_row_indices(&resolved), [2, 6]);
    }

    #[test]
    fn test_tabulate_summarise_grand_with_facet_uses_all_rows_and_rowlabel() {
        let reader = reader_with_region_sales();
        let resolved = resolve_table_with_reader(
            validate(
                "TABULATE * FROM t FACET region SETTING place => 'top' \
             SUMMARISE GRAND mean OF sales SETTING rowlabel => 'Average'",
            ),
            &reader,
        )
        .unwrap();

        let summary_row = summary_row_indices(&resolved);
        // One grand row, after every body row.
        assert_eq!(summary_row, [resolved.rows().len() - 1]);

        let label = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryLabel && c.top == summary_row[0])
            .unwrap();
        assert_eq!(label.content, "Average");
        let value = resolved
            .cells()
            .iter()
            .find(|c| {
                c.kind == TableCellKind::SummaryValue
                    && c.top == summary_row[0]
                    && resolved.columns()[c.left].name == "sales"
            })
            .unwrap();
        assert_eq!(value.content, "2");
    }

    #[test]
    fn test_tabulate_summarise_template_renders_stats_and_strips_the_default_label() {
        let reader = reader_with_sales();
        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM sales SUMMARISE '{mean} +/- {sdev:num %.2f}' OF id"),
            &reader,
        )
        .unwrap();

        let label = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryLabel)
            .unwrap();
        assert_eq!(label.content, "mean +/- sdev");
        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue && c.left == label.right + 1)
            .unwrap();
        assert_eq!(value.content, "2 +/- 0.82");
    }

    #[test]
    fn test_tabulate_summarise_template_evaluates_placeholder_arithmetic() {
        let reader = reader_with_sales();
        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM sales SUMMARISE '{mean-sdev:%.2f} - {mean+sdev:%.2f}' OF id"),
            &reader,
        )
        .unwrap();

        let label = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryLabel)
            .unwrap();
        assert_eq!(label.content, "mean - sdev - mean + sdev");
        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue && c.left == label.right + 1)
            .unwrap();
        assert_eq!(value.content, "1.18 - 2.82");
    }

    #[test]
    fn test_tabulate_summarise_template_expands_the_printf_sugar() {
        let reader = reader_with_sales();
        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM sales SUMMARISE '{sdev:%.2f}' OF id"),
            &reader,
        )
        .unwrap();

        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue)
            .unwrap();
        assert_eq!(value.content, "0.82");
    }

    #[test]
    fn test_tabulate_summarise_template_ignores_the_column_format() {
        let reader = reader_with_sales();
        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM sales FORMAT id LABEL * => '[{}]' SUMMARISE '{mean}' OF id"),
            &reader,
        )
        .unwrap();

        // Templates self-format; a naked operation would take the label
        // and render "[2]".
        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue)
            .unwrap();
        assert_eq!(value.content, "2");
    }

    #[test]
    fn test_tabulate_summarise_template_null_is_targetable_by_a_direct_label() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql("CREATE TABLE t AS SELECT * FROM (VALUES (1.0), (NULL)) AS t(x)")
            .unwrap();
        let resolved = resolve_table_with_reader(
            validate(
                "TABULATE * FROM t SUMMARISE '{mean} of {count}' OF x FORMAT x LABEL null => ''",
            ),
            &reader,
        )
        .unwrap();

        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue)
            .unwrap();
        assert_eq!(value.content, "");
    }

    #[test]
    fn test_tabulate_summarise_template_ignores_a_wildcard_label() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql("CREATE TABLE t AS SELECT * FROM (VALUES (1.0), (2.0)) AS t(x)")
            .unwrap();
        let resolved = resolve_table_with_reader(validate(
            "TABULATE * FROM t SUMMARISE '{mean} of {count}' OF x FORMAT x LABEL * => '{:num %.2f}'"),
            &reader,
        )
        .unwrap();

        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue)
            .unwrap();
        assert_eq!(value.content, "1.5 of 2");
    }

    #[test]
    fn test_tabulate_summarise_template_nulls_the_whole_cell_on_a_null_stat() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql("CREATE TABLE t AS SELECT * FROM (VALUES (1.0), (NULL)) AS t(x)")
            .unwrap();
        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM t SUMMARISE '{mean} of {count}' OF x"),
            &reader,
        )
        .unwrap();

        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue)
            .unwrap();
        assert_eq!(value.content, "null");
    }

    #[test]
    fn test_tabulate_summarise_fills_unsummarised_cells_with_the_blank_default() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE t AS SELECT * FROM (VALUES (1.0, 'a'), (2.0, 'b')) AS t(x, y)",
            )
            .unwrap();
        let resolved =
            resolve_table_with_reader(validate("TABULATE * FROM t SUMMARISE mean OF x"), &reader)
                .unwrap();

        let contents: Vec<&str> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::SummaryValue)
            .map(|c| c.content.as_str())
            .collect();
        assert_eq!(contents, ["1.5", "—"]);
    }

    #[test]
    fn test_tabulate_summarise_blank_setting_customises_the_fill() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE t AS SELECT * FROM (VALUES (1.0, 'a'), (2.0, 'b')) AS t(x, y)",
            )
            .unwrap();
        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM t SUMMARISE mean OF x SETTING blank => 'N/A'"),
            &reader,
        )
        .unwrap();

        let contents: Vec<&str> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::SummaryValue)
            .map(|c| c.content.as_str())
            .collect();
        assert_eq!(contents, ["1.5", "N/A"]);
    }

    #[test]
    fn test_tabulate_summarise_null_value_reports_null_not_the_blank_fill() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql("CREATE TABLE t AS SELECT * FROM (VALUES (1.0), (NULL)) AS t(x)")
            .unwrap();
        let resolved =
            resolve_table_with_reader(validate("TABULATE * FROM t SUMMARISE mean OF x"), &reader)
                .unwrap();

        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue)
            .unwrap();
        assert_eq!(value.content, "null");
    }

    #[test]
    fn test_tabulate_summarise_errors_on_an_empty_table() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql("CREATE TABLE t AS SELECT CAST(1 AS DOUBLE) AS x WHERE 1 = 0")
            .unwrap();
        let result = resolve_table_with_reader(
            validate("TABULATE * FROM t SUMMARISE GRAND count OF x"),
            &reader,
        );
        let Err(error) = result else {
            panic!("SUMMARISE must error on an empty table");
        };
        assert!(error
            .to_string()
            .contains("cannot summarise an empty table"));
    }

    fn body_contents(resolved: &ResolvedTable) -> Vec<String> {
        let mut contents: Vec<String> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::Body)
            .map(|c| c.content.clone())
            .collect();
        contents.sort();
        contents
    }

    fn resolve_doubles(query: &str, values: &str) -> ResolvedTable {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(&format!(
                "CREATE TABLE t AS SELECT CAST(v AS DOUBLE) AS x FROM (VALUES {values}) AS t(v)"
            ))
            .unwrap();
        resolve_table_with_reader(validate(query), &reader).unwrap()
    }

    #[test]
    fn test_tabulate_float_column_pads_to_a_shared_precision() {
        let resolved = resolve_doubles("TABULATE * FROM t", "(39.1), (37.7), (50.0)");
        assert_eq!(body_contents(&resolved), ["37.7", "39.1", "50.0"]);
    }

    #[test]
    fn test_tabulate_float_precision_ignores_binary_noise() {
        let resolved = resolve_doubles("TABULATE * FROM t", "(0.1 + 0.2), (1.5)");
        assert_eq!(body_contents(&resolved), ["0.3", "1.5"]);
    }

    #[test]
    fn test_tabulate_float_precision_keeps_real_decimals() {
        let resolved = resolve_doubles("TABULATE * FROM t", "(1.25), (3.75)");
        assert_eq!(body_contents(&resolved), ["1.25", "3.75"]);
    }

    #[test]
    fn test_tabulate_format_label_overrides_inferred_precision() {
        let resolved = resolve_doubles(
            "TABULATE * FROM t FORMAT x LABEL * => '{:num %.3f}'",
            "(1.5), (2.0)",
        );
        assert_eq!(body_contents(&resolved), ["1.500", "2.000"]);
    }

    #[test]
    fn test_tabulate_summarise_matches_the_column_precision() {
        let resolved = resolve_doubles(
            "TABULATE * FROM t SUMMARISE mean OF x",
            "(39.1), (37.7), (50.0)",
        );
        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue)
            .unwrap();
        assert_eq!(value.content, "42.3");
    }

    #[test]
    fn test_tabulate_summarise_pads_an_exactly_whole_mean() {
        let resolved = resolve_doubles("TABULATE * FROM t SUMMARISE mean OF x", "(41.5), (42.5)");
        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue)
            .unwrap();
        assert_eq!(value.content, "42.0");
    }

    #[test]
    fn test_tabulate_summarise_count_keeps_integer_display() {
        let resolved = resolve_doubles(
            "TABULATE * FROM t SUMMARISE count OF x",
            "(39.1), (37.7), (50.0)",
        );
        let value = resolved
            .cells()
            .iter()
            .find(|c| c.kind == TableCellKind::SummaryValue)
            .unwrap();
        assert_eq!(value.content, "3");
    }

    #[test]
    fn test_tabulate_summarise_separated_facet_rekeys_the_summary_chunks() {
        let reader = reader_with_region_sales();
        let resolved = resolve_table_with_reader(validate(
            "TABULATE * FROM t FACET region, quarter SETTING place => 'top', separator => ' - ' \
             SUMMARISE mean OF sales"),
            &reader,
        )
        .unwrap();

        // Header; per collapsed group (north-q1, north-q2, south-q1):
        // heading, data row, summary row.
        let summary_rows = summary_row_indices(&resolved);
        assert_eq!(summary_rows, [3, 6, 9]);

        let last = resolved.columns().len() - 1;
        let values: Vec<&str> = resolved
            .cells()
            .iter()
            .filter(|c| {
                c.kind == TableCellKind::SummaryValue
                    && c.left == last
                    && summary_rows.contains(&c.top)
            })
            .map(|c| c.content.as_str())
            .collect();
        assert_eq!(values, ["1", "2", "3"]);
    }

    #[test]
    fn test_tabulate_summarise_rejects_a_non_numeric_column_for_numeric_ops() {
        let reader = reader_with_sales();
        match resolve_table_with_reader(
            validate("TABULATE * FROM sales SUMMARISE mean OF name"),
            &reader,
        ) {
            Ok(_) => panic!("expected mean OF a text column to error"),
            Err(GgsqlError::ValidationError(msg)) => assert!(msg.contains("numeric")),
            Err(e) => panic!("expected a ValidationError, got {e:?}"),
        }
    }

    #[test]
    fn test_tabulate_summarise_rejects_a_column_outside_the_selection() {
        let reader = reader_with_sales();
        match resolve_table_with_reader(
            validate("TABULATE id FROM sales SUMMARISE mean OF name"),
            &reader,
        ) {
            Ok(_) => panic!("expected a non-selection column to error"),
            Err(GgsqlError::ValidationError(msg)) => {
                assert!(msg.contains("no column 'name'"))
            }
            Err(e) => panic!("expected a ValidationError, got {e:?}"),
        }
    }

    #[test]
    fn test_tabulate_summarise_skips_the_null_group_under_missing_drop() {
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE t AS SELECT * FROM (VALUES ('a', 1), (NULL, 2), ('b', 3)) \
                 AS t(name, sales)",
            )
            .unwrap();

        let resolved = resolve_table_with_reader(
            validate(
                "TABULATE * FROM t FACET name SETTING place => 'top', missing => 'drop' \
             SUMMARISE mean OF sales",
            ),
            &reader,
        )
        .unwrap();

        // Header + per surviving group (heading, data row, summary row).
        assert_eq!(resolved.rows().len(), 7);
        assert_eq!(summary_row_indices(&resolved).len(), 2);
    }

    #[test]
    fn test_tabulate_summarise_clauses_stay_in_clause_order() {
        let reader = reader_with_region_sales();
        let resolved = resolve_table_with_reader(
            validate("TABULATE * FROM t SUMMARISE mean OF sales SUMMARISE median OF sales"),
            &reader,
        )
        .unwrap();

        let labels: Vec<(usize, &str)> = resolved
            .cells()
            .iter()
            .filter(|c| c.kind == TableCellKind::SummaryLabel && !c.content.is_empty())
            .map(|c| (c.top, c.content.as_str()))
            .collect();
        // Anti-alphabetical: clause order, not any other ordering, decides.
        assert_eq!(labels, [(4, "mean"), (5, "median")]);
    }
}
