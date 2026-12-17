//! Plot builder - converts tree-sitter CST to typed Plot
//!
//! Takes a tree-sitter parse tree and builds a typed Plot,
//! handling all the node types defined in the grammar.

use crate::naming;
use crate::plot::layer::geom::Geom;
use crate::plot::projection::resolve_coord;
use crate::plot::scale::{color_to_hex, is_color_aesthetic, is_user_facet_aesthetic, Transform};
use crate::plot::*;
use crate::table::*;
use crate::{GgsqlError, Result, Spec};
use std::collections::HashMap;
use tree_sitter::Node;

use super::source_tree::error_at;
use super::SourceTree;

// ============================================================================
// Basic Type Parsers
// ============================================================================

/// Extract 'name' and 'value' field nodes from an assignment-like node
///
/// Returns (name_node, value_node) without any interpretation.
/// Works for both patterns:
/// - `name => value` (SETTING, PROJECT, TITLE, LABEL)
/// - `value AS name` (MAPPING explicit_mapping)
///
/// Caller is responsible for interpreting the nodes based on their context.
fn extract_name_value_nodes<'a>(node: &'a Node<'a>, context: &str) -> Result<(Node<'a>, Node<'a>)> {
    let name_node = node
        .child_by_field_name("name")
        .ok_or_else(|| error_at(format!("Missing 'name' field in {}", context), node))?;

    let value_node = node
        .child_by_field_name("value")
        .ok_or_else(|| error_at(format!("Missing 'value' field in {}", context), node))?;

    Ok((name_node, value_node))
}

/// Parse a string node, removing quotes and processing escape sequences
fn parse_string_node(node: &Node, source: &SourceTree) -> String {
    let text = source.get_text(node);
    let unquoted = text.trim_matches(|c| c == '\'' || c == '"');
    process_escape_sequences(unquoted)
}

/// Strip one pair of surrounding backticks/double quotes from a quoted
/// identifier (a bare identifier passes through unchanged) — not via
/// `trim_matches`, which would also eat the other quote character if it
/// appears unescaped at the edges of the content.
fn parse_identifier_node(node: &Node, source: &SourceTree) -> String {
    let text = source.get_text(node);
    for quote in ['`', '"'] {
        if let Some(inner) = text.strip_prefix(quote).and_then(|s| s.strip_suffix(quote)) {
            return inner.to_string();
        }
    }
    text
}

/// Process escape sequences in a string (e.g., \n, \t, \\, \')
fn process_escape_sequences(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => result.push('\n'),
                Some('t') => result.push('\t'),
                Some('r') => result.push('\r'),
                Some('\\') => result.push('\\'),
                Some('\'') => result.push('\''),
                Some('"') => result.push('"'),
                Some(other) => {
                    // Unknown escape sequence - keep as-is
                    result.push('\\');
                    result.push(other);
                }
                None => result.push('\\'), // Trailing backslash
            }
        } else {
            result.push(c);
        }
    }

    result
}

/// Parse a number node into f64
fn parse_number_node(node: &Node, source: &SourceTree) -> Result<f64> {
    let text = source.get_text(node);
    text.parse::<f64>()
        .map_err(|e| error_at(format!("Failed to parse number '{}': {}", text, e), node))
}

/// Parse a boolean node
fn parse_boolean_node(node: &Node, source: &SourceTree) -> bool {
    let text = source.get_text(node);
    text == "true"
}

fn parse_infinity_node(node: &Node, source: &SourceTree) -> f64 {
    let text = source.get_text(node);
    if text.starts_with('-') {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    }
}

/// Parse an array node into Vec<ArrayElement>
fn parse_array_node(node: &Node, source: &SourceTree) -> Result<Vec<ArrayElement>> {
    let mut values = Vec::new();

    // Find all array_element nodes
    let query = "(array_element) @elem";
    let array_elements = source.find_nodes(node, query);

    for array_element in array_elements {
        // array_element is a choice node, so it has exactly one child
        let elem_child = array_element
            .child(0)
            .ok_or_else(|| error_at("Invalid array_element: missing child", &array_element))?;

        let value = match elem_child.kind() {
            "string" => ArrayElement::String(parse_string_node(&elem_child, source)),
            "number" => ArrayElement::Number(parse_number_node(&elem_child, source)?),
            "boolean" => ArrayElement::Boolean(parse_boolean_node(&elem_child, source)),
            "null_literal" => ArrayElement::Null,
            "infinity" => ArrayElement::Number(parse_infinity_node(&elem_child, source)),
            _ => {
                return Err(error_at(
                    format!("Invalid array element type: {}", elem_child.kind()),
                    &elem_child,
                ));
            }
        };
        values.push(value);
    }

    Ok(values)
}

/// Parse a value node directly (string, number, boolean, array, or null)
fn parse_value_node(node: &Node, source: &SourceTree, context: &str) -> Result<ParameterValue> {
    match node.kind() {
        "string" => {
            let value = parse_string_node(node, source);
            Ok(ParameterValue::String(value))
        }
        "number" => {
            let num = parse_number_node(node, source)?;
            Ok(ParameterValue::Number(num))
        }
        "boolean" => {
            let bool_val = parse_boolean_node(node, source);
            Ok(ParameterValue::Boolean(bool_val))
        }
        "array" => {
            let values = parse_array_node(node, source)?;
            Ok(ParameterValue::Array(values))
        }
        "null_literal" => Ok(ParameterValue::Null),
        "infinity" => Ok(ParameterValue::Number(parse_infinity_node(node, source))),
        _ => Err(error_at(
            format!("Unexpected {} value type: {}", context, node.kind()),
            node,
        )),
    }
}

/// Parse a data source node (identifier or string file path)
fn parse_data_source(node: &Node, source: &SourceTree) -> DataSource {
    match node.kind() {
        "string" => {
            let path = parse_string_node(node, source);
            DataSource::FilePath(path)
        }
        _ => {
            let text = source.get_text(node);
            DataSource::Identifier(text)
        }
    }
}

/// Parse a literal_value node into an AestheticValue::Literal
fn parse_literal_value(node: &Node, source: &SourceTree) -> Result<AestheticValue> {
    // literal_value is a choice(), so it has exactly one child
    let child = node.child(0).unwrap();
    let value = parse_value_node(&child, source, "literal")?;

    // Arrays cannot be used as literal values in aesthetic mappings
    // (null is allowed as a sentinel to remove global mappings)
    if matches!(value, ParameterValue::Array(_)) {
        return Err(error_at(
            "Arrays cannot be used as literal values in aesthetic mappings",
            node,
        ));
    }

    Ok(AestheticValue::Literal(value))
}

// ============================================================================
// AST Building
// ============================================================================

/// Build a Plot struct from a tree-sitter parse tree
pub fn build_ast(source: &SourceTree) -> Result<Vec<Spec>> {
    let root = source.root();

    // Check if root is a query node
    if root.kind() != "query" {
        return Err(error_at(
            format!("Expected 'query' root node, got '{}'", root.kind()),
            &root,
        ));
    }

    // Extract SQL portion node (if exists)
    let query = "(sql_portion) @sql";
    let sql_portion_node = source.find_node(&root, query);

    // Check if last SQL statement is SELECT
    let last_is_select = if let Some(sql_node) = sql_portion_node {
        check_last_statement_is_select(&sql_node, source)
    } else {
        false
    };

    // A single alternation query visits the tree once and yields
    // visualise_statement/tabulate_statement nodes already in document order,
    // so they arrive correctly interleaved (e.g. `VISUALISE ... TABULATE ...`).
    let stmt_nodes = source.find_nodes(
        &root,
        r#"
            [
              (visualise_statement) @stmt
              (tabulate_statement) @stmt
            ]
        "#,
    );

    let mut specs = Vec::new();
    for stmt_node in stmt_nodes {
        // Build the spec, then check the shared "FROM after a trailing
        // SELECT" restriction once for whichever kind it is — VISUALISE FROM
        // and TABULATE FROM both forbid it, differing only in keyword.
        let (has_from, keyword, spec) = match stmt_node.kind() {
            "visualise_statement" => {
                let plot = build_visualise_statement(&stmt_node, source)?;
                (
                    plot.source.is_some(),
                    "VISUALISE",
                    Spec::Plot(Box::new(plot)),
                )
            }
            "tabulate_statement" => {
                let table = build_tabulate_statement(&stmt_node, source)?;
                (
                    table.source.is_some(),
                    "TABULATE",
                    Spec::Table(Box::new(table)),
                )
            }
            other => {
                return Err(GgsqlError::InternalError(format!(
                    "Unexpected top-level statement kind: '{}'",
                    other
                )));
            }
        };

        if has_from && last_is_select {
            return Err(error_at(
                format!(
                    "Cannot use {keyword} FROM when the last SQL statement is SELECT. \
                     Use either 'SELECT ... {keyword}' or remove the SELECT and use \
                     '{keyword} FROM ...'."
                ),
                &stmt_node,
            ));
        }

        specs.push(spec);
    }

    Ok(specs)
}

/// Build a single Plot from a visualise_statement node
fn build_visualise_statement(node: &Node, source: &SourceTree) -> Result<Plot> {
    let mut spec = Plot::new();

    // Walk through children of visualise_statement
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "VISUALISE" | "VISUALIZE" | "FROM" => {
                // Skip keywords
                continue;
            }
            "global_mapping" => {
                // Parse global mapping (may include wildcard and/or explicit mappings)
                spec.global_mappings = parse_mapping(&child, source)?;
            }
            "wildcard_mapping" => {
                // Handle standalone wildcard (*) mapping
                spec.global_mappings.wildcard = true;
            }
            "single_source_from" => {
                if let Some(source_node) = child.child_by_field_name("source") {
                    spec.source = Some(parse_data_source(&source_node, source));
                }
            }
            "viz_clause" => {
                // Process visualization clause
                process_viz_clause(&child, source, &mut spec)?;
            }
            _ => {
                // Unknown node type - skip for now
                continue;
            }
        }
    }

    // Resolve coord (infer from mappings and layer types if not explicit)
    // This must happen after parsing but before initialize_aesthetic_context()
    let layer_mappings: Vec<&Mappings> = spec.layers.iter().map(|l| &l.mappings).collect();
    let layer_geom_types: Vec<GeomType> = spec.layers.iter().map(|l| l.geom.geom_type()).collect();
    if let Some(inferred) = resolve_coord(
        spec.project.as_ref(),
        &spec.global_mappings,
        &layer_mappings,
        &layer_geom_types,
    )
    .map_err(|e| error_at(e, node))?
    {
        spec.project = Some(inferred);
    }

    // Initialize aesthetic context based on coord and facet
    // This must happen after all clauses are processed (especially PROJECT and FACET)
    spec.initialize_aesthetic_context();

    // Transform all aesthetic keys from user-facing (x/y or angle/radius) to internal (pos1/pos2)
    // This enables generic handling throughout the pipeline and must happen before merge
    // since geom definitions use internal names for their supported/required aesthetics
    spec.transform_aesthetics_to_internal();

    // Note: Annotation layer processing (moving parameters to mappings) now happens
    // during execution in process_annotation_layer(), not during parsing.
    // This keeps all annotation-specific logic in one place.

    Ok(spec)
}

/// Build the selection items of a column_selection node in written order
fn build_selection_items(node: &Node, source: &SourceTree) -> Result<Vec<SelectionItem>> {
    let mut items = Vec::new();
    for elem in source.find_nodes(node, "(mapping_element) @elem") {
        let child = elem
            .child(0)
            .ok_or_else(|| error_at("Invalid mapping_element: missing child", &elem))?;
        let item = match child.kind() {
            "wildcard_mapping" => SelectionItem::Wildcard,
            "implicit_mapping" | "identifier" => SelectionItem::Column {
                id: naming::unquote_ident(&source.get_text(&child)),
                alias: None,
            },
            "explicit_mapping" => {
                let (name_node, value_node) = extract_name_value_nodes(&child, "column selection")?;
                let value_child = value_node.child(0).ok_or_else(|| {
                    error_at("Invalid column selection item: missing value", &value_node)
                })?;
                let alias = naming::unquote_ident(&source.get_text(&name_node));
                match value_child.kind() {
                    "column_reference" => SelectionItem::Column {
                        id: naming::unquote_ident(&source.get_text(&value_child)),
                        alias: Some(alias),
                    },
                    "literal_value" => SelectionItem::Constant {
                        value: source.get_text(&value_child),
                        alias,
                    },
                    _ => {
                        return Err(error_at(
                            format!(
                                "Invalid column selection value type: {}",
                                value_child.kind()
                            ),
                            &value_child,
                        ))
                    }
                }
            }
            _ => {
                return Err(error_at(
                    format!("Invalid column selection item: {}", child.kind()),
                    &child,
                ))
            }
        };
        items.push(item);
    }
    Ok(items)
}

/// Build a single Table from a tabulate_statement node
fn build_tabulate_statement(node: &Node, source: &SourceTree) -> Result<Table> {
    let mut table = Table::new();

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "column_selection" => {
                table.selection = build_selection_items(&child, source)?;
            }
            "single_source_from" => {
                if let Some(source_node) = child.child_by_field_name("source") {
                    table.source = Some(parse_data_source(&source_node, source));
                }
            }
            "tab_clause" => {
                process_tab_clause(&child, source, &mut table)?;
            }
            _ => {}
        }
    }

    Ok(table)
}

/// Process a table clause node
fn process_tab_clause(node: &Node, source: &SourceTree, table: &mut Table) -> Result<()> {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "title_clause" => {
                let new_titles = build_titles(&child, source)?;
                table.titles.merge(new_titles);
            }
            "span_clause" => {
                table
                    .spans
                    .push(build_span_clause(&child, source, table.spans.len())?);
            }
            "format_clause" => {
                table.formats.push(build_format_clause(&child, source)?);
            }
            "summarise_clause" => {
                table
                    .summaries
                    .push(build_summarise_clause(&child, source)?);
            }
            "facet_clause" => {
                let facet = build_facet(&child, source)?;
                if facet.is_grid() {
                    return Err(error_at("TABULATE FACET does not support BY", &child));
                }
                if table.facet.is_some() {
                    return Err(error_at("TABULATE supports a single FACET clause", &child));
                }
                table.facet = Some(facet);
            }
            _ => {}
        }
    }

    Ok(())
}

/// Build a Spanner from a span_clause node: SPAN id OVER col, ... [SETTING ...]
///
/// `span_idx` is the span's position in the table, used to name anonymous
/// (`SPAN NULL`) spanners.
fn build_span_clause(node: &Node, source: &SourceTree, span_idx: usize) -> Result<Spanner> {
    let id_node = node
        .child_by_field_name("id")
        .ok_or_else(|| error_at("Missing 'id' field in SPAN clause", node))?;
    // `id` is unquoted like every other column reference, so it compares
    // equal to a later OVER/TITLE reference. `label` is used only for display.
    let (id, label) = match id_node.kind() {
        "identifier" => (
            naming::unquote_ident(&source.get_text(&id_node)),
            Some(parse_identifier_node(&id_node, source)),
        ),
        "null_literal" => (naming::anonymous_span_id(span_idx), None),
        _ => {
            return Err(error_at(
                format!(
                    "SPAN id must be an identifier or null, got: {}",
                    id_node.kind()
                ),
                &id_node,
            ));
        }
    };

    let columns_node = source
        .find_node(node, "(column_list) @cols")
        .ok_or_else(|| error_at("Missing columns in SPAN clause", node))?;
    let columns = parse_column_list(&columns_node, source)?;

    let settings = match source.find_node(node, "(setting_clause) @s") {
        Some(setting_node) => parse_setting_clause(&setting_node, source)?,
        None => Parameters::new(),
    };

    Ok(Spanner {
        id,
        label,
        columns,
        settings,
    })
}

/// Build a Summary from a summarise_clause node:
/// SUMMARISE [GROUP|GRAND] <operation> OF col, ... [SETTING ...]
fn build_summarise_clause(node: &Node, source: &SourceTree) -> Result<Summary> {
    let operation_node = node
        .child_by_field_name("operation")
        .ok_or_else(|| error_at("Missing operation in SUMMARISE clause", node))?;
    let operation = match operation_node.kind() {
        "string" => SummaryOperation::Template(parse_string_node(&operation_node, source)),
        _ => SummaryOperation::Stat(naming::unquote_ident(&source.get_text(&operation_node))),
    };

    let scope = match node.child_by_field_name("scope") {
        Some(scope_node) => match source.get_text(&scope_node).to_lowercase().as_str() {
            "group" => SummaryScope::Group,
            "grand" => SummaryScope::Grand,
            text => {
                return Err(error_at(
                    format!(
                        "Unknown SUMMARISE scope: '{}'. Valid scopes: group, grand",
                        text
                    ),
                    &scope_node,
                ))
            }
        },
        None => SummaryScope::Group,
    };

    let columns_node = source
        .find_node(node, "(column_list) @cols")
        .ok_or_else(|| error_at("Missing columns in SUMMARISE clause", node))?;
    let columns = parse_column_list(&columns_node, source)?;

    // A repeated column would aggregate twice into the same cell — meaningless
    // rather than redundant, so reject it.
    let mut seen = std::collections::HashSet::new();
    let mut duplicates: Vec<&str> = Vec::new();
    for column in &columns {
        if !seen.insert(column) && !duplicates.contains(&column.as_str()) {
            duplicates.push(column);
        }
    }
    if !duplicates.is_empty() {
        return Err(error_at(
            format!(
                "Duplicate columns in SUMMARISE clause: {}",
                crate::and_list_quoted(&duplicates, '\'')
            ),
            &columns_node,
        ));
    }

    let settings = match source.find_node(node, "(setting_clause) @s") {
        Some(setting_node) => parse_setting_clause(&setting_node, source)?,
        None => Parameters::new(),
    };

    Ok(Summary {
        operation,
        scope,
        columns,
        settings,
    })
}

/// Build a Format from a format_clause node: FORMAT [ANY|BODY|STUB] (*|col, ...) [SETTING ...] [LABEL ...]
fn build_format_clause(node: &Node, source: &SourceTree) -> Result<Format> {
    let target = parse_format_target_identifier(node, source)?;

    let wildcard = source.has_node(node, &["wildcard_mapping"]);
    let columns = match source.find_node(node, "(column_list) @cols") {
        Some(columns_node) => parse_column_list(&columns_node, source)?,
        // Grammar guarantees a wildcard when there is no column list;
        // setup_formats expands it to the data's columns.
        None if wildcard => Vec::new(),
        None => return Err(error_at("Missing columns in FORMAT clause", node)),
    };

    let settings = match source.find_node(node, "(setting_clause) @s") {
        Some(setting_node) => parse_setting_clause(&setting_node, source)?,
        None => Parameters::new(),
    };

    let mut label_spec = zygos::LabelSpec::new();
    if let Some(label_node) = source.find_node(node, "(label_clause) @l") {
        label_spec = parse_label_clause(&label_node, source)?;
    }

    Ok(Format {
        columns,
        wildcard,
        target,
        settings,
        label_spec,
    })
}

/// Parse a FORMAT clause's optional target identifier: `BODY`/`STUB` make a
/// section claim, while `ANY` or a missing identifier makes none (`None`).
fn parse_format_target_identifier(
    node: &Node,
    source: &SourceTree,
) -> Result<Option<ColumnSection>> {
    let Some(target_node) = source.find_node(node, "(format_target_identifier) @t") else {
        return Ok(None);
    };

    match source.get_text(&target_node).to_lowercase().as_str() {
        "any" => Ok(None),
        "body" => Ok(Some(ColumnSection::Body)),
        "stub" => Ok(Some(ColumnSection::Stub)),
        text => Err(error_at(
            format!(
                "Unknown FORMAT target: '{}'. Valid targets: any, body, stub",
                text
            ),
            &target_node,
        )),
    }
}

/// Process a visualization clause node
fn process_viz_clause(node: &Node, source: &SourceTree, spec: &mut Plot) -> Result<()> {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "draw_clause" => {
                let layer = build_layer(&child, source)?;
                spec.layers.push(layer);
            }
            "place_clause" => {
                let layer = build_place_layer(&child, source)?;
                spec.layers.push(layer);
            }
            "scale_clause" => {
                let scale = build_scale(&child, source)?;
                spec.scales.push(scale);
            }
            "facet_clause" => {
                let facet = build_facet(&child, source)?;
                // Plots support a single variable per dimension: every
                // variable maps to the same internal aesthetic
                // (facet1/facet2), so extra variables would be silently
                // dropped. Error instead of mis-faceting. (TABULATE FACET
                // supports multiple variables.)
                let too_many = match &facet.layout {
                    FacetLayout::Wrap { variables } => variables.len() > 1,
                    FacetLayout::Grid { row, column } => row.len() > 1 || column.len() > 1,
                };
                if too_many {
                    return Err(error_at(
                        "FACET currently supports a single variable per dimension; \
                         multiple facet variables are not yet supported",
                        &child,
                    ));
                }
                if spec.facet.is_some() {
                    return Err(error_at("VISUALISE supports a single FACET clause", &child));
                }
                spec.facet = Some(facet);
            }
            "project_clause" => {
                spec.project = Some(build_project(&child, source)?);
            }
            "title_clause" => {
                let new_titles = build_titles(&child, source)?;
                spec.titles.merge(new_titles);
            }
            _ => {
                // Unknown clause type
                continue;
            }
        }
    }

    Ok(())
}

// ============================================================================
// Mapping Building
// ============================================================================

/// Parse mapping elements from a node containing mappings and return a Mappings struct
/// Used by global_mapping (VISUALISE), mapping_clause (MAPPING), and remapping_clause (REMAPPING)
/// Tree-sitter recursively finds mapping_element nodes within the nested mapping_list
fn parse_mapping(node: &Node, source: &SourceTree) -> Result<Mappings> {
    let mut mappings = Mappings::new();

    // Find all mapping_element nodes (recursively searches within mapping_list if present)
    let query = "(mapping_element) @elem";
    let mapping_nodes = source.find_nodes(node, query);

    for mapping_node in mapping_nodes {
        parse_mapping_element(&mapping_node, source, &mut mappings)?;
    }

    Ok(mappings)
}

/// Parse a mapping_element: wildcard, explicit, or implicit mapping
/// Shared by both global (VISUALISE) and layer (MAPPING) mappings
fn parse_mapping_element(node: &Node, source: &SourceTree, mappings: &mut Mappings) -> Result<()> {
    // mapping_element is a choice node, so it has exactly one child
    let child = node
        .child(0)
        .ok_or_else(|| error_at("Invalid mapping_element: missing child", node))?;

    match child.kind() {
        "wildcard_mapping" => {
            mappings.wildcard = true;
        }
        "explicit_mapping" => {
            let (aesthetic, value) = parse_explicit_mapping(&child, source)?;
            mappings.insert(normalise_aes_name(&aesthetic), value);
        }
        "implicit_mapping" | "identifier" => {
            let name = naming::unquote_ident(&source.get_text(&child));
            mappings.insert(
                normalise_aes_name(&name),
                AestheticValue::standard_column(&name),
            );
        }
        _ => {
            return Err(error_at(
                format!("Invalid mapping_element child type: {}", child.kind()),
                &child,
            ));
        }
    }
    Ok(())
}

/// Parse an explicit_mapping node (value AS aesthetic)
/// Returns (aesthetic_name, value)
fn parse_explicit_mapping(node: &Node, source: &SourceTree) -> Result<(String, AestheticValue)> {
    // Extract name and value nodes using field-based queries
    let (name_node, value_node) = extract_name_value_nodes(node, "explicit mapping")?;

    // Parse aesthetic name
    let aesthetic = source.get_text(&name_node);

    // Parse value (mapping_value has exactly one child: column_reference or literal_value)
    let value_child = value_node
        .child(0)
        .ok_or_else(|| error_at("Invalid explicit mapping: missing value", &value_node))?;

    let value = match value_child.kind() {
        "column_reference" => {
            AestheticValue::standard_column(naming::unquote_ident(&source.get_text(&value_child)))
        }
        "literal_value" => parse_literal_value(&value_child, source)?,
        _ => {
            return Err(error_at(
                format!(
                    "Invalid explicit mapping value type: {}",
                    value_child.kind()
                ),
                &value_child,
            ));
        }
    };

    Ok((aesthetic, value))
}

// ============================================================================
// Layer Building
// ============================================================================

/// Build a Layer from a draw_clause node
/// Syntax: DRAW geom [MAPPING col AS x, ... [FROM source]] [REMAPPING stat AS aes, ...] [SETTING param => val, ...] [PARTITION BY col, ...] [FILTER condition]
fn build_layer(node: &Node, source: &SourceTree) -> Result<Layer> {
    let mut geom = Geom::point(); // default
    let mut aesthetics = Mappings::new();
    let mut remappings = Mappings::new();
    let mut parameters = Parameters::new();
    let mut partition_by = Vec::new();
    let mut filter = None;
    let mut order_by = None;
    let mut layer_source = None;

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "geom_type" => {
                let geom_text = source.get_text(&child);
                geom = parse_geom_type(&geom_text).map_err(|e| error_at(e.message(), &child))?;
            }
            "mapping_clause" => {
                // Parse aesthetic mappings and optional data source
                aesthetics = parse_mapping(&child, source)?;
                layer_source = child
                    .child_by_field_name("layer_source")
                    .map(|src| parse_data_source(&src, source));
            }
            "remapping_clause" => {
                // Parse stat result remappings (same syntax as mapping_clause)
                remappings = parse_mapping(&child, source)?;
            }
            "setting_clause" => {
                parameters = parse_setting_clause(&child, source)?;
            }
            "partition_clause" => {
                partition_by = parse_partition_clause(&child, source)?;
            }
            "filter_clause" => {
                filter = Some(parse_filter_clause(&child, source)?);
            }
            "order_clause" => {
                order_by = Some(parse_order_clause(&child, source)?);
            }
            _ => {
                // Skip keywords and punctuation
                continue;
            }
        }
    }

    // Extract position from parameters if present, otherwise use geom default
    let position = if let Some(ParameterValue::String(pos_str)) = parameters.remove("position") {
        pos_str.parse().unwrap()
    } else {
        // Check geom's default_params for position default
        geom.default_params()
            .iter()
            .find(|p| p.name == "position")
            .and_then(|p| p.to_parameter_value())
            .and_then(|v| match v {
                ParameterValue::String(s) => Some(s.parse().unwrap()),
                _ => None,
            })
            .unwrap_or_default()
    };

    let mut layer = Layer::new(geom);
    layer.position = position;
    layer.mappings = aesthetics;
    layer.remappings = remappings;
    layer.parameters = parameters;
    layer.partition_by = partition_by;
    layer.filter = filter;
    layer.order_by = order_by;
    layer.source = layer_source;

    Ok(layer)
}

/// Build an annotation Layer from a place_clause node
/// This is similar to build_layer but marks it as an annotation layer.
/// The transformation of position/required aesthetics from SETTING to mappings
/// happens later in Plot::transform_aesthetics_to_internal().
/// Syntax: PLACE geom [MAPPING col AS x, ...] [SETTING param => val, ...] [FILTER condition]
fn build_place_layer(node: &Node, source: &SourceTree) -> Result<Layer> {
    // Build the layer using standard logic
    let mut layer = build_layer(node, source)?;

    // Mark as annotation layer
    // Array recycling happens later during SQL generation in process_annotation_layer()
    layer.source = Some(DataSource::Annotation);

    Ok(layer)
}

/// Parse a setting_clause: SETTING param => value, ...
fn parse_setting_clause(node: &Node, source: &SourceTree) -> Result<Parameters> {
    let mut parameters = Parameters::new();

    // Find all parameter_assignment nodes
    let query = "(parameter_assignment) @param";
    let param_nodes = source.find_nodes(node, query);

    for param_node in param_nodes {
        let (param, mut value) = parse_parameter_assignment(&param_node, source)?;
        if is_color_aesthetic(&param) {
            if let ParameterValue::String(color) = value {
                value = ParameterValue::String(
                    color_to_hex(&color).map_err(|e| error_at(e, &param_node))?,
                );
            }
        }
        parameters.insert(param, value);
    }

    Ok(parameters)
}

/// Parse a parameter_assignment: param => value
fn parse_parameter_assignment(
    node: &Node,
    source: &SourceTree,
) -> Result<(String, ParameterValue)> {
    // Extract name and value nodes using field-based queries
    let (name_node, value_node) = extract_name_value_nodes(node, "parameter assignment")?;

    // Parse parameter name (parameter_name is just an identifier)
    // Normalize British spellings (colour -> color) just like MAPPING clauses
    let param_name = normalise_aes_name(&source.get_text(&name_node));

    // Parse parameter value (parameter_value wraps the actual value node)
    let param_value = if let Some(value_child) = value_node.child(0) {
        parse_value_node(&value_child, source, "parameter")?
    } else {
        return Err(error_at(
            "Invalid parameter assignment: empty parameter_value",
            &value_node,
        ));
    };

    Ok((param_name, param_value))
}

/// Parse a partition_clause: PARTITION BY col1, col2, ...
///
/// Identifiers follow the same convention as MAPPING columns: stored
/// unquoted, re-quoted per dialect at SQL emission.
fn parse_partition_clause(node: &Node, source: &SourceTree) -> Result<Vec<String>> {
    let columns_node = source
        .find_node(node, "(column_list) @cols")
        .ok_or_else(|| error_at("Missing columns in PARTITION BY clause", node))?;
    parse_column_list(&columns_node, source)
}

/// Parse a filter_clause: FILTER <raw SQL expression>
///
/// Extracts the raw SQL text from the filter_expression and returns it verbatim.
/// This allows any valid SQL WHERE expression to be passed to the database backend.
fn parse_filter_clause(node: &Node, source: &SourceTree) -> Result<SqlExpression> {
    let query = "(filter_expression) @expr";

    if let Some(filter_text) = source.find_text(node, query) {
        Ok(SqlExpression::new(filter_text.trim().to_string()))
    } else {
        Err(error_at(
            "Could not find filter expression in filter clause",
            node,
        ))
    }
}

/// Parse an order_clause: ORDER BY date ASC, value DESC
fn parse_order_clause(node: &Node, source: &SourceTree) -> Result<SqlExpression> {
    let query = "(order_expression) @expr";

    if let Some(order_text) = source.find_text(node, query) {
        Ok(SqlExpression::new(order_text.trim().to_string()))
    } else {
        Err(error_at(
            "Could not find order expression in order clause",
            node,
        ))
    }
}

/// Parse a geom_type node text into a Geom
pub(crate) fn parse_geom_type(text: &str) -> Result<Geom> {
    match text.to_lowercase().as_str() {
        "point" => Ok(Geom::point()),
        "line" => Ok(Geom::line()),
        "path" => Ok(Geom::path()),
        "bar" => Ok(Geom::bar()),
        "area" => Ok(Geom::area()),
        "tile" => Ok(Geom::tile()),
        "polygon" => Ok(Geom::polygon()),
        "ribbon" => Ok(Geom::ribbon()),
        "histogram" => Ok(Geom::histogram()),
        "density" => Ok(Geom::density()),
        "smooth" => Ok(Geom::smooth()),
        "boxplot" => Ok(Geom::boxplot()),
        "violin" => Ok(Geom::violin()),
        "text" => Ok(Geom::text()),
        "segment" => Ok(Geom::segment()),
        "arrow" => Ok(Geom::arrow()),
        "rule" => Ok(Geom::rule()),
        "range" => Ok(Geom::range()),
        "spatial" => Ok(Geom::spatial()),
        _ => Err(GgsqlError::parse(format!("Unknown geom type: {}", text))),
    }
}

// ============================================================================
// Scale Building
// ============================================================================

/// Build a Scale from a scale_clause node
/// SCALE [TYPE] aesthetic [FROM ...] [TO ...] [VIA ...] [SETTING ...] [LABEL ...]
fn build_scale(node: &Node, source: &SourceTree) -> Result<Scale> {
    let mut aesthetic = String::new();
    let mut scale_type: Option<ScaleType> = None;
    let mut input_range: Option<Vec<ArrayElement>> = None;
    let mut explicit_input_range = false;
    let mut output_range: Option<OutputRange> = None;
    let mut transform: Option<Transform> = None;
    let mut explicit_transform = false;
    let mut properties = Parameters::new();
    let mut label_spec = zygos::LabelSpec::new();

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "SCALE" | "SETTING" | "=>" | "," | "FROM" | "TO" | "VIA" | "LABEL" => continue, // Skip keywords
            "scale_type_identifier" => {
                // Parse scale type: CONTINUOUS, DISCRETE, BINNED, DATE, DATETIME
                let type_text = source.get_text(&child);
                scale_type = Some(
                    parse_scale_type_identifier(&type_text)
                        .map_err(|e| error_at(e.message(), &child))?,
                );
            }
            "aesthetic_name" => {
                aesthetic = normalise_aes_name(&source.get_text(&child));
            }
            "scale_from_clause" => {
                // Parse FROM [array] -> input_range
                input_range = Some(parse_scale_from_clause(&child, source)?);
                // Mark as explicit input range (user specified FROM clause)
                explicit_input_range = true;
            }
            "scale_to_clause" => {
                // Parse TO [array | identifier] -> output_range
                output_range = Some(parse_scale_to_clause(&child, source)?);
            }
            "scale_via_clause" => {
                // Parse VIA identifier -> transform
                transform = Some(parse_scale_via_clause(&child, source)?);
                // Mark as explicit transform (user specified VIA clause)
                explicit_transform = true;
            }
            "setting_clause" => {
                // Reuse existing setting_clause parser
                properties = parse_setting_clause(&child, source)?;
            }
            "label_clause" => {
                // Parse LABEL 'A' => 'Alpha', 'B' => 'Beta', * => '{} units'
                label_spec = parse_label_clause(&child, source)?;
            }
            _ => {}
        }
    }

    if aesthetic.is_empty() {
        return Err(error_at("Scale clause missing aesthetic name", node));
    }

    // Replace colour palettes by their hex codes in output_range
    if is_color_aesthetic(&aesthetic) {
        if let Some(OutputRange::Array(ref elements)) = output_range {
            let hex_codes: Vec<ArrayElement> = elements
                .iter()
                .map(|elem| {
                    if let ArrayElement::String(color) = elem {
                        color_to_hex(color).map(ArrayElement::String)
                    } else {
                        Ok(elem.clone())
                    }
                })
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| error_at(e, node))?;
            output_range = Some(OutputRange::Array(hex_codes));
        }
    }

    // Validate facet aesthetics cannot have output ranges (TO clause)
    // Note: This check uses user-facing names since we're in the parser, before transformation
    if is_user_facet_aesthetic(&aesthetic) && output_range.is_some() {
        return Err(GgsqlError::ValidationError(format!(
            "SCALE {}: facet variables cannot have output ranges (TO clause)",
            aesthetic
        )));
    }

    Ok(Scale {
        aesthetic,
        scale_type,
        input_range,
        explicit_input_range,
        output_range,
        transform,
        explicit_transform,
        properties,
        resolved: false,
        label_spec,
        panels: None,
    })
}

/// Parse scale type identifier (CONTINUOUS, DISCRETE, BINNED, ORDINAL, IDENTITY)
pub(crate) fn parse_scale_type_identifier(text: &str) -> Result<ScaleType> {
    match text.to_lowercase().as_str() {
        "continuous" => Ok(ScaleType::continuous()),
        "discrete" => Ok(ScaleType::discrete()),
        "binned" => Ok(ScaleType::binned()),
        "ordinal" => Ok(ScaleType::ordinal()),
        "identity" => Ok(ScaleType::identity()),
        _ => Err(GgsqlError::parse(format!(
            "Unknown scale type: '{}'. Valid types: continuous, discrete, binned, ordinal, identity",
            text
        ))),
    }
}

/// Parse FROM clause: FROM [array]
fn parse_scale_from_clause(node: &Node, source: &SourceTree) -> Result<Vec<ArrayElement>> {
    let query = "(array) @arr";
    let array_node = source
        .find_node(node, query)
        .ok_or_else(|| error_at("FROM clause missing array", node))?;
    parse_array_node(&array_node, source)
}

/// Parse TO clause: TO [array | identifier]
fn parse_scale_to_clause(node: &Node, source: &SourceTree) -> Result<OutputRange> {
    // Try array first
    let array_query = "(array) @arr";
    if let Some(array_node) = source.find_node(node, array_query) {
        let elements = parse_array_node(&array_node, source)?;
        return Ok(OutputRange::Array(elements));
    }

    // Try identifier (palette name)
    let ident_query = "[(identifier) (bare_identifier) (quoted_identifier)] @id";
    if let Some(ident_node) = source.find_node(node, ident_query) {
        let palette_name = source.get_text(&ident_node);
        return Ok(OutputRange::Palette(palette_name));
    }

    Err(error_at(
        "TO clause must contain either an array or identifier",
        node,
    ))
}

/// Parse VIA clause: VIA identifier
fn parse_scale_via_clause(node: &Node, source: &SourceTree) -> Result<Transform> {
    let query = "[(identifier) (bare_identifier) (quoted_identifier)] @id";
    let ident_node = source
        .find_node(node, query)
        .ok_or_else(|| error_at("VIA clause missing transform identifier", node))?;

    let transform_name = source.get_text(&ident_node);
    Transform::from_name(&transform_name).ok_or_else(|| {
        let mut message = format!(
            "Unknown transform: '{}'. Valid transforms are: {}",
            transform_name,
            crate::and_list_quoted(crate::plot::scale::ALL_TRANSFORM_NAMES, '\'')
        );
        if let Some(near) =
            crate::error::suggest(&transform_name, crate::plot::scale::ALL_TRANSFORM_NAMES)
        {
            message.push_str(&format!(" — did you mean `{}`?", near));
        }
        error_at(message, &ident_node)
    })
}

/// Parse LABEL clause: LABEL 'A' => 'Alpha', 'B' => 'Beta', 'internal' => NULL, * => '{} units'
///
/// Shared by `SCALE` (into `Scale::label_spec`) and `FORMAT` (into
/// `Format::label_spec`). Builds a [`zygos::LabelSpec`]: explicit entries
/// become renames (`Some`) or suppressions (`NULL`), the wildcard
/// `* => '...'` becomes the fallback template. Rename keys keep the
/// literal's type — `'A'` a string, `25` a number, `NULL` null — see
/// [`crate::format::key_value`].
fn parse_label_clause(node: &Node, source: &SourceTree) -> Result<zygos::LabelSpec> {
    let mut spec = zygos::LabelSpec::new();

    // Find all label_assignment nodes
    let query = "(label_assignment) @assign";
    let assignment_nodes = source.find_nodes(node, query);

    for assignment_node in assignment_nodes {
        // Extract name and value nodes using field-based queries
        let (name_node, value_node) = extract_name_value_nodes(&assignment_node, "label")?;

        // Check if 'name' is a wildcard
        let is_wildcard = name_node.kind() == "*";

        // Parse 'name' (from) value - wildcards, strings need unquoting, numbers are raw
        let from_value = match name_node.kind() {
            "*" => zygos::Value::Null, // unused; wildcards set the template
            "string" => zygos::Value::String(parse_string_node(&name_node, source).into()),
            "number" => {
                let text = source.get_text(&name_node);
                let number = text.parse::<f64>().map_err(|_| {
                    error_at(format!("Invalid number in LABEL: {}", text), &name_node)
                })?;
                zygos::Value::Number(number)
            }
            "null_literal" => zygos::Value::Null, // null key for labelling null values
            _ => {
                return Err(error_at(
                    format!("Invalid 'from' type in LABEL: {}", name_node.kind()),
                    &name_node,
                ));
            }
        };

        // Parse 'value' (to) - string or NULL
        let to_value: Option<String> = match value_node.kind() {
            "string" => Some(parse_string_node(&value_node, source)),
            "null_literal" => None, // NULL suppresses the label
            _ => {
                return Err(error_at(
                    format!("Invalid 'to' type in LABEL: {}", value_node.kind()),
                    &value_node,
                ));
            }
        };

        if is_wildcard {
            // Wildcard: * => 'template'
            if let Some(tmpl) = to_value {
                spec.set_template(&tmpl);
            }
        } else {
            // Explicit mapping: 'A' => 'Alpha' or 'internal' => NULL
            match to_value {
                Some(label) => spec.rename(from_value, label),
                None => spec.suppress(from_value),
            };
        }
    }

    Ok(spec)
}

// ============================================================================
// Facet Building
// ============================================================================

/// Build a Facet from a facet_clause node
///
/// FACET vars [BY vars] [SETTING ...]
/// - Single variable = wrap layout (no WRAP keyword needed)
/// - BY clause = grid layout
fn build_facet(node: &Node, source: &SourceTree) -> Result<Facet> {
    let mut row_vars = Vec::new();
    let mut column_vars = Vec::new();
    let mut properties = Parameters::new();

    let mut cursor = node.walk();
    let mut next_vars_are_cols = false;

    for child in node.children(&mut cursor) {
        match child.kind() {
            "FACET" => continue,
            "facet_by" => {
                next_vars_are_cols = true;
            }
            "column_list" => {
                // Parse list of variable names
                let vars = parse_column_list(&child, source)?;
                if next_vars_are_cols {
                    column_vars = vars;
                } else {
                    row_vars = vars;
                }
            }
            "setting_clause" => {
                // Reuse existing setting_clause parser
                properties = parse_setting_clause(&child, source)?;
            }
            _ => {}
        }
    }

    for (i, var) in row_vars.iter().chain(&column_vars).enumerate() {
        if row_vars
            .iter()
            .chain(&column_vars)
            .skip(i + 1)
            .any(|v| v == var)
        {
            return Err(error_at(
                format!("FACET lists '{var}' more than once"),
                node,
            ));
        }
    }

    // Determine layout variant: if column_vars is empty, it's a wrap layout
    let layout = if column_vars.is_empty() {
        FacetLayout::Wrap {
            variables: row_vars,
        }
    } else {
        FacetLayout::Grid {
            row: row_vars,
            column: column_vars,
        }
    };

    Ok(Facet {
        layout,
        properties,
        resolved: false,
    })
}

/// Parse identifier texts out of a column_list node
fn parse_column_list(node: &Node, source: &SourceTree) -> Result<Vec<String>> {
    let query = "(identifier) @col";
    Ok(source
        .find_texts(node, query)
        .iter()
        .map(|c| naming::unquote_ident(c))
        .collect())
}

// ============================================================================
// Project Building
// ============================================================================

/// Build a Projection from a project_clause node
///
/// Parses the new PROJECT syntax:
/// ```text
/// PROJECT [aesthetic, ...] TO coord_type [SETTING prop => value, ...]
/// ```
///
/// Aesthetics are optional and default to the coord's standard names.
fn build_project(node: &Node, source: &SourceTree) -> Result<Projection> {
    let mut coord_type_node: Option<Node> = None;
    let mut properties = Parameters::new();
    let mut user_aesthetics: Option<Vec<(String, Node)>> = None;

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "PROJECT" | "SETTING" | "TO" | "=>" | "," => continue,
            "project_aesthetics" => {
                let query = "(identifier) @aes";
                user_aesthetics = Some(
                    source
                        .find_nodes(&child, query)
                        .into_iter()
                        .map(|n| (source.get_text(&n), n))
                        .collect(),
                );
            }
            "project_type" => {
                coord_type_node = Some(child);
            }
            "project_properties" => {
                let query = "(project_property) @prop";
                let prop_nodes = source.find_nodes(&child, query);

                for prop_node in prop_nodes {
                    let (prop_name, prop_value) =
                        parse_single_project_property(&prop_node, source)?;
                    properties.insert(prop_name, prop_value);
                }
            }
            _ => {}
        }
    }

    // Build coord (map projections use name + properties to pick the right struct)
    let coord = parse_coord_system(coord_type_node.as_ref(), &properties, source, node)?;

    // Resolve aesthetics: use provided or fall back to coord defaults
    let aesthetics = if let Some(aes) = user_aesthetics {
        let expected = coord.position_aesthetic_names().len();
        if aes.len() != expected {
            return Err(error_at(
                format!(
                    "PROJECT {} requires {} aesthetics, got {}",
                    coord.name(),
                    expected,
                    aes.len()
                ),
                node,
            ));
        }

        validate_position_aesthetic_names(&aes)?;

        aes.into_iter().map(|(name, _)| name).collect()
    } else {
        coord
            .position_aesthetic_names()
            .iter()
            .map(|s| s.to_string())
            .collect()
    };

    Ok(Projection {
        coord,
        aesthetics,
        properties,
        computed: Parameters::new(),
    })
}

/// Validate that position aesthetic names don't conflict with reserved names
fn validate_position_aesthetic_names(names: &[(String, Node)]) -> Result<()> {
    use crate::plot::aesthetic::{MATERIAL_AESTHETICS, USER_FACET_AESTHETICS};

    for (name, name_node) in names {
        // Check against material aesthetics
        if MATERIAL_AESTHETICS.contains(&name.as_str()) {
            return Err(error_at(
                format!(
                    "PROJECT aesthetic '{}' conflicts with material aesthetic. \
                     Choose a different name.",
                    name
                ),
                name_node,
            ));
        }
        // Check against facet aesthetics
        if USER_FACET_AESTHETICS.contains(&name.as_str()) {
            return Err(error_at(
                format!(
                    "PROJECT aesthetic '{}' conflicts with facet aesthetic. \
                     Choose a different name.",
                    name
                ),
                name_node,
            ));
        }
    }
    Ok(())
}

/// Parse a single project_property node into (name, value)
fn parse_single_project_property(
    node: &Node,
    source: &SourceTree,
) -> Result<(String, ParameterValue)> {
    // Extract name and value nodes using field-based queries
    let (name_node, value_node) = extract_name_value_nodes(node, "project property")?;

    // Parse property name (can be a literal like 'xlim' or an aesthetic_name)
    let prop_name = source.get_text(&name_node);

    // Parse property value based on its type
    let prop_value = match value_node.kind() {
        "string" | "number" | "boolean" | "array" => {
            parse_value_node(&value_node, source, "project property")?
        }
        "identifier" => {
            // identifiers can be property values (e.g., theta => y)
            ParameterValue::String(source.get_text(&value_node))
        }
        _ => {
            return Err(error_at(
                format!("Invalid project property value type: {}", value_node.kind()),
                &value_node,
            ));
        }
    };

    Ok((prop_name, prop_value))
}

fn parse_coord_system(
    name_node: Option<&Node>,
    properties: &Parameters,
    source: &SourceTree,
    clause_node: &Node,
) -> Result<Coord> {
    use crate::plot::projection::coord::map_projections::NAMED_PROJECTIONS;
    let name = name_node.map(|n| source.get_text(n).to_lowercase());
    match name.as_deref() {
        Some("cartesian") | None => Ok(Coord::cartesian()),
        Some("polar") => Ok(Coord::polar()),
        Some("crs") => Coord::map("crs", properties).map_err(|e| error_at(e, clause_node)),
        Some(n) if NAMED_PROJECTIONS.contains(&n) => {
            Coord::map(n, properties).map_err(|e| error_at(e, clause_node))
        }
        Some(n) => {
            let mut vocabulary: Vec<&str> = vec!["cartesian", "polar", "crs"];
            vocabulary.extend_from_slice(NAMED_PROJECTIONS);
            let mut message = format!(
                "Unknown coord type: '{}'. Valid coord types are: {}",
                n,
                crate::and_list_quoted(&vocabulary, '\'')
            );
            if let Some(near) = crate::error::suggest(n, &vocabulary) {
                message.push_str(&format!(" — did you mean `{}`?", near));
            }
            Err(error_at(message, name_node.unwrap_or(clause_node)))
        }
    }
}

// ============================================================================
// Titles Building
// ============================================================================

/// Build Titles from a title_clause node
fn build_titles(node: &Node, source: &SourceTree) -> Result<Titles> {
    let mut titles = HashMap::new();

    // Find all title_assignment nodes
    let query = "(title_assignment) @title";
    let title_nodes = source.find_nodes(node, query);

    for title_node in title_nodes {
        // Extract name and value nodes using field-based queries
        let (name_node, value_node) = extract_name_value_nodes(&title_node, "title assignment")?;

        // Parse title type (name)
        let raw_name = source.get_text(&name_node);
        let title_type = naming::unquote_ident(&raw_name);
        check_dead_keywords(&raw_name, &title_type, &name_node)?;

        // Parse title value (string or null)
        let title_value = match value_node.kind() {
            "string" => Some(parse_string_node(&value_node, source)),
            "null_literal" => None,
            _ => {
                return Err(error_at(
                    format!(
                        "Title '{}' must have a string or null value, got: {}",
                        title_type,
                        value_node.kind()
                    ),
                    &value_node,
                ));
            }
        };

        titles.insert(title_type, title_value);
    }

    Ok(Titles { titles })
}

/// Reject pre-rename TITLE keys. Quoting opts out, for a column genuinely
/// named so.
fn check_dead_keywords(raw_name: &str, title_type: &str, name_node: &Node) -> Result<()> {
    if raw_name != title_type {
        return Ok(());
    }
    let new_key = if title_type.eq_ignore_ascii_case("title") {
        Some("main")
    } else if title_type.eq_ignore_ascii_case("subtitle") {
        Some("sub")
    } else {
        None
    };
    if let Some(new_key) = new_key {
        return Err(error_at(
            format!(
                "`{}` is now `{}` in TITLE clauses",
                title_type.to_lowercase(),
                new_key
            ),
            name_node,
        ));
    }
    Ok(())
}

// ============================================================================
// Validation & Utilities
// ============================================================================

/// Check if the last SQL statement in sql_portion is a SELECT statement
fn check_last_statement_is_select(sql_portion_node: &Node, source: &SourceTree) -> bool {
    // Find all sql_statement nodes and get the last one (can use query for this)
    let query = "(sql_statement) @stmt";
    let statements = source.find_nodes(sql_portion_node, query);
    let last_statement = statements.last();

    // Check if last statement is or ends with a SELECT
    // But we need to check direct children only, not recursive
    if let Some(stmt) = last_statement {
        let mut stmt_cursor = stmt.walk();
        for child in stmt.children(&mut stmt_cursor) {
            if child.kind() == "select_statement" {
                // Direct select_statement child
                return true;
            } else if child.kind() == "with_statement" {
                // Check if WITH has trailing SELECT
                return with_statement_has_trailing_select(&child);
            }
        }
    }

    false
}

/// Check if a with_statement has a trailing SELECT (after the CTE definitions)
fn with_statement_has_trailing_select(with_node: &Node) -> bool {
    // Need to check direct children only, not recursive search
    // A trailing SELECT means there's a select_statement after cte_definition at the same level
    let mut cursor = with_node.walk();
    let mut seen_cte_definition = false;

    for child in with_node.children(&mut cursor) {
        if child.kind() == "cte_definition" {
            seen_cte_definition = true;
        } else if child.kind() == "select_statement" && seen_cte_definition {
            // This is a SELECT after CTE definitions (trailing SELECT)
            return true;
        }
    }

    false
}

pub fn normalise_aes_name(name: &str) -> String {
    match name {
        "col" | "colour" => "color".to_string(),
        _ => name.to_string(),
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_test_query(query: &str) -> Result<Vec<Plot>> {
        // Create SourceTree which parses and validates in one step
        let source = SourceTree::new(query)?;
        if let Some(e) = source.validate().into_iter().next() {
            return Err(e);
        }

        Ok(build_ast(&source)?
            .into_iter()
            .filter_map(Spec::into_plot)
            .collect())
    }

    /// Like `parse_test_query`, but keeps `Table` specs instead of filtering
    /// them out — for tests that need to see the raw `Spec` variants.
    fn parse_test_specs(query: &str) -> Result<Vec<Spec>> {
        let source = SourceTree::new(query)?;
        if let Some(e) = source.validate().into_iter().next() {
            return Err(e);
        }
        build_ast(&source)
    }

    // ========================================
    // TABULATE Tests
    // ========================================

    #[test]
    fn test_tabulate_bare() {
        let specs = parse_test_specs("SELECT 1 TABULATE *").unwrap();
        assert_eq!(specs.len(), 1);
        let table = specs[0].as_table().expect("expected a Table spec");
        assert!(table.source.is_none());
    }

    #[test]
    fn test_tabulate_from() {
        let specs = parse_test_specs("TABULATE * FROM sales").unwrap();
        assert_eq!(specs.len(), 1);
        let table = specs[0].as_table().expect("expected a Table spec");
        assert!(matches!(table.source, Some(DataSource::Identifier(ref name)) if name == "sales"));
    }

    #[test]
    fn test_tabulate_from_file_path() {
        let specs = parse_test_specs("TABULATE * FROM 'data.csv'").unwrap();
        assert_eq!(specs.len(), 1);
        let table = specs[0].as_table().expect("expected a Table spec");
        assert!(matches!(table.source, Some(DataSource::FilePath(ref path)) if path == "data.csv"));
    }

    #[test]
    fn test_tabulate_from_after_select_errors() {
        // Mirrors VISUALISE FROM's own "last statement is SELECT" restriction.
        let result = parse_test_specs("SELECT 1 TABULATE * FROM sales");
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Cannot use TABULATE FROM"));
    }

    #[test]
    fn test_visualise_then_tabulate_interleaved() {
        let specs = parse_test_specs("SELECT 1 AS x VISUALISE x DRAW point TABULATE *").unwrap();
        assert_eq!(specs.len(), 2);
        assert!(matches!(specs[0], Spec::Plot(_)));
        assert!(matches!(specs[1], Spec::Table(_)));
    }

    #[test]
    fn test_tabulate_span_basic() {
        let specs = parse_test_specs("TABULATE * FROM sales SPAN `Pretty Name` OVER foo, bar, baz")
            .unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.spans.len(), 1);
        assert_eq!(table.spans[0].id, "Pretty Name");
        assert_eq!(table.spans[0].label, Some("Pretty Name".to_string()));
        assert_eq!(table.spans[0].columns, vec!["foo", "bar", "baz"]);
        assert!(table.spans[0].settings.is_empty());
    }

    #[test]
    fn test_tabulate_span_quoted_identifiers_are_unquoted() {
        let specs = parse_test_specs(
            "TABULATE * FROM sales SPAN \"Total Sales\" OVER `gross amount`, \"net amount\"",
        )
        .unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.spans[0].id, "Total Sales");
        assert_eq!(table.spans[0].label, Some("Total Sales".to_string()));
        assert_eq!(table.spans[0].columns, vec!["gross amount", "net amount"]);
    }

    #[test]
    fn test_tabulate_span_columns_first_under_matches_id_first_over() {
        let over = parse_test_specs("TABULATE * FROM sales SPAN `Pretty Name` OVER foo, bar, baz")
            .unwrap();
        let under =
            parse_test_specs("TABULATE * FROM sales SPAN foo, bar, baz UNDER `Pretty Name`")
                .unwrap();

        let over_table = over[0].as_table().expect("expected a Table spec");
        let under_table = under[0].as_table().expect("expected a Table spec");

        assert_eq!(over_table.spans, under_table.spans);
    }

    #[test]
    fn test_tabulate_span_null_id_gets_an_anonymous_generated_id() {
        let specs = parse_test_specs("TABULATE * FROM sales SPAN NULL OVER foo, bar").unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert!(!table.spans[0].id.is_empty());
        assert_eq!(table.spans[0].label, None);
    }

    #[test]
    fn test_tabulate_span_with_setting() {
        let specs =
            parse_test_specs("TABULATE * FROM sales SPAN W OVER foo SETTING width => '40%'")
                .unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.spans[0].settings.get("width"), Some(&"40%".into()));
    }

    #[test]
    fn test_tabulate_facet_wrap_layout() {
        let specs = parse_test_specs("TABULATE * FROM sales FACET region").unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        let facet = table.facet.as_ref().expect("expected a facet");
        assert!(facet.is_wrap());
        match &facet.layout {
            FacetLayout::Wrap { variables } => {
                assert_eq!(variables, &vec!["region".to_string()])
            }
            _ => unreachable!(),
        }
        assert!(!facet.resolved);
    }

    #[test]
    fn test_tabulate_facet_by_is_rejected() {
        let result = parse_test_specs("TABULATE * FROM sales FACET region BY category");

        assert!(result.is_err());
    }

    #[test]
    fn test_tabulate_a_second_facet_clause_is_rejected() {
        let result = parse_test_specs("TABULATE * FROM sales FACET region FACET category");

        assert!(result.is_err());
    }

    #[test]
    fn test_tabulate_repeated_title_clauses_merge_rather_than_overwrite() {
        let specs = parse_test_specs("TABULATE * FROM sales TITLE id => 'ID' TITLE name => 'Name'")
            .unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.titles.titles.get("id"), Some(&Some("ID".to_string())));
        assert_eq!(
            table.titles.titles.get("name"),
            Some(&Some("Name".to_string()))
        );
    }

    #[test]
    fn test_tabulate_multiple_spans_and_title_in_any_order() {
        let specs = parse_test_specs(
            "TABULATE * FROM sales TITLE id => 'ID' SPAN A OVER foo, bar SPAN B OVER baz",
        )
        .unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.titles.titles.get("id"), Some(&Some("ID".to_string())));
        assert_eq!(table.spans.len(), 2);
        assert_eq!(table.spans[0].label, Some("A".to_string()));
        assert_eq!(table.spans[0].columns, vec!["foo", "bar"]);
        assert_eq!(table.spans[1].label, Some("B".to_string()));
        assert_eq!(table.spans[1].columns, vec!["baz"]);
    }

    #[test]
    fn test_tabulate_format_basic_has_no_settings_or_labels() {
        let specs = parse_test_specs("TABULATE * FROM sales FORMAT foo, bar").unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.formats.len(), 1);
        assert_eq!(table.formats[0].columns, vec!["foo", "bar"]);
        assert_eq!(table.formats[0].target, None);
        assert!(table.formats[0].settings.is_empty());
        assert!(table.formats[0].label_spec.rename_is_empty());
        assert!(table.formats[0].label_spec.template().is_none());
    }

    #[test]
    fn test_tabulate_format_stub_target() {
        let specs = parse_test_specs("TABULATE * FROM sales FORMAT STUB region").unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.formats[0].columns, vec!["region"]);
        assert_eq!(table.formats[0].target, Some(ColumnSection::Stub));
    }

    #[test]
    fn test_tabulate_format_explicit_body_target() {
        let specs = parse_test_specs("TABULATE * FROM sales FORMAT BODY region").unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.formats[0].columns, vec!["region"]);
        assert_eq!(table.formats[0].target, Some(ColumnSection::Body));
    }

    #[test]
    fn test_tabulate_format_explicit_any_target() {
        let specs = parse_test_specs("TABULATE * FROM sales FORMAT ANY region").unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.formats[0].columns, vec!["region"]);
        assert_eq!(table.formats[0].target, None);
    }

    #[test]
    fn test_tabulate_format_wildcard_columns() {
        let specs =
            parse_test_specs("TABULATE * FROM sales FORMAT * LABEL * => '{:num %.2f}'").unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert!(table.formats[0].wildcard);
        assert!(table.formats[0].columns.is_empty());
        assert_eq!(
            table.formats[0].label_spec.template().map(|t| t.source()),
            Some("{:num %.2f}")
        );
    }

    #[test]
    fn test_tabulate_format_with_setting_and_label() {
        let specs = parse_test_specs(
            "TABULATE * FROM sales FORMAT price SETTING width => '20%' \
             LABEL null => '-', * => '{:num %.2f}'",
        )
        .unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.formats[0].columns, vec!["price"]);
        assert_eq!(table.formats[0].settings.get("width"), Some(&"20%".into()));
        assert_eq!(
            table.formats[0].label_spec.lookup(&zygos::Value::Null),
            Some(Some("-"))
        );
        assert_eq!(
            table.formats[0].label_spec.template().map(|t| t.source()),
            Some("{:num %.2f}")
        );
    }

    #[test]
    fn test_tabulate_multiple_format_clauses_produce_separate_formats() {
        let specs = parse_test_specs(
            "TABULATE * FROM sales FORMAT foo LABEL * => '{:num %.0f}' FORMAT bar",
        )
        .unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.formats.len(), 2);
        assert_eq!(table.formats[0].columns, vec!["foo"]);
        assert_eq!(
            table.formats[0].label_spec.template().map(|t| t.source()),
            Some("{:num %.0f}")
        );
        assert_eq!(table.formats[1].columns, vec!["bar"]);
    }

    #[test]
    fn test_tabulate_summarise_basic() {
        let specs = parse_test_specs("TABULATE * FROM sales SUMMARISE mean OF foo, bar").unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.summaries.len(), 1);
        assert_eq!(
            table.summaries[0].operation,
            SummaryOperation::Stat("mean".to_string())
        );
        assert_eq!(table.summaries[0].scope, SummaryScope::Group);
        assert_eq!(table.summaries[0].columns, vec!["foo", "bar"]);
        assert!(table.summaries[0].settings.is_empty());
    }

    #[test]
    fn test_tabulate_summarise_grand_scope_and_setting() {
        let specs = parse_test_specs(
            "TABULATE * FROM sales SUMMARISE GRAND sdev OF foo SETTING place => 'top'",
        )
        .unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.summaries[0].scope, SummaryScope::Grand);
        assert_eq!(
            table.summaries[0].settings.get("place"),
            Some(&ParameterValue::String("top".to_string()))
        );
    }

    #[test]
    fn test_tabulate_summarise_operation_is_verbatim() {
        let specs = parse_test_specs("TABULATE * FROM sales SUMMARIZE MEAN OF foo").unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(
            table.summaries[0].operation,
            SummaryOperation::Stat("MEAN".to_string())
        );
    }

    #[test]
    fn test_tabulate_summarise_template_operation() {
        let specs =
            parse_test_specs("TABULATE * FROM sales SUMMARISE '{mean} +/- {sdev}' OF foo").unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(
            table.summaries[0].operation,
            SummaryOperation::Template("{mean} +/- {sdev}".to_string())
        );
    }

    #[test]
    fn test_tabulate_repeated_summarise_clauses_produce_separate_summaries() {
        let specs = parse_test_specs(
            "TABULATE * FROM sales FACET region SUMMARISE mean OF foo SUMMARISE GRAND max OF foo, bar",
        )
        .unwrap();
        let table = specs[0].as_table().expect("expected a Table spec");

        assert_eq!(table.summaries.len(), 2);
        assert_eq!(
            table.summaries[0].operation,
            SummaryOperation::Stat("mean".to_string())
        );
        assert_eq!(table.summaries[0].scope, SummaryScope::Group);
        assert_eq!(
            table.summaries[1].operation,
            SummaryOperation::Stat("max".to_string())
        );
        assert_eq!(table.summaries[1].scope, SummaryScope::Grand);
        assert_eq!(table.summaries[1].columns, vec!["foo", "bar"]);
    }

    #[test]
    fn test_tabulate_summarise_reports_all_duplicate_columns() {
        let result = parse_test_specs("TABULATE * FROM sales SUMMARISE mean OF foo, bar, foo, bar");
        let error = result.unwrap_err().to_string();

        assert!(
            error.contains("Duplicate columns in SUMMARISE clause: 'foo' and 'bar'"),
            "got: {}",
            error
        );
    }

    // ========================================
    // PROJECT Property Validation Tests
    // ========================================

    #[test]
    fn test_project_polar_with_start() {
        let query = r#"
            VISUALISE
            DRAW bar MAPPING category AS x, value AS y
            PROJECT TO polar SETTING start => 90
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(project.coord.coord_kind(), CoordKind::Polar);
        assert!(project.properties.contains_key("start"));
        assert_eq!(project.properties.get("start"), Some(&90.0.into()));
    }

    #[test]
    fn test_visualise_a_second_facet_clause_is_rejected() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
            FACET region
            FACET category
        "#;

        assert!(parse_test_query(query).is_err());
    }

    #[test]
    fn test_visualise_facet_rejects_a_variable_repeated_across_by() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
            FACET region BY region
        "#;

        assert!(parse_test_query(query).is_err());
    }

    #[test]
    fn test_project_explicit_aesthetics() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
            PROJECT x, y TO cartesian
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(project.coord.coord_kind(), CoordKind::Cartesian);
        assert_eq!(project.aesthetics, vec!["x".to_string(), "y".to_string()]);
    }

    #[test]
    fn test_project_custom_aesthetics() {
        // Use identifiers as custom position aesthetics in PROJECT
        // Note: Custom aesthetics in PROJECT don't need to match grammar's aesthetic_name
        // since project_aesthetics uses identifier nodes, not aesthetic_name
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
            PROJECT myX, myY TO cartesian
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(
            project.aesthetics,
            vec!["myX".to_string(), "myY".to_string()]
        );
    }

    #[test]
    fn test_project_default_aesthetics_cartesian() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
            PROJECT TO cartesian
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(project.aesthetics, vec!["x".to_string(), "y".to_string()]);
    }

    #[test]
    fn test_project_default_aesthetics_polar() {
        let query = r#"
            VISUALISE
            DRAW bar MAPPING category AS angle, value AS radius
            PROJECT TO polar
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(
            project.aesthetics,
            vec!["radius".to_string(), "angle".to_string()]
        );
    }

    #[test]
    fn test_project_wrong_aesthetic_count() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x
            PROJECT x TO cartesian
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("requires 2 aesthetics, got 1"));
    }

    #[test]
    fn test_project_conflicting_aesthetic_name() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
            PROJECT color, fill TO cartesian
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err
            .to_string()
            .contains("conflicts with material aesthetic"));
    }

    #[test]
    fn test_project_crs_bare() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING lon AS lon, lat AS lat
            PROJECT TO crs
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(project.coord.coord_kind(), CoordKind::Map);
        assert_eq!(
            project.aesthetics,
            vec!["lon".to_string(), "lat".to_string()]
        );
        assert!(!project.properties.contains_key("target"));
    }

    #[test]
    fn test_project_mercator_shorthand() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING lon AS lon, lat AS lat
            PROJECT TO mercator
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(project.coord.coord_kind(), CoordKind::Map);
        let mp = project.coord.as_map_projection().unwrap();
        assert_eq!(mp.proj_code(), "merc");
        assert_eq!(mp.to_proj_str(), "+proj=merc +lon_0=0");
    }

    #[test]
    fn test_project_shorthand_target_override_rejected() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING lon AS lon, lat AS lat
            PROJECT TO mercator SETTING target => '+proj=custom'
        "#;

        // A named projection + target is rejected at coord construction
        let result = parse_test_query(query);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("Cannot combine a named projection"));
    }

    #[test]
    fn test_project_unknown_coord_suggests_near_miss() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING lon AS lon, lat AS lat
            PROJECT TO mercattor
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("Unknown coord type: 'mercattor'"));
        assert!(err.contains("did you mean `mercator`?"));
    }

    #[test]
    fn test_project_unknown_coord_lists_vocabulary() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING lon AS lon, lat AS lat
            PROJECT TO banana
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("Valid coord types are:"));
        assert!(!err.contains("did you mean"));
    }

    #[test]
    fn test_via_unknown_transform_suggests_near_miss() {
        let query = r#"
            SELECT a FROM t
            VISUALISE a AS x, a AS y
            DRAW point
            SCALE x VIA sqrtt
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("Unknown transform: 'sqrtt'"));
        assert!(err.contains("did you mean `sqrt`?"));
    }

    // ========================================
    // Case Insensitive Keywords Tests
    // ========================================

    #[test]
    fn test_case_insensitive_keywords_lowercase() {
        let query = r#"
            visualise
            draw point MAPPING x AS x, y AS y
            project to cartesian
            title main => 'Test Chart'
        "#;

        let result = parse_test_query(query);
        if let Err(ref e) = result {
            eprintln!("Parse error: {:?}", e);
        }
        assert!(result.is_ok());
        let specs = result.unwrap();
        assert_eq!(specs.len(), 1);
        assert!(specs[0].global_mappings.is_empty());
        assert_eq!(specs[0].layers.len(), 1);
        assert!(specs[0].project.is_some());
        assert!(!specs[0].titles.titles.is_empty());
    }

    #[test]
    fn test_case_insensitive_keywords_mixed() {
        let query = r#"
            ViSuAlIsE date AS x, revenue AS y
            DrAw line
            ScAlE x SeTtInG type => 'date'
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers.len(), 1);
        assert_eq!(specs[0].scales.len(), 1);
    }

    #[test]
    fn test_case_insensitive_american_spelling() {
        let query = r#"
            visualize category AS x, value AS y
            draw bar
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();
        assert_eq!(specs.len(), 1);
    }

    // ========================================
    // VISUALISE FROM Validation Tests
    // ========================================

    #[test]
    fn test_visualise_from_cte() {
        let query = r#"
            WITH cte AS (SELECT * FROM x)
            VISUALISE FROM cte
            DRAW bar MAPPING a AS x, b AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());

        let specs = result.unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(
            specs[0].source,
            Some(DataSource::Identifier("cte".to_string()))
        );
    }

    #[test]
    fn test_visualise_from_table() {
        let query = r#"
            VISUALISE FROM mtcars
            DRAW point MAPPING mpg AS x, hp AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());

        let specs = result.unwrap();
        assert_eq!(
            specs[0].source,
            Some(DataSource::Identifier("mtcars".to_string()))
        );
    }

    #[test]
    fn test_visualise_from_file_path() {
        let query = r#"
            VISUALISE FROM 'mtcars.csv'
            DRAW point MAPPING hp AS x, mpg AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());

        let specs = result.unwrap();
        // Source should be stored without quotes in AST
        assert_eq!(
            specs[0].source,
            Some(DataSource::FilePath("mtcars.csv".to_string()))
        );
    }

    #[test]
    fn test_visualise_from_file_path_quote_parquet() {
        let query = r#"
            VISUALISE FROM 'data/sales.parquet'
            DRAW bar MAPPING region AS x, total AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());

        let specs = result.unwrap();
        // Source should be stored without quotes
        assert_eq!(
            specs[0].source,
            Some(DataSource::FilePath("data/sales.parquet".to_string()))
        );
    }

    #[test]
    fn test_visualise_from_file_path_double_quote_parquet() {
        let query = r#"
            VISUALISE FROM "data/sales.parquet"
            DRAW bar MAPPING region AS x, total AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());

        let specs = result.unwrap();
        // Source should be stored as identifier,
        // duckdb accepts this to indicate reading from file
        assert_eq!(
            specs[0].source,
            Some(DataSource::Identifier("\"data/sales.parquet\"".to_string()))
        );
    }

    #[test]
    fn test_error_select_with_from() {
        let query = r#"
            SELECT * FROM x
            VISUALISE FROM y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());

        let err = result.unwrap_err();
        assert!(err
            .to_string()
            .contains("Cannot use VISUALISE FROM when the last SQL statement is SELECT"));
    }

    #[test]
    fn test_allow_non_select_with_from() {
        let query = r#"
            CREATE TABLE x AS SELECT 1;
            WITH cte AS (SELECT * FROM x)
            VISUALISE FROM cte
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_backward_compat_select_visualise_as() {
        let query = r#"
            SELECT * FROM x
            VISUALISE
            DRAW bar MAPPING a AS x, b AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());

        let specs = result.unwrap();
        assert_eq!(specs[0].source, None); // No FROM clause
    }

    #[test]
    fn test_with_select_visualise_as() {
        let query = r#"
            WITH cte AS (SELECT * FROM x)
            SELECT * FROM cte
            VISUALISE
            DRAW point MAPPING a AS x, b AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());

        let specs = result.unwrap();
        assert_eq!(specs[0].source, None); // No FROM clause in VISUALISE
    }

    #[test]
    fn test_error_with_select_and_visualise_from() {
        let query = r#"
            WITH cte AS (SELECT * FROM x)
            SELECT * FROM cte
            VISUALISE FROM cte
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());

        let err = result.unwrap_err();
        assert!(err
            .to_string()
            .contains("Cannot use VISUALISE FROM when the last SQL statement is SELECT"));
    }

    // ========================================
    // Complex SQL Edge Cases
    // ========================================

    #[test]
    fn test_deeply_nested_subqueries() {
        let query = r#"
            SELECT * FROM (SELECT * FROM (SELECT 1 as x, 2 as y))
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_multiple_values_rows() {
        let query = r#"
            SELECT * FROM (VALUES (1, 2), (3, 4), (5, 6)) AS t(x, y)
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_multiple_ctes_no_select_with_visualise_from() {
        let query = r#"
            WITH a AS (SELECT 1 as x), b AS (SELECT 2 as y), c AS (SELECT 3 as z)
            VISUALISE FROM c
            DRAW point MAPPING z AS x, 1 AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());

        let specs = result.unwrap();
        assert_eq!(
            specs[0].source,
            Some(DataSource::Identifier("c".to_string()))
        );
    }

    #[test]
    fn test_union_with_visualise_as() {
        let query = r#"
            SELECT x, y FROM a UNION SELECT x, y FROM b
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_error_union_with_visualise_from() {
        let query = r#"
            SELECT x FROM a UNION SELECT x FROM b
            VISUALISE FROM c
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());

        let err = result.unwrap_err();
        assert!(err.to_string().contains("Cannot use VISUALISE FROM"));
    }

    #[test]
    fn test_subquery_in_where_clause() {
        let query = r#"
            SELECT * FROM data WHERE x IN (SELECT y FROM other)
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_join_with_visualise_as() {
        let query = r#"
            SELECT a.x, b.y FROM a LEFT JOIN b ON a.id = b.id
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_window_function_with_visualise_as() {
        let query = r#"
            SELECT x, y, ROW_NUMBER() OVER (ORDER BY x) as row_num FROM data
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_cte_with_join_then_visualise_from() {
        let query = r#"
            WITH joined AS (
                SELECT a.x, b.y FROM a JOIN b ON a.id = b.id
            )
            VISUALISE FROM joined
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_recursive_cte_with_visualise_from() {
        let query = r#"
            WITH RECURSIVE series AS (
                SELECT 1 as n
                UNION ALL
                SELECT n + 1 FROM series WHERE n < 10
            )
            VISUALISE FROM series
            DRAW line MAPPING n AS x, n AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_visualise_keyword_in_string_literal() {
        let query = r#"
            SELECT 'VISUALISE' as text, 1 as x, 2 as y
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_group_by_having_with_visualise_as() {
        let query = r#"
            SELECT category, SUM(value) as total FROM data
            GROUP BY category
            HAVING SUM(value) > 100
            VISUALISE
            DRAW bar MAPPING category AS x, total AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_order_by_limit_with_visualise_as() {
        let query = r#"
            SELECT * FROM data
            ORDER BY x DESC
            LIMIT 100
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_case_expression_with_visualise_as() {
        let query = r#"
            SELECT x,
                   CASE WHEN x > 0 THEN 'positive' ELSE 'negative' END as sign
            FROM data
            VISUALISE
            DRAW point MAPPING x AS x, sign AS color
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_intersect_with_visualise_as() {
        let query = r#"
            SELECT x FROM a INTERSECT SELECT x FROM b
            VISUALISE
            DRAW histogram MAPPING x AS x
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_error_intersect_with_visualise_from() {
        let query = r#"
            SELECT x FROM a INTERSECT SELECT x FROM b
            VISUALISE FROM c
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());
    }

    #[test]
    fn test_except_with_visualise_as() {
        let query = r#"
            SELECT x FROM a EXCEPT SELECT x FROM b
            VISUALISE
            DRAW histogram MAPPING x AS x
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_with_semicolon_between_cte_and_visualise_from() {
        let query = r#"
            WITH cte AS (SELECT 1 as x, 2 as y);
            VISUALISE FROM cte
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_multiple_statements_with_semicolons_and_visualise_from() {
        let query = r#"
            CREATE TABLE temp AS SELECT 1 as x;
            INSERT INTO temp VALUES (2);
            WITH final AS (SELECT * FROM temp)
            VISUALISE FROM final
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_subquery_with_aggregation() {
        let query = r#"
            SELECT * FROM (
                SELECT category, AVG(value) as avg_value
                FROM data
                GROUP BY category
            )
            VISUALISE
            DRAW bar MAPPING category AS x, avg_value AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_lateral_join_with_visualise_as() {
        let query = r#"
            SELECT a.*, b.*
            FROM a, LATERAL (SELECT * FROM b WHERE b.id = a.id) AS b
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_values_without_table_alias() {
        let query = r#"
            SELECT * FROM (VALUES (1, 2))
            VISUALISE
            DRAW point MAPPING column0 AS x, column1 AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_nested_ctes() {
        let query = r#"
            WITH outer_cte AS (
                WITH inner_cte AS (SELECT 1 as x)
                SELECT x, x * 2 as y FROM inner_cte
            )
            VISUALISE FROM outer_cte
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_cross_join_with_visualise_from() {
        let query = r#"
            WITH result AS (
                SELECT a.x, b.y FROM a CROSS JOIN b
            )
            VISUALISE FROM result
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_distinct_with_visualise_as() {
        let query = r#"
            SELECT DISTINCT x, y FROM data
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_all_with_visualise_as() {
        let query = r#"
            SELECT ALL x, y FROM data
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_exists_subquery_with_visualise_as() {
        let query = r#"
            SELECT * FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.id = a.id)
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_not_exists_subquery_with_visualise_as() {
        let query = r#"
            SELECT * FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.id = a.id)
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_boolean_operators_in_function_args() {
        let query = r#"
            SELECT IFF(x = 'a' OR x = 'b', 1, 0) AS rate
            FROM t
            VISUALISE rate AS x
            DRAW point
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_and_operator_in_function_args() {
        let query = r#"
            SELECT IFF(x > 0 AND x < 10, 1, 0) AS flag
            FROM t
            VISUALISE flag AS x
            DRAW point
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_between_in_function_args() {
        let query = r#"
            SELECT IFF(x BETWEEN 1 AND 10, 1, 0) AS flag
            FROM t
            VISUALISE flag AS x
            DRAW point
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_not_operator_in_function_args() {
        let query = r#"
            SELECT IFF(NOT x = 'a', 1, 0) AS flag
            FROM t
            VISUALISE flag AS x
            DRAW point
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_in_predicate_in_function_args() {
        let query = r#"
            SELECT IFF(x IN ('a', 'b'), 1, 0) AS flag
            FROM t
            VISUALISE flag AS x
            DRAW point
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_not_in_predicate_in_function_args() {
        let query = r#"
            SELECT IFF(x NOT IN ('a', 'b'), 1, 0) AS flag
            FROM t
            VISUALISE flag AS x
            DRAW point
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_is_null_in_function_args() {
        let query = r#"
            SELECT IFF(x IS NULL, 1, 0) AS flag
            FROM t
            VISUALISE flag AS x
            DRAW point
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_like_predicate_in_function_args() {
        let query = r#"
            SELECT IFF(x LIKE 'a%', 1, 0) AS flag
            FROM t
            VISUALISE flag AS x
            DRAW point
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_ilike_predicate_in_function_args() {
        let query = r#"
            SELECT IFF(x ILIKE 'a%', 1, 0) AS flag
            FROM t
            VISUALISE flag AS x
            DRAW point
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_extract_named_arg_predicate_value_spans_full_expression() {
        let query = "SELECT FOO(flag => x = 'a' OR x = 'b') FROM t VISUALISE x AS x DRAW point";
        let source = make_source(query);
        let root = source.root();
        let named_arg = source.find_node(&root, "(named_arg) @arg").unwrap();

        let (_, value_node) = extract_name_value_nodes(&named_arg, "named_arg").unwrap();
        assert_eq!(source.get_text(&value_node), "x = 'a' OR x = 'b'");
    }

    #[test]
    fn test_named_arg_predicate_in_function_args() {
        let query = r#"
            SELECT FOO(flag => x = 'a' OR x = 'b')
            FROM t
            VISUALISE x AS x
            DRAW point
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }

    // ========================================
    // Negative Test Cases - Should Error
    // ========================================

    #[test]
    fn test_error_create_with_select_and_visualise_from() {
        let query = r#"
            CREATE TABLE x AS SELECT 1;
            SELECT * FROM x
            VISUALISE FROM y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Cannot use VISUALISE FROM"));
    }

    #[test]
    fn test_error_insert_with_select_and_visualise_from() {
        let query = r#"
            INSERT INTO x SELECT * FROM y;
            SELECT * FROM x
            VISUALISE FROM z
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());
    }

    #[test]
    fn test_error_subquery_select_with_visualise_from() {
        let query = r#"
            SELECT * FROM (SELECT * FROM data)
            VISUALISE FROM other
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());
    }

    #[test]
    fn test_error_join_select_with_visualise_from() {
        let query = r#"
            SELECT a.* FROM a JOIN b ON a.id = b.id
            VISUALISE FROM c
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());
    }

    // ========================================
    // FILTER Clause Tests (Raw SQL)
    // ========================================

    #[test]
    fn test_filter_simple_comparison() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y FILTER value > 10
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers.len(), 1);

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        assert_eq!(filter.as_str(), "value > 10");
    }

    #[test]
    fn test_filter_equality() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y FILTER category = 'A'
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        assert_eq!(filter.as_str(), "category = 'A'");
    }

    #[test]
    fn test_filter_not_equal() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x FILTER status != 'inactive'
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        assert_eq!(filter.as_str(), "status != 'inactive'");
    }

    #[test]
    fn test_filter_less_than_or_equal() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x FILTER score <= 100
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        assert_eq!(filter.as_str(), "score <= 100");
    }

    #[test]
    fn test_filter_greater_than_or_equal() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x FILTER year >= 2020
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        assert_eq!(filter.as_str(), "year >= 2020");
    }

    #[test]
    fn test_filter_and_expression() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x FILTER value > 10 AND value < 100
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        assert_eq!(filter.as_str(), "value > 10 AND value < 100");
    }

    #[test]
    fn test_filter_or_expression() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x FILTER category = 'A' OR category = 'B'
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        assert_eq!(filter.as_str(), "category = 'A' OR category = 'B'");
    }

    #[test]
    fn test_filter_with_mapping_and_setting() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y, category AS color SETTING size => 5 FILTER value > 50
            DRAW point SETTING fill => 'Chartreuse'
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();
        let layer = &specs[0].layers[0];

        // Check aesthetics (x and y are transformed to pos1 and pos2)
        assert_eq!(layer.mappings.len(), 3);
        assert!(layer.mappings.contains_key("pos1"));
        assert!(layer.mappings.contains_key("pos2"));
        assert!(layer.mappings.contains_key("color"));

        // Check parameters
        assert_eq!(layer.parameters.len(), 1);
        assert!(layer.parameters.contains_key("size"));

        // Check filter
        assert!(layer.filter.is_some());
        let filter = layer.filter.as_ref().unwrap();
        assert_eq!(filter.as_str(), "value > 50");

        // Check translation of colour name
        let layer = &specs[0].layers[1];
        assert!(layer.parameters.contains_key("fill"));

        if let ParameterValue::String(fill) = layer.parameters.get("fill").unwrap() {
            assert_eq!(fill, "#7fff00")
        } else {
            panic!("Wrong type of 'fill' parameter")
        }
    }

    #[test]
    fn test_filter_boolean_value() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x FILTER active = true
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        assert_eq!(filter.as_str(), "active = true");
    }

    #[test]
    fn test_filter_negative_number() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x FILTER temperature > -10
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        // Negative numbers are parsed as a single token with no space
        assert_eq!(filter.as_str(), "temperature > -10");
    }

    #[test]
    fn test_no_filter() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert!(specs[0].layers[0].filter.is_none());
    }

    #[test]
    fn test_multiple_layers_with_different_filters() {
        let query = r#"
            VISUALISE
            DRAW line MAPPING x AS x, y AS y
            DRAW point MAPPING x AS x, y AS y FILTER highlight = true
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        // First layer has no filter
        assert!(specs[0].layers[0].filter.is_none());

        // Second layer has filter
        assert!(specs[0].layers[1].filter.is_some());
        assert_eq!(
            specs[0].layers[1].filter.as_ref().unwrap().as_str(),
            "highlight = true"
        );
    }

    #[test]
    fn test_filter_column_comparison() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x FILTER start_date < end_date
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        assert_eq!(filter.as_str(), "start_date < end_date");
    }

    #[test]
    fn test_filter_complex_sql_expression() {
        // Test that complex SQL WHERE expressions are captured verbatim
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x FILTER category IN ('A', 'B', 'C') AND value BETWEEN 10 AND 100
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        assert!(filter.as_str().contains("IN"));
        assert!(filter.as_str().contains("BETWEEN"));
    }

    #[test]
    fn test_filter_like_expression() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x FILTER name LIKE '%test%'
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let filter = specs[0].layers[0].filter.as_ref().unwrap();
        assert!(filter.as_str().contains("LIKE"));
    }

    // ========================================
    // PARTITION BY Tests
    // ========================================

    #[test]
    fn test_partition_by_single_column() {
        let query = r#"
            VISUALISE date AS x, value AS y
            DRAW line PARTITION BY category
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert_eq!(specs[0].layers[0].partition_by.len(), 1);
        assert_eq!(specs[0].layers[0].partition_by[0], "category");
    }

    #[test]
    fn test_partition_by_multiple_columns() {
        let query = r#"
            VISUALISE date AS x, value AS y
            DRAW line PARTITION BY category, region
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert_eq!(specs[0].layers[0].partition_by.len(), 2);
        assert_eq!(specs[0].layers[0].partition_by[0], "category");
        assert_eq!(specs[0].layers[0].partition_by[1], "region");
    }

    #[test]
    fn test_partition_by_with_other_clauses() {
        let query = r#"
            VISUALISE
            DRAW line MAPPING date AS x, value AS y SETTING opacity => 0.5 FILTER year > 2020 PARTITION BY category
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let layer = &specs[0].layers[0];
        assert_eq!(layer.partition_by.len(), 1);
        assert_eq!(layer.partition_by[0], "category");
        assert!(layer.filter.is_some());
        assert!(layer.parameters.contains_key("opacity"));
    }

    #[test]
    fn test_no_partition_by() {
        let query = r#"
            VISUALISE date AS x, value AS y
            DRAW line
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert!(specs[0].layers[0].partition_by.is_empty());
    }

    #[test]
    fn test_partition_by_case_insensitive() {
        let query = r#"
            VISUALISE date AS x, value AS y
            DRAW line partition by category
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert_eq!(specs[0].layers[0].partition_by.len(), 1);
        assert_eq!(specs[0].layers[0].partition_by[0], "category");
    }

    // ========================================
    // ORDER BY Tests
    // ========================================

    #[test]
    fn test_order_by_single_column() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y ORDER BY x ASC
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let order_by = specs[0].layers[0].order_by.as_ref().unwrap();
        assert_eq!(order_by.as_str(), "x ASC");
    }

    #[test]
    fn test_order_by_multiple_columns() {
        let query = r#"
            VISUALISE
            DRAW line MAPPING x AS x, y AS y ORDER BY category, date DESC
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let order_by = specs[0].layers[0].order_by.as_ref().unwrap();
        assert_eq!(order_by.as_str(), "category, date DESC");
    }

    #[test]
    fn test_order_by_with_nulls() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y ORDER BY date ASC NULLS FIRST
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let order_by = specs[0].layers[0].order_by.as_ref().unwrap();
        assert!(order_by.as_str().contains("NULLS FIRST"));
    }

    #[test]
    fn test_order_by_desc() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y ORDER BY value DESC
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let order_by = specs[0].layers[0].order_by.as_ref().unwrap();
        assert_eq!(order_by.as_str(), "value DESC");
    }

    #[test]
    fn test_order_by_with_filter() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y FILTER x > 0 ORDER BY x ASC
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let layer = &specs[0].layers[0];
        assert!(layer.filter.is_some());
        assert!(layer.order_by.is_some());
        assert_eq!(layer.filter.as_ref().unwrap().as_str(), "x > 0");
        assert_eq!(layer.order_by.as_ref().unwrap().as_str(), "x ASC");
    }

    #[test]
    fn test_order_by_with_partition_by() {
        let query = r#"
            VISUALISE
            DRAW line MAPPING x AS x, y AS y PARTITION BY category ORDER BY date ASC
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let layer = &specs[0].layers[0];
        assert_eq!(layer.partition_by.len(), 1);
        assert_eq!(layer.partition_by[0], "category");
        assert!(layer.order_by.is_some());
        assert_eq!(layer.order_by.as_ref().unwrap().as_str(), "date ASC");
    }

    #[test]
    fn test_order_by_with_all_clauses() {
        let query = r#"
            VISUALISE
            DRAW line MAPPING date AS x, value AS y SETTING opacity => 0.5 FILTER year > 2020 PARTITION BY region ORDER BY date ASC, value DESC
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        let layer = &specs[0].layers[0];
        assert!(layer.parameters.contains_key("opacity"));
        assert!(layer.filter.is_some());
        assert_eq!(layer.partition_by.len(), 1);
        assert!(layer.order_by.is_some());
        assert_eq!(
            layer.order_by.as_ref().unwrap().as_str(),
            "date ASC, value DESC"
        );
    }

    #[test]
    fn test_no_order_by() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert!(specs[0].layers[0].order_by.is_none());
    }

    #[test]
    fn test_order_by_case_insensitive() {
        let query = r#"
            VISUALISE
            DRAW line MAPPING x AS x, y AS y order by date asc
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert!(specs[0].layers[0].order_by.is_some());
    }

    #[test]
    fn test_multiple_layers_different_order_by() {
        let query = r#"
            VISUALISE
            DRAW line MAPPING x AS x, y AS y ORDER BY date ASC
            DRAW point MAPPING x AS x, y AS y ORDER BY value DESC
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert_eq!(
            specs[0].layers[0].order_by.as_ref().unwrap().as_str(),
            "date ASC"
        );
        assert_eq!(
            specs[0].layers[1].order_by.as_ref().unwrap().as_str(),
            "value DESC"
        );
    }

    // ========================================
    // Global Mapping Resolution Integration Tests
    // ========================================

    #[test]
    fn test_global_mapping_parsing() {
        let query = r#"
            VISUALISE date AS x, revenue AS y
            DRAW line
            DRAW point MAPPING region AS color
        "#;

        let specs = parse_test_query(query).unwrap();

        // Global mapping should have pos1 and pos2 (transformed from x and y)
        assert_eq!(specs[0].global_mappings.aesthetics.len(), 2);
        assert!(specs[0].global_mappings.aesthetics.contains_key("pos1"));
        assert!(specs[0].global_mappings.aesthetics.contains_key("pos2"));
        assert!(!specs[0].global_mappings.wildcard);

        // Line layer should have no layer-specific aesthetics
        assert_eq!(specs[0].layers[0].mappings.len(), 0);

        // Point layer should have color from layer MAPPING
        // color should expand into stroke and fill
        assert_eq!(specs[0].layers[1].mappings.len(), 1);
        assert!(specs[0].layers[1].mappings.contains_key("color"));
    }

    #[test]
    fn test_implicit_global_mapping_parsing() {
        let query = r#"
            VISUALISE x, y
            DRAW point
        "#;

        let specs = parse_test_query(query).unwrap();

        // Implicit x, y become explicit mappings at parse time, transformed to internal names
        assert_eq!(specs[0].global_mappings.aesthetics.len(), 2);
        assert!(specs[0].global_mappings.aesthetics.contains_key("pos1"));
        assert!(specs[0].global_mappings.aesthetics.contains_key("pos2"));

        // Verify they map to columns of the same name (column names are not transformed)
        let x_val = specs[0].global_mappings.aesthetics.get("pos1").unwrap();
        assert_eq!(x_val.column_name(), Some("x"));
        let y_val = specs[0].global_mappings.aesthetics.get("pos2").unwrap();
        assert_eq!(y_val.column_name(), Some("y"));
    }

    #[test]
    fn test_wildcard_global_mapping_parsing() {
        let query = r#"
            VISUALISE *
            DRAW point
        "#;

        let specs = parse_test_query(query).unwrap();

        // Wildcard flag should be set
        assert!(specs[0].global_mappings.wildcard);
        // No explicit aesthetics (wildcard expansion happens at execution time)
        assert!(specs[0].global_mappings.aesthetics.is_empty());
    }

    #[test]
    fn test_wildcard_with_explicit_mapping_parsing() {
        let query = r#"
            VISUALISE *, category AS fill
            DRAW bar
        "#;

        let specs = parse_test_query(query).unwrap();

        // Wildcard flag should be set
        assert!(specs[0].global_mappings.wildcard);
        // Plus explicit fill mapping
        assert_eq!(specs[0].global_mappings.aesthetics.len(), 1);
        assert!(specs[0].global_mappings.aesthetics.contains_key("fill"));
    }

    #[test]
    fn test_layer_wildcard_mapping_parsing() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING *
        "#;

        let specs = parse_test_query(query).unwrap();

        // Global mapping should be empty
        assert!(specs[0].global_mappings.is_empty());
        // Layer should have wildcard set
        assert!(specs[0].layers[0].mappings.wildcard);
    }

    #[test]
    fn test_layer_wildcard_with_explicit_parsing() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING *, 'red' AS color
        "#;

        let specs = parse_test_query(query).unwrap();

        // Layer should have wildcard set plus explicit color
        assert!(specs[0].layers[0].mappings.wildcard);
        assert_eq!(specs[0].layers[0].mappings.len(), 1);
        assert!(specs[0].layers[0].mappings.contains_key("color"));
    }

    // ========================================
    // Layer FROM Tests
    // ========================================

    #[test]
    fn test_layer_from_identifier() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y FROM my_cte
        "#;

        let specs = parse_test_query(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers.len(), 1);

        let layer = &specs[0].layers[0];
        assert!(layer.source.is_some());
        assert!(matches!(
            layer.source.as_ref(),
            Some(DataSource::Identifier(name)) if name == "my_cte"
        ));
    }

    #[test]
    fn test_layer_from_file_path() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y FROM 'data.csv'
        "#;

        let specs = parse_test_query(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers.len(), 1);

        let layer = &specs[0].layers[0];
        assert!(layer.source.is_some());
        assert!(matches!(
            layer.source.as_ref(),
            Some(DataSource::FilePath(path)) if path == "data.csv"
        ));
    }

    #[test]
    fn test_layer_from_empty_mapping() {
        // MAPPING FROM source (no aesthetics, inherit global)
        let query = r#"
            VISUALISE x AS x, y AS y
            DRAW point MAPPING FROM other_data
        "#;

        let specs = parse_test_query(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers.len(), 1);

        let layer = &specs[0].layers[0];
        assert!(layer.source.is_some());
        assert!(matches!(
            layer.source.as_ref(),
            Some(DataSource::Identifier(name)) if name == "other_data"
        ));
        // Layer should have no direct aesthetics (will inherit from global)
        assert!(layer.mappings.is_empty());
    }

    #[test]
    fn test_layer_without_from() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
        "#;

        let specs = parse_test_query(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers.len(), 1);

        let layer = &specs[0].layers[0];
        assert!(layer.source.is_none());
    }

    #[test]
    fn test_mixed_layers_with_and_without_from() {
        let query = r#"
            SELECT * FROM baseline
            VISUALISE
            DRAW line MAPPING x AS x, y AS y
            DRAW point MAPPING x AS x, y AS y FROM comparison
        "#;

        let specs = parse_test_query(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers.len(), 2);

        // First layer uses global data (no FROM)
        assert!(specs[0].layers[0].source.is_none());

        // Second layer uses specific source
        assert!(specs[0].layers[1].source.is_some());
        assert!(matches!(
            specs[0].layers[1].source.as_ref(),
            Some(DataSource::Identifier(name)) if name == "comparison"
        ));
    }

    #[test]
    fn test_layer_from_with_cte() {
        let query = r#"
            WITH sales AS (SELECT date, revenue FROM transactions),
                 targets AS (SELECT date, goal FROM monthly_goals)
            VISUALISE
            DRAW line MAPPING date AS x, revenue AS y FROM sales
            DRAW line MAPPING date AS x, goal AS y FROM targets
        "#;

        let specs = parse_test_query(query).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].layers.len(), 2);

        assert!(matches!(
            specs[0].layers[0].source.as_ref(),
            Some(DataSource::Identifier(name)) if name == "sales"
        ));
        assert!(matches!(
            specs[0].layers[1].source.as_ref(),
            Some(DataSource::Identifier(name)) if name == "targets"
        ));
    }

    #[test]
    fn test_colour_scale_hex_code_conversion() {
        let query = r#"
          VISUALISE foo AS x
          SCALE color TO ['rgb(0, 0, 255)', 'green', '#FF0000']
        "#;
        let specs = parse_test_query(query).unwrap();

        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);

        // Check output_range instead of properties.palette
        let output_range = &scales[0].output_range;
        assert!(output_range.is_some());
        let output_range = output_range.as_ref().unwrap();

        let mut ok = false;
        if let OutputRange::Array(elems) = output_range {
            ok = matches!(&elems[0], ArrayElement::String(color) if color == "#0000ff");
            ok = ok && matches!(&elems[1], ArrayElement::String(color) if color == "#008000");
            ok = ok && matches!(&elems[2], ArrayElement::String(color) if color == "#ff0000");
        }
        assert!(ok);
        eprintln!("{:?}", output_range);
    }

    // ========================================
    // Null in Scale Input Range Tests
    // ========================================

    #[test]
    fn test_scale_from_with_null_max() {
        // SCALE x FROM [0, null] - explicit min, infer max
        let query = r#"
            VISUALISE x, y
            DRAW point
            SCALE x FROM [0, null]
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);
        // Scale aesthetic x is transformed to pos1
        assert_eq!(scales[0].aesthetic, "pos1");

        let input_range = scales[0].input_range.as_ref().unwrap();
        assert_eq!(input_range.len(), 2);
        assert!(matches!(&input_range[0], ArrayElement::Number(n) if *n == 0.0));
        assert!(matches!(&input_range[1], ArrayElement::Null));
    }

    #[test]
    fn test_scale_from_with_null_min() {
        // SCALE x FROM [null, 100] - infer min, explicit max
        let query = r#"
            VISUALISE x, y
            DRAW point
            SCALE x FROM [null, 100]
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);

        let input_range = scales[0].input_range.as_ref().unwrap();
        assert_eq!(input_range.len(), 2);
        assert!(matches!(&input_range[0], ArrayElement::Null));
        assert!(matches!(&input_range[1], ArrayElement::Number(n) if *n == 100.0));
    }

    #[test]
    fn test_scale_from_with_both_nulls() {
        // SCALE x FROM [null, null] - infer both (same as no FROM clause)
        let query = r#"
            VISUALISE x, y
            DRAW point
            SCALE x FROM [null, null]
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);

        let input_range = scales[0].input_range.as_ref().unwrap();
        assert_eq!(input_range.len(), 2);
        assert!(matches!(&input_range[0], ArrayElement::Null));
        assert!(matches!(&input_range[1], ArrayElement::Null));
    }

    #[test]
    fn test_scale_from_with_null_case_insensitive() {
        // NULL should be case-insensitive
        let query = r#"
            VISUALISE x, y
            DRAW point
            SCALE x FROM [0, NULL]
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        let input_range = scales[0].input_range.as_ref().unwrap();
        assert!(matches!(&input_range[1], ArrayElement::Null));
    }

    #[test]
    fn test_scale_from_with_null() {
        // Scale with partial input range: explicit start, infer end
        // Note: DATE/DATETIME are no longer scale types - temporal handling is done
        // via transforms that are automatically inferred from column data types
        let query = r#"
            VISUALISE date AS x, value AS y
            DRAW line
            SCALE x FROM ['2024-01-01', null]
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);

        let input_range = scales[0].input_range.as_ref().unwrap();
        assert_eq!(input_range.len(), 2);
        assert!(matches!(&input_range[0], ArrayElement::String(s) if s == "2024-01-01"));
        assert!(matches!(&input_range[1], ArrayElement::Null));
    }

    #[test]
    fn test_scale_via_date_transform() {
        // Explicit date transform via VIA clause
        let query = r#"
            VISUALISE date AS x, value AS y
            DRAW line
            SCALE x VIA date
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);
        // Scale aesthetic x is transformed to pos1
        assert_eq!(scales[0].aesthetic, "pos1");
        assert!(scales[0].transform.is_some());
        assert_eq!(scales[0].transform.as_ref().unwrap().name(), "date");
    }

    #[test]
    fn test_scale_via_integer_transform() {
        // Explicit integer transform via VIA clause
        let query = r#"
            VISUALISE val AS x, count AS y
            DRAW point
            SCALE x VIA integer
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);
        // Scale aesthetic x is transformed to pos1
        assert_eq!(scales[0].aesthetic, "pos1");
        assert!(scales[0].transform.is_some());
        assert_eq!(scales[0].transform.as_ref().unwrap().name(), "integer");
    }

    #[test]
    fn test_scale_via_int_alias() {
        // Integer transform using 'int' alias
        let query = r#"
            VISUALISE val AS x, count AS y
            DRAW point
            SCALE x VIA int
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);
        assert!(scales[0].transform.is_some());
        assert_eq!(scales[0].transform.as_ref().unwrap().name(), "integer");
    }

    #[test]
    fn test_scale_via_bigint_alias() {
        // Integer transform using 'bigint' alias
        let query = r#"
            VISUALISE val AS x, count AS y
            DRAW point
            SCALE x VIA bigint
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);
        assert!(scales[0].transform.is_some());
        assert_eq!(scales[0].transform.as_ref().unwrap().name(), "integer");
    }

    // ========================================
    // LABEL clause tests
    // ========================================

    #[test]
    fn test_scale_label_basic() {
        // Basic LABEL clause with string keys
        let query = r#"
            VISUALISE x AS x, y AS y
            DRAW bar
            SCALE DISCRETE x LABEL 'A' => 'Alpha', 'B' => 'Beta'
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);
        // Scale aesthetic is transformed to internal name
        assert_eq!(scales[0].aesthetic, "pos1");

        let spec = &scales[0].label_spec;
        assert_eq!(spec.rename_len(), 2);
        let key = |s: &str| zygos::Value::String(s.into());
        assert_eq!(spec.lookup(&key("A")), Some(Some("Alpha")));
        assert_eq!(spec.lookup(&key("B")), Some(Some("Beta")));
    }

    #[test]
    fn test_scale_label_with_null() {
        // LABEL with NULL to suppress labels
        let query = r#"
            VISUALISE x AS x, y AS y
            DRAW bar
            SCALE DISCRETE x LABEL 'internal' => NULL, 'visible' => 'Shown'
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        let spec = &scales[0].label_spec;
        let key = |s: &str| zygos::Value::String(s.into());
        assert_eq!(spec.lookup(&key("internal")), Some(None)); // NULL suppresses
        assert_eq!(spec.lookup(&key("visible")), Some(Some("Shown")));
    }

    #[test]
    fn test_scale_label_with_numeric_keys() {
        // LABEL with numeric keys (for binned scales)
        let query = r#"
            VISUALISE temp AS x, count AS y
            DRAW bar
            SCALE BINNED x LABEL 0 => '0-10', 10 => '10-20', 20 => '20-30'
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        let spec = &scales[0].label_spec;
        assert_eq!(spec.rename_len(), 3);
        // Unquoted numeric literals become typed number keys.
        assert_eq!(spec.lookup(&zygos::Value::Number(0.0)), Some(Some("0-10")));
        assert_eq!(
            spec.lookup(&zygos::Value::Number(10.0)),
            Some(Some("10-20"))
        );
        assert_eq!(
            spec.lookup(&zygos::Value::Number(20.0)),
            Some(Some("20-30"))
        );
    }

    #[test]
    fn test_scale_label_for_color_legend() {
        // LABEL for color legend labels
        let query = r#"
            VISUALISE x, y, category AS color
            DRAW point
            SCALE DISCRETE color LABEL 'cat_a' => 'Category A', 'cat_b' => 'Category B'
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);
        assert_eq!(scales[0].aesthetic, "color");

        let spec = &scales[0].label_spec;
        let key = |s: &str| zygos::Value::String(s.into());
        assert_eq!(spec.lookup(&key("cat_a")), Some(Some("Category A")));
        assert_eq!(spec.lookup(&key("cat_b")), Some(Some("Category B")));
    }

    #[test]
    fn test_scale_label_with_setting() {
        // LABEL combined with SETTING
        let query = r#"
            VISUALISE x, y
            DRAW bar
            SCALE DISCRETE x SETTING reverse => true LABEL 'A' => 'First', 'B' => 'Second'
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;

        // Check SETTING was parsed
        assert_eq!(scales[0].properties.get("reverse"), Some(&true.into()));

        // Check LABEL was parsed
        let spec = &scales[0].label_spec;
        let key = |s: &str| zygos::Value::String(s.into());
        assert_eq!(spec.lookup(&key("A")), Some(Some("First")));
        assert_eq!(spec.lookup(&key("B")), Some(Some("Second")));
    }

    #[test]
    fn test_scale_label_with_from_to() {
        // LABEL combined with FROM and TO clauses
        let query = r#"
            VISUALISE x, y, cat AS color
            DRAW point
            SCALE DISCRETE color FROM ['A', 'B'] TO ['red', 'blue']
                LABEL 'A' => 'Option A', 'B' => 'Option B'
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;

        // Check FROM was parsed
        let input_range = scales[0].input_range.as_ref().unwrap();
        assert_eq!(input_range.len(), 2);

        // Check TO was parsed
        assert!(scales[0].output_range.is_some());

        // Check LABEL was parsed
        let key = zygos::Value::String("A".into());
        assert_eq!(scales[0].label_spec.lookup(&key), Some(Some("Option A")));
    }

    #[test]
    fn test_scale_label_wildcard_template() {
        // Wildcard template for label generation
        let query = r#"
            VISUALISE x AS x, y AS y
            DRAW point
            SCALE CONTINUOUS x LABEL * => '{} units'
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;

        // Check the template was parsed, with no explicit renames
        assert!(scales[0].label_spec.rename_is_empty());
        assert_eq!(
            scales[0].label_spec.template().map(|t| t.source()),
            Some("{} units")
        );
    }

    #[test]
    fn test_scale_label_wildcard_with_explicit() {
        // Mixed explicit mappings and wildcard template
        let query = r#"
            VISUALISE x AS x, y AS y
            DRAW point
            SCALE DISCRETE x LABEL 'A' => 'Alpha', * => 'Category {}'
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;

        // Check explicit mapping was parsed
        let key = zygos::Value::String("A".into());
        assert_eq!(scales[0].label_spec.lookup(&key), Some(Some("Alpha")));

        // Check template was also parsed
        assert_eq!(
            scales[0].label_spec.template().map(|t| t.source()),
            Some("Category {}")
        );
    }

    #[test]
    fn test_scale_label_wildcard_uppercase() {
        // Wildcard template with uppercase transformation
        let query = r#"
            VISUALISE x AS x, y AS y
            DRAW bar
            SCALE DISCRETE x LABEL * => '{:UPPER}'
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;

        assert_eq!(
            scales[0].label_spec.template().map(|t| t.source()),
            Some("{:UPPER}")
        );
    }

    #[test]
    fn test_scale_label_wildcard_datetime() {
        // Wildcard template with datetime formatting
        let query = r#"
            VISUALISE date AS x, value AS y
            DRAW line
            SCALE CONTINUOUS x LABEL * => '{:time %b %Y}'
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;

        assert_eq!(
            scales[0].label_spec.template().map(|t| t.source()),
            Some("{:time %b %Y}")
        );
    }

    // ========================================
    // ORDINAL scale type tests
    // ========================================

    #[test]
    fn test_scale_ordinal_basic() {
        // Basic ORDINAL scale type
        let query = r#"
            VISUALISE x AS x, y AS y, category AS fill
            DRAW point
            SCALE ORDINAL fill FROM ['low', 'medium', 'high'] TO viridis
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(scales.len(), 1);
        assert_eq!(scales[0].aesthetic, "fill");
        assert!(scales[0].scale_type.is_some());
        assert_eq!(
            scales[0].scale_type.as_ref().unwrap().scale_type_kind(),
            crate::plot::ScaleTypeKind::Ordinal
        );

        // Check input range was parsed
        let input_range = scales[0].input_range.as_ref().unwrap();
        assert_eq!(input_range.len(), 3);

        // Check output range was parsed as palette
        assert!(scales[0].output_range.is_some());
    }

    #[test]
    fn test_scale_ordinal_with_explicit_colors() {
        // ORDINAL scale with explicit color array
        let query = r#"
            VISUALISE x AS x, y AS y, size_cat AS fill
            DRAW point
            SCALE ORDINAL fill FROM ['S', 'M', 'L'] TO ['#ff0000', '#00ff00', '#0000ff']
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(
            scales[0].scale_type.as_ref().unwrap().scale_type_kind(),
            crate::plot::ScaleTypeKind::Ordinal
        );
    }

    #[test]
    fn test_scale_ordinal_case_insensitive() {
        // ORDINAL should be case-insensitive
        let query = r#"
            VISUALISE x AS x, y AS y, cat AS color
            DRAW point
            SCALE ordinal color FROM ['a', 'b', 'c']
        "#;

        let specs = parse_test_query(query).unwrap();
        let scales = &specs[0].scales;
        assert_eq!(
            scales[0].scale_type.as_ref().unwrap().scale_type_kind(),
            crate::plot::ScaleTypeKind::Ordinal
        );
    }

    // ========================================================================
    // Basic Type Parser Tests
    // ========================================================================

    fn make_source(query: &str) -> SourceTree {
        SourceTree::new(query).unwrap()
    }

    #[test]
    fn test_build_titles_rejects_old_title_key() {
        let err =
            parse_test_specs("SELECT a FROM t VISUALISE a AS x DRAW point TITLE title => 'hi'")
                .unwrap_err();
        assert!(
            err.to_string().contains("`title` is now `main`"),
            "got: {}",
            err
        );
    }

    #[test]
    fn test_build_titles_rejects_old_subtitle_key() {
        let err =
            parse_test_specs("SELECT a FROM t VISUALISE a AS x DRAW point TITLE subtitle => 's'")
                .unwrap_err();
        assert!(
            err.to_string().contains("`subtitle` is now `sub`"),
            "got: {}",
            err
        );
    }

    #[test]
    fn test_build_titles_allows_quoted_old_keys() {
        // A TABULATE column genuinely named `subtitle`, quoted to opt out
        let specs =
            parse_test_specs("SELECT a FROM t TABULATE a TITLE `subtitle` => 'Sub'").unwrap();
        let Spec::Table(table) = &specs[0] else {
            panic!("expected table");
        };
        assert_eq!(
            table.titles.titles.get("subtitle"),
            Some(&Some("Sub".to_string()))
        );
    }

    #[test]
    fn test_parse_string_node() {
        let source = make_source("VISUALISE DRAW point TITLE main => 'hello world'");
        let root = source.root();

        let string_node = source.find_node(&root, "(string) @s").unwrap();
        let parsed = parse_string_node(&string_node, &source);
        assert_eq!(parsed, "hello world");
    }

    #[test]
    fn test_parse_number_node() {
        // Test integers
        let source = make_source("VISUALISE DRAW point SCALE x FROM [0, 100]");
        let root = source.root();

        let numbers = source.find_nodes(&root, "(number) @n");
        assert_eq!(numbers.len(), 2);
        assert_eq!(parse_number_node(&numbers[0], &source).unwrap(), 0.0);
        assert_eq!(parse_number_node(&numbers[1], &source).unwrap(), 100.0);

        // Test floats
        let source2 = make_source("VISUALISE DRAW point SCALE y FROM [-10.5, 20.75]");
        let root2 = source2.root();

        let numbers2 = source2.find_nodes(&root2, "(number) @n");
        assert_eq!(parse_number_node(&numbers2[0], &source2).unwrap(), -10.5);
        assert_eq!(parse_number_node(&numbers2[1], &source2).unwrap(), 20.75);
    }

    #[test]
    fn test_parse_array_node() {
        // Test array of strings
        let source = make_source("VISUALISE DRAW point SCALE x FROM ['a', 'b', 'c']");
        let root = source.root();

        let array_node = source.find_node(&root, "(array) @arr").unwrap();
        let parsed = parse_array_node(&array_node, &source).unwrap();

        assert_eq!(parsed.len(), 3);
        assert!(matches!(parsed[0], ArrayElement::String(ref s) if s == "a"));
        assert!(matches!(parsed[1], ArrayElement::String(ref s) if s == "b"));
        assert!(matches!(parsed[2], ArrayElement::String(ref s) if s == "c"));

        // Test array of numbers
        let source2 = make_source("VISUALISE DRAW point SCALE x FROM [0, 50, 100]");
        let root2 = source2.root();

        let array_node2 = source2.find_node(&root2, "(array) @arr").unwrap();
        let parsed2 = parse_array_node(&array_node2, &source2).unwrap();

        assert_eq!(parsed2.len(), 3);
        assert!(matches!(parsed2[0], ArrayElement::Number(n) if n == 0.0));
        assert!(matches!(parsed2[1], ArrayElement::Number(n) if n == 50.0));
        assert!(matches!(parsed2[2], ArrayElement::Number(n) if n == 100.0));
    }

    #[test]
    fn test_parse_array_node_parenthesized() {
        let source = make_source("VISUALISE DRAW point SCALE x FROM ('a', 'b', 'c')");
        let root = source.root();

        let array_node = source.find_node(&root, "(array) @arr").unwrap();
        let parsed = parse_array_node(&array_node, &source).unwrap();

        assert_eq!(parsed.len(), 3);
        assert!(matches!(parsed[0], ArrayElement::String(ref s) if s == "a"));
        assert!(matches!(parsed[1], ArrayElement::String(ref s) if s == "b"));
        assert!(matches!(parsed[2], ArrayElement::String(ref s) if s == "c"));

        let source2 = make_source("VISUALISE DRAW point SCALE x FROM (0, 50, 100)");
        let root2 = source2.root();

        let array_node2 = source2.find_node(&root2, "(array) @arr").unwrap();
        let parsed2 = parse_array_node(&array_node2, &source2).unwrap();

        assert_eq!(parsed2.len(), 3);
        assert!(matches!(parsed2[0], ArrayElement::Number(n) if n == 0.0));
        assert!(matches!(parsed2[1], ArrayElement::Number(n) if n == 50.0));
        assert!(matches!(parsed2[2], ArrayElement::Number(n) if n == 100.0));
    }

    #[test]
    fn test_parse_data_source() {
        // Test identifier
        let source = make_source("VISUALISE FROM sales DRAW bar");
        let root = source.root();

        let query = "(single_source_from source: (_) @source)";

        let from_node = source.find_node(&root, query).unwrap();
        let parsed = parse_data_source(&from_node, &source);
        assert!(matches!(parsed, DataSource::Identifier(ref name) if name == "sales"));

        // Test file path — the source field is the string node itself
        let source2 = make_source("VISUALISE FROM 'data.csv' DRAW bar");
        let root2 = source2.root();

        let from_node2 = source2.find_node(&root2, query).unwrap();
        let parsed2 = parse_data_source(&from_node2, &source2);
        assert!(matches!(parsed2, DataSource::FilePath(ref path) if path == "data.csv"));
    }

    #[test]
    fn test_parse_literal_value() {
        // Test string literal
        let source = make_source("VISUALISE DRAW point MAPPING 'red' AS color");
        let root = source.root();

        let literal_node = source.find_node(&root, "(literal_value) @lit").unwrap();
        let parsed = parse_literal_value(&literal_node, &source).unwrap();
        assert!(matches!(
            parsed,
            AestheticValue::Literal(ParameterValue::String(ref s)) if s == "red"
        ));

        // Test number literal
        let source2 = make_source("VISUALISE DRAW point MAPPING 42 AS size");
        let root2 = source2.root();

        let literal_node2 = source2.find_node(&root2, "(literal_value) @lit").unwrap();
        let parsed2 = parse_literal_value(&literal_node2, &source2).unwrap();
        assert!(matches!(parsed2, AestheticValue::Literal(ParameterValue::Number(n)) if n == 42.0));
    }

    #[test]
    fn test_parse_null_literal_value() {
        // Test null literal (used to remove global mappings)
        let source = make_source("VISUALISE DRAW point MAPPING null AS fill");
        let root = source.root();

        let literal_node = source.find_node(&root, "(literal_value) @lit").unwrap();
        let parsed = parse_literal_value(&literal_node, &source).unwrap();
        assert!(matches!(
            parsed,
            AestheticValue::Literal(ParameterValue::Null)
        ));
    }

    // ========================================
    // Coordinate System Inference Tests
    // ========================================

    #[test]
    fn test_infer_cartesian_from_x_y_mappings() {
        let query = "VISUALISE DRAW point MAPPING date AS x, value AS y";

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        // Should infer cartesian projection
        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(project.coord.coord_kind(), CoordKind::Cartesian);
        assert_eq!(project.aesthetics, vec!["x", "y"]);
    }

    #[test]
    fn test_infer_polar_from_angle_radius_mappings() {
        let query = "VISUALISE DRAW bar MAPPING cat AS angle, val AS radius";

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        // Should infer polar projection
        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(project.coord.coord_kind(), CoordKind::Polar);
        assert_eq!(project.aesthetics, vec!["radius", "angle"]);
    }

    #[test]
    fn test_explicit_project_overrides_inference() {
        // Explicitly use cartesian even though mappings use angle
        let query = r#"
            VISUALISE
            DRAW bar MAPPING cat AS angle, val AS radius
            PROJECT TO cartesian
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        // Should use explicit cartesian despite polar-looking mappings
        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(project.coord.coord_kind(), CoordKind::Cartesian);
    }

    #[test]
    fn test_conflicting_aesthetics_error() {
        // Using both x and angle should error
        let query = "VISUALISE DRAW point MAPPING a AS x, b AS angle";

        let result = parse_test_query(query);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("Conflicting"));
    }

    #[test]
    fn test_no_position_keeps_default() {
        // Only color mapping, no position aesthetics
        let query = "VISUALISE DRAW point MAPPING region AS color";

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        // Should have no explicit project (defaults will be used later)
        // The resolve_coord returns None when no position aesthetics found
        assert!(specs[0].project.is_none());
    }

    #[test]
    fn test_infer_from_global_mappings() {
        let query = "VISUALISE date AS x, value AS y DRAW point";

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        // Should infer cartesian from global mappings
        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(project.coord.coord_kind(), CoordKind::Cartesian);
    }

    #[test]
    fn test_infer_from_xmin_ymax_variants() {
        let query = "VISUALISE DRAW ribbon MAPPING date AS x, lo AS ymin, hi AS ymax";

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        // Should infer cartesian from position variants
        let project = specs[0].project.as_ref().unwrap();
        assert_eq!(project.coord.coord_kind(), CoordKind::Cartesian);
    }

    // ========================================
    // Position Adjustment Parsing Tests
    // ========================================

    #[test]
    fn test_position_stack_from_setting() {
        let query = r#"
            VISUALISE
            DRAW bar MAPPING cat AS x, val AS y, grp AS fill
            SETTING position => 'stack'
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert_eq!(specs[0].layers.len(), 1);
        assert_eq!(specs[0].layers[0].position, Position::stack());
    }

    #[test]
    fn test_position_dodge_from_setting() {
        let query = r#"
            VISUALISE
            DRAW bar MAPPING cat AS x, val AS y, grp AS fill
            SETTING position => 'dodge'
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert_eq!(specs[0].layers.len(), 1);
        assert_eq!(specs[0].layers[0].position, Position::dodge());
    }

    #[test]
    fn test_position_jitter_from_setting() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING cat AS x, val AS y
            SETTING position => 'jitter'
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert_eq!(specs[0].layers.len(), 1);
        assert_eq!(specs[0].layers[0].position, Position::jitter());
    }

    #[test]
    fn test_position_geom_defaults() {
        // Bar defaults to Stack (ggplot2 behavior)
        let query = r#"
            VISUALISE
            DRAW bar MAPPING cat AS x, val AS y
        "#;
        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();
        assert_eq!(specs[0].layers[0].position, Position::stack());

        // Point defaults to Identity
        let query = r#"
            VISUALISE
            DRAW point MAPPING cat AS x, val AS y
        "#;
        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();
        assert_eq!(specs[0].layers[0].position, Position::identity());

        // Boxplot defaults to Dodge
        let query = r#"
            VISUALISE
            DRAW boxplot MAPPING cat AS x, val AS y
        "#;
        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();
        assert_eq!(specs[0].layers[0].position, Position::dodge());
    }

    // ========================================
    // Parameter Name Normalization Tests
    // ========================================

    #[test]
    fn test_parameter_colour_normalized_to_color() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y SETTING colour => 'red'
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        // "colour" should be normalized to "color"
        assert!(specs[0].layers[0].parameters.contains_key("color"));
        assert!(!specs[0].layers[0].parameters.contains_key("colour"));
        // Color names are converted to hex codes during parsing
        assert_eq!(
            specs[0].layers[0].parameters.get("color"),
            Some(&"#ff0000".into())
        );
    }

    #[test]
    fn test_mapping_colour_normalized_to_color() {
        let query = r#"
            SELECT 1 as x, 2 as y
            VISUALISE DRAW line MAPPING x AS x, y AS y, region AS colour
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        assert!(specs[0].layers[0].mappings.contains_key("color"));
        assert!(!specs[0].layers[0].mappings.contains_key("colour"));
    }

    #[test]
    fn test_parameter_col_normalized_to_color() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y SETTING col => 'blue'
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        // "col" should be normalized to "color"
        assert!(specs[0].layers[0].parameters.contains_key("color"));
        assert!(!specs[0].layers[0].parameters.contains_key("col"));
        // Color names are converted to hex codes during parsing
        assert_eq!(
            specs[0].layers[0].parameters.get("color"),
            Some(&"#0000ff".into())
        );
    }

    #[test]
    fn test_parameter_mixed_with_colour() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y SETTING colour => 'green', opacity => 0.5
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
        let specs = result.unwrap();

        // "colour" normalized to "color", opacity unchanged
        assert!(specs[0].layers[0].parameters.contains_key("color"));
        assert!(specs[0].layers[0].parameters.contains_key("opacity"));
        // Color names are converted to hex codes during parsing
        assert_eq!(
            specs[0].layers[0].parameters.get("color"),
            Some(&"#008000".into())
        );
        assert_eq!(
            specs[0].layers[0].parameters.get("opacity"),
            Some(&0.5.into())
        );
    }

    // ========================================
    // FACET Variable Count Tests
    // ========================================

    #[test]
    fn test_facet_wrap_multiple_variables_error() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
            FACET region, category
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("single variable per dimension"),
            "Unexpected error: {}",
            msg
        );
    }

    #[test]
    fn test_facet_grid_multiple_variables_error() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
            FACET region, category BY grp
        "#;

        let result = parse_test_query(query);
        assert!(result.is_err());

        let query_cols = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
            FACET region BY grp, category
        "#;
        assert!(parse_test_query(query_cols).is_err());
    }

    #[test]
    fn test_facet_single_variables_ok() {
        let query = r#"
            VISUALISE
            DRAW point MAPPING x AS x, y AS y
            FACET region BY category
        "#;

        let result = parse_test_query(query);
        assert!(result.is_ok());
    }
}
