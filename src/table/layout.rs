//! Resolved table layout vocabulary: the positioned `TableCell`, its
//! `TableCellKind`, and the writer-neutral `TableClass` style classes —
//! plus the `TableLayout` assembly that composes cells, column labels,
//! headings and captions into a grid (`rowbind`, `compose_header`, ...).

use std::collections::BTreeMap;
use std::collections::HashSet;

use serde::Serialize;

use super::ColumnSection;
use crate::params::Parameters;
use crate::plot::ParameterValue;
use crate::titles::Titles;
use crate::{GgsqlError, Result};

/// What role a `TableCell` plays in the table's layout.
///
/// Naming follows R's gt package (`column_labels`, `body`, `stub`, ...).
/// Lets a writer tell cells apart (e.g. `<th>` vs `<td>`) without relying on
/// position — a column label is a `ColumnLabel` cell, not "whatever's in row
/// 0".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TableCellKind {
    /// A column label (gt's `column_labels`).
    ColumnLabel,
    /// The stub's own header cell (gt's `tab_stubhead()`) — sits on the
    /// column-label row, over a `TABULATE FORMAT STUB` column.
    StubHead,
    /// A data value (gt's `body`).
    Body,
    /// A computed value in a `SUMMARISE` row.
    SummaryValue,
    /// A row-label value in the stub (`TABULATE FORMAT STUB`, gt's `stub`).
    StubRowLabel,
    /// A summary row's label cell in the stub (`SUMMARISE`'s `rowlabel` or
    /// the operation name).
    SummaryLabel,
    /// A spanner cell, grouping several columns under one label (`TABULATE
    /// SPAN`).
    Spanner,
    /// The table's title (`TITLE main => ...`, gt's `gt_title`).
    Title,
    /// The table's subtitle (`TITLE sub => ...`, gt's `gt_subtitle`).
    Subtitle,
    /// The table's caption (`TITLE caption => ...`, gt's `tab_caption()`).
    /// Full-width like `Title`/`Subtitle`, but rendered outside the normal
    /// row grid entirely — see `HtmlWriter`'s module doc.
    Caption,
    /// An empty cell synthesized in `execute` to fill a grid position no
    /// real cell reaches. Distinct from whatever kind it visually stands in
    /// for, so kind-based filtering can't mistake it for real structure.
    Filler,
    /// A group label row above a group of body rows (`TABULATE FACET`,
    /// gt's `gt_group_heading`). Spans all columns; a body row, not a header.
    GroupHeading,
}

impl TableCellKind {
    /// Whether a cell of this kind is header-shaped rather than a plain data
    /// cell — decided by kind alone. `Caption` is excluded; a writer pulls it
    /// out of the grid instead of rendering it as either.
    pub fn is_header(self) -> bool {
        matches!(
            self,
            TableCellKind::ColumnLabel
                | TableCellKind::StubHead
                | TableCellKind::Spanner
                | TableCellKind::Title
                | TableCellKind::Subtitle
                | TableCellKind::Filler // every current case is header-shaped
                | TableCellKind::StubRowLabel
                | TableCellKind::SummaryLabel
        )
    }
}

impl std::fmt::Display for TableCellKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            TableCellKind::ColumnLabel => "column label",
            TableCellKind::StubHead => "stub head",
            TableCellKind::Body => "body",
            TableCellKind::SummaryValue => "summary value",
            TableCellKind::StubRowLabel => "stub row label",
            TableCellKind::SummaryLabel => "summary label",
            TableCellKind::Spanner => "spanner",
            TableCellKind::Title => "title",
            TableCellKind::Subtitle => "subtitle",
            TableCellKind::Caption => "caption",
            TableCellKind::Filler => "filler",
            TableCellKind::GroupHeading => "group heading",
        };
        write!(f, "{text}")
    }
}

/// A writer-neutral style class, one shared vocabulary for whichever part of
/// a table layout carries a `classes` field.
///
/// Styling roles are recorded here rather than derived from `TableCellKind`:
/// `kind` informs layout (header vs body, spans), classes inform style. A
/// writer maps each variant to its own class vocabulary — the HTML writer
/// prefixes its `Display` with `ggsql_`.
///
/// Variants are grouped by scope below (table/row/cell). Nothing in the
/// type enforces the grouping — it's a per-variant convention.
///
/// Naming follows gt's classes (`gt_row`, `gt_col_heading`,
/// `gt_column_spanner_outer`, ...). The structural variants are recorded by
/// `build_cells()`; the alignment variants are a cell's resolved `hjust`
/// expressed as a class, appended by `TableCell::discretise_hjust`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TableClass {
    // ------------------------- Table-scoped -------------------------
    // Applied by a writer to its own top-level elements (`<table>`,
    // `<tbody>`) — there's no resolved layout type to record them on.
    /// The whole table (gt's `gt_table`).
    Table,
    /// The `<tbody>` wrapping every body row (gt's `gt_table_body`). Not to
    /// be confused with the per-cell `Row`.
    TableBody,

    // -------------------------- Row-scoped --------------------------
    // Recorded on `TableRow::classes`, rendered on the `<tr>`.
    /// The `<tr>` wrapping a `Title`/`Subtitle` cell (gt's `gt_heading`).
    Heading,
    /// The `<tr>` wrapping the row of column-label cells (gt's
    /// `gt_col_headings` — note the plural, distinguishing it from the
    /// singular per-cell `gt_col_heading`).
    ColHeadingRow,
    /// The `<tr>` wrapping a spanner row (gt's `gt_spanner_row`).
    SpannerRow,
    /// The `<tr>` wrapping a `GroupHeading` cell (gt's
    /// `gt_group_heading_row`).
    GroupHeadingRow,
    /// The first body row of a facet group (gt's `gt_row_group_first`) —
    /// carries the thick border separating a group from what precedes it.
    RowGroupFirst,
    /// A `SUMMARISE` row (gt's `gt_summary_row`).
    SummaryRow,

    // -------------------------- Cell-scoped -------------------------
    // Recorded on `TableCell::classes`, rendered on the `<th>`/`<td>`.
    /// A body cell (gt's `gt_row`).
    Row,
    /// A row-label cell in the stub (`TableCellKind::StubRowLabel`).
    Stub,
    /// A group-label cell in a group stub column (`TableCellKind::
    /// GroupHeading`, gt's `gt_stub_row_group`).
    StubRowGroup,
    /// The stub's own header cell (`TableCellKind::StubHead`). No gt
    /// equivalent.
    StubHead,
    /// A column-label cell (gt's `gt_col_heading`).
    ColHeading,
    /// Every spanner cell, at every level (gt's `gt_column_spanner_outer`).
    Spanner,
    /// A spanner cell's label text (gt's `gt_column_spanner`). Special
    /// meaning for the HTML writer: it goes on an element inside the cell
    /// rather than on the cell itself.
    SpannerLabel,
    /// The title cell (gt's `gt_title`).
    Title,
    /// The subtitle cell (gt's `gt_subtitle`).
    Subtitle,
    /// The caption cell (gt's `gt_caption`).
    Caption,
    /// A group-label cell (`TableCellKind::GroupHeading`, gt's
    /// `gt_group_heading`).
    GroupHeading,
    /// A cell in a `SUMMARISE GROUP` row (gt's `gt_summary_row`).
    GroupSummary,
    /// A cell in the first row of a summary block — carries the border
    /// separating the block from what precedes it (gt's
    /// `gt_first_summary_row`).
    SummaryFirst,
    /// A cell in the last row of a summary block (gt's
    /// `gt_last_summary_row`).
    SummaryLast,
    /// A cell in a `SUMMARISE GRAND` row (gt's `gt_grand_summary_row`).
    GrandSummary,
    /// A cell in the first row of a bottom-placed grand-summary block —
    /// carries the double border separating the block from the body (gt's
    /// `gt_first_grand_summary_row`).
    GrandSummaryFirst,
    /// A cell in the last row of a top-placed grand-summary block — carries
    /// the double border separating the block from the body (gt's
    /// `gt_last_grand_summary_row_top`).
    GrandSummaryLast,
    /// Left/center/right-aligned cell content (gt's
    /// `gt_left`/`gt_center`/`gt_right`).
    AlignLeft,
    AlignCenter,
    AlignRight,
}

impl TableClass {
    /// The canonical style-conflict order for every writer: when two classes
    /// on the same element declare the same property, the one listed later
    /// wins. This is the CSS cascade's source-order rule made
    /// writer-neutral: a writer emitting a stylesheet uses this as rule
    /// order; a writer folding classes into inline styles sorts by this
    /// before folding. Classes not listed carry no declarations, so their
    /// position is irrelevant.
    pub(crate) const PRECEDENCE: &[TableClass] = &[
        TableClass::Table,
        TableClass::TableBody,
        TableClass::Row,
        TableClass::Stub,
        TableClass::StubRowGroup,
        TableClass::ColHeading,
        TableClass::ColHeadingRow,
        TableClass::Spanner,
        TableClass::SpannerLabel,
        TableClass::SpannerRow,
        TableClass::Title,
        TableClass::Subtitle,
        TableClass::Caption,
        TableClass::Heading,
        TableClass::GroupHeading,
        TableClass::GroupHeadingRow,
        TableClass::RowGroupFirst,
        TableClass::SummaryRow,
        TableClass::GroupSummary,
        TableClass::SummaryFirst,
        TableClass::SummaryLast,
        TableClass::GrandSummary,
        TableClass::GrandSummaryFirst,
        TableClass::GrandSummaryLast,
        TableClass::AlignLeft,
        TableClass::AlignCenter,
        TableClass::AlignRight,
    ];
}

impl std::fmt::Display for TableClass {
    /// The class-name suffix a writer hangs its own prefix on, e.g.
    /// `ggsql_row` for `Row` in the HTML writer.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            TableClass::Table => "table",
            TableClass::TableBody => "table_body",
            TableClass::Row => "row",
            TableClass::Stub => "stub",
            TableClass::StubRowGroup => "stub_row_group",
            TableClass::ColHeading => "col_heading",
            TableClass::ColHeadingRow => "col_heading_row",
            TableClass::SpannerRow => "spanner_row",
            TableClass::StubHead => "stub_head",
            TableClass::Spanner => "spanner",
            TableClass::SpannerLabel => "spanner_label",
            TableClass::AlignLeft => "left",
            TableClass::AlignCenter => "center",
            TableClass::AlignRight => "right",
            TableClass::Title => "title",
            TableClass::Subtitle => "subtitle",
            TableClass::Caption => "caption",
            TableClass::Heading => "heading",
            TableClass::SummaryRow => "summary_row",
            TableClass::GroupSummary => "group_summary",
            TableClass::SummaryFirst => "summary_first",
            TableClass::SummaryLast => "summary_last",
            TableClass::GrandSummary => "grand_summary",
            TableClass::GrandSummaryFirst => "grand_summary_first",
            TableClass::GrandSummaryLast => "grand_summary_last",
            TableClass::GroupHeading => "group_heading",
            TableClass::GroupHeadingRow => "group_heading_row",
            TableClass::RowGroupFirst => "row_group_first",
        };
        write!(f, "{text}")
    }
}

/// A single positioned cell within a resolved table layout.
///
/// Position is an inclusive grid rectangle: `top`/`bottom` are row indices,
/// `left`/`right` are column indices, 0-based, inclusive on both ends. A
/// non-spanning cell has `top == bottom` and `left == right`.
#[derive(Debug, Clone, Serialize)]
pub struct TableCell {
    /// What role this cell plays (column label, body, ...).
    pub kind: TableCellKind,
    /// Top row index (inclusive).
    pub top: usize,
    /// Bottom row index (inclusive).
    pub bottom: usize,
    /// Left column index (inclusive).
    pub left: usize,
    /// Right column index (inclusive).
    pub right: usize,
    /// The cell's text content.
    pub content: String,
    /// Display properties for this cell (e.g. `hjust`), resolved from its
    /// column's `FORMAT` `SETTING`. `ColumnLabel` and `Body` cells inherit
    /// their column's properties; a `Spanner` cell covers several columns
    /// at once, so it has none of its own.
    pub properties: Parameters,
    /// Style classes recorded at build time (see `TableClass`). A set, not
    /// a sequence: conflicts resolve by `TableClass::PRECEDENCE`,
    /// never by position in this list.
    pub classes: Vec<TableClass>,
}

impl TableCell {
    /// Build a cell with no display properties or classes. A
    /// `ColumnLabel`/`Body` cell should follow with `with_properties` and
    /// `with_classes`.
    pub(crate) fn new(
        kind: TableCellKind,
        top: usize,
        bottom: usize,
        left: usize,
        right: usize,
        content: String,
    ) -> Self {
        Self {
            kind,
            top,
            bottom,
            left,
            right,
            content,
            properties: Parameters::new(),
            classes: Vec::new(),
        }
    }

    /// A body cell (`TableClass::Row`).
    pub(crate) fn new_body(row: usize, col: usize, content: String) -> Self {
        Self::new(TableCellKind::Body, row, row, col, col, content)
            .with_classes(vec![TableClass::Row])
    }

    /// A column-label cell (`TableClass::ColHeading`).
    pub(crate) fn new_column_label(index: usize, content: String) -> Self {
        Self::new(TableCellKind::ColumnLabel, 0, 0, index, index, content)
            .with_classes(vec![TableClass::ColHeading])
    }

    /// The stub's header cell (`TableClass::StubHead`).
    pub(crate) fn new_stub_head(index: usize, content: String) -> Self {
        Self::new(TableCellKind::StubHead, 0, 0, index, index, content)
            .with_classes(vec![TableClass::StubHead])
    }

    /// A stub row-label cell (`TableClass::Row`, `TableClass::Stub`).
    pub(crate) fn new_stub_row_label(row: usize, index: usize, content: String) -> Self {
        Self::new(TableCellKind::StubRowLabel, row, row, index, index, content)
            .with_classes(vec![TableClass::Row, TableClass::Stub])
    }

    /// A summary value cell (`TableClass::Row`).
    pub(crate) fn new_summary_value(row: usize, col: usize, content: String) -> Self {
        Self::new(TableCellKind::SummaryValue, row, row, col, col, content)
            .with_classes(vec![TableClass::Row])
    }

    /// A summary row's stub label cell (`TableClass::Stub`).
    pub(crate) fn new_summary_label(row: usize, index: usize, content: String) -> Self {
        Self::new(TableCellKind::SummaryLabel, row, row, index, index, content)
            .with_classes(vec![TableClass::Stub])
    }

    /// A group-stub group-label cell (`TableClass::StubRowGroup`).
    pub(crate) fn new_stub_row_group(row: usize, index: usize, content: String) -> Self {
        Self::new(TableCellKind::GroupHeading, row, row, index, index, content)
            .with_classes(vec![TableClass::Row, TableClass::StubRowGroup])
    }

    /// A spanner cell (`TableClass::Spanner`, `SpannerLabel`, centered).
    pub(crate) fn new_spanner(row: usize, left: usize, right: usize, content: String) -> Self {
        Self::new(TableCellKind::Spanner, row, row, left, right, content).with_classes(vec![
            TableClass::Spanner,
            TableClass::SpannerLabel,
            TableClass::AlignCenter,
        ])
    }

    /// The title cell (`TableClass::Title`), spanning all `ncol` columns.
    pub(crate) fn new_title(ncol: usize, content: String) -> Self {
        Self::new(TableCellKind::Title, 0, 0, 0, ncol.max(1) - 1, content)
            .with_classes(vec![TableClass::Title])
    }

    /// The subtitle cell (`TableClass::Subtitle`), spanning all `ncol`
    /// columns.
    pub(crate) fn new_subtitle(row: usize, ncol: usize, content: String) -> Self {
        Self::new(
            TableCellKind::Subtitle,
            row,
            row,
            0,
            ncol.max(1) - 1,
            content,
        )
        .with_classes(vec![TableClass::Subtitle])
    }

    /// The caption cell (`TableClass::Caption`), spanning all `ncol` columns.
    pub(crate) fn new_caption(ncol: usize, content: String) -> Self {
        Self::new(TableCellKind::Caption, 0, 0, 0, ncol.max(1) - 1, content)
            .with_classes(vec![TableClass::Caption])
    }

    /// A group-label cell (`TableClass::GroupHeading`), spanning all `ncol`
    /// columns on its `row`.
    pub(crate) fn new_group_heading(row: usize, ncol: usize, content: String) -> Self {
        Self::new(TableCellKind::GroupHeading, row, row, 0, ncol - 1, content)
            .with_classes(vec![TableClass::GroupHeading])
    }

    /// Set this cell's display properties, e.g. to a column's resolved
    /// `FORMAT` `SETTING`.
    pub(crate) fn with_properties(mut self, properties: Parameters) -> Self {
        self.properties = properties;
        self
    }

    /// Record this cell's style classes, e.g. `TableClass::Row` for a
    /// body cell.
    pub(crate) fn with_classes(mut self, classes: Vec<TableClass>) -> Self {
        self.classes = classes;
        self
    }

    /// The alignment class this cell's `hjust` property implies, or `None`
    /// if it's absent or unrecognized. Numbers and keyword spellings
    /// standardise via `standardise_hjust`; the number is bucketed with the
    /// same `0.25`/`0.75` thresholds `VegaLiteWriter`'s `convert_hjust`
    /// uses.
    pub(crate) fn hjust_class(&self) -> Option<TableClass> {
        let n = standardise_hjust(self.properties.get("hjust")?)?;
        Some(if n <= 0.25 {
            TableClass::AlignLeft
        } else if n >= 0.75 {
            TableClass::AlignRight
        } else {
            TableClass::AlignCenter
        })
    }

    /// Fold this cell's resolved `hjust` into its alignment class appended
    /// to `classes`, removing `hjust` from `properties` so no writer renders
    /// it twice. An unrecognized value stays in `properties`.
    pub fn discretise_hjust(mut self) -> Self {
        let Some(class) = self.hjust_class() else {
            return self;
        };
        self.properties.remove("hjust");
        self.classes.push(class);
        self
    }

    /// Shift this cell down by `rows`, moving `top` and `bottom` together so
    /// a spanning cell keeps its height.
    pub fn offset_rows(&mut self, rows: usize) {
        self.top += rows;
        self.bottom += rows;
    }

    /// Shift this cell right by `cols`, moving `left` and `right` together
    /// so a spanning cell keeps its width.
    pub fn offset_cols(&mut self, cols: usize) {
        self.left += cols;
        self.right += cols;
    }

    /// Whether this cell belongs in a table's header rather than its body —
    /// delegates to `TableCellKind::is_header`. This is a layout distinction
    /// (which part of the table the cell sits in), not a rendering one: a
    /// writer may still emit body cells as header elements — e.g. the HTML
    /// writer renders a body `GroupHeading` as a `<th>`, while a header
    /// `Filler` gets a `<td>`.
    pub fn is_header(&self) -> bool {
        self.kind.is_header()
    }

    /// This cell's width in columns — `right - left + 1`, since both bounds
    /// are inclusive.
    pub fn width(&self) -> usize {
        self.right - self.left + 1
    }

    /// This cell's height in rows — `bottom - top + 1`, since both bounds
    /// are inclusive.
    pub fn height(&self) -> usize {
        self.bottom - self.top + 1
    }
}

/// One column's identity within a table layout: its source name and
/// resolved display label/properties, as resolved by
/// `create_table_columns`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TableColumn {
    /// The column's name in the resolved `DataFrame` — used to look its
    /// values up in `create_body`, independent of display order.
    pub name: String,
    /// The resolved `ColumnLabel` cell content for this column.
    pub label: String,
    /// Resolved `SETTING` properties for this column's cells (e.g. `hjust`),
    /// carried onto every `ColumnLabel`/`Body` cell in this column. A
    /// writer wanting a whole-column property (e.g. `width`) reads it here
    /// instead of the same value repeated across the column's cells.
    pub properties: Parameters,
    /// Which section of the table this column belongs to (`FORMAT`'s
    /// `BODY`/`STUB` target, `Body` if no `FORMAT` clause named it).
    pub target: ColumnSection,
}

impl TableColumn {
    /// Whether this column is a `TABULATE FORMAT STUB` column.
    pub fn is_stub(&self) -> bool {
        self.target.is_stub()
    }

    /// Whether this column is a `TABULATE FACET` group stub column.
    pub fn is_group_stub(&self) -> bool {
        self.target.is_group_stub()
    }
}

/// One row's resolved properties within a table layout. `classes` carries
/// row-scoped classes (e.g. `Heading`, `ColHeadingRow`) that belong on the
/// enclosing `<tr>` rather than on any cell.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TableRow {
    /// Resolved properties for this row's cells.
    pub properties: Parameters,
    /// Style classes recorded at build time (see `TableClass`) — row-scoped
    /// ones, e.g. `Heading`. A set, like `TableCell::classes`.
    pub classes: Vec<TableClass>,
    /// Whether this row belongs in a table's header rather than its body.
    /// `false` by default; set `true` for a spanner, column-label, title or
    /// subtitle row.
    pub is_header: bool,
    /// Whether this row is the caption's — always the layout's last row and
    /// never also a header (`TableLayout::validate` enforces both).
    pub is_caption: bool,
    /// This body row's group key (from `TABULATE FACET`): one rank per
    /// facet variable, outermost first; a prefix identifies the row's group
    /// at that nesting depth. Empty for header rows and tables without a
    /// facet. Group labels live only in cells, so this is just a key.
    pub group: Vec<usize>,
}

impl TableRow {
    /// A header row — everything else at its default.
    pub fn header() -> Self {
        Self {
            is_header: true,
            ..Self::default()
        }
    }

    /// The caption's row — everything else at its default.
    pub fn caption() -> Self {
        Self {
            is_caption: true,
            ..Self::default()
        }
    }

    /// A body row — the default; named for symmetry with `header()`/`caption()`.
    pub fn body() -> Self {
        Self::default()
    }

    /// A group-label row (`TableClass::GroupHeadingRow`) keyed by `group` —
    /// a body row, like the rows it labels.
    pub fn group_heading(group: Vec<usize>) -> Self {
        Self {
            classes: vec![TableClass::GroupHeadingRow],
            group,
            ..Self::body()
        }
    }

    /// A summary row (`TableClass::SummaryRow`) keyed by its chunk's `group`
    /// — empty for a `GRAND` row. The key marks the row as having no data
    /// row behind it, so later passes (group-stub merge, group-label weave)
    /// treat it accordingly.
    pub fn summary(group: Vec<usize>) -> Self {
        Self {
            classes: vec![TableClass::SummaryRow],
            group,
            ..Self::body()
        }
    }
}

/// The row extent a set of cells implies — the highest `bottom` plus one,
/// or `0` for no cells.
pub(crate) fn count_cell_rows(cells: &[TableCell]) -> usize {
    cells
        .iter()
        .map(|cell| cell.bottom)
        .max()
        .map_or(0, |r| r + 1)
}

/// The column extent a set of cells implies — the highest `right` plus one,
/// or `0` for no cells.
pub(crate) fn count_cell_cols(cells: &[TableCell]) -> usize {
    cells
        .iter()
        .map(|cell| cell.right)
        .max()
        .map_or(0, |r| r + 1)
}

/// Standardise an `hjust` value to a number: `"left"`,
/// `"center"`/`"centre"`, `"right"` become `0.0`, `0.5`, `1.0` (any other
/// string is `0.5`); a number passes through; anything else is `None`.
pub(crate) fn standardise_hjust(value: &ParameterValue) -> Option<f64> {
    match value {
        ParameterValue::String(s) if s == "left" => Some(0.0),
        ParameterValue::String(s) if s == "right" => Some(1.0),
        ParameterValue::String(_) => Some(0.5),
        ParameterValue::Number(n) => Some(*n),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plot::ParameterValue;

    #[test]
    fn table_cell_kind_display_names_every_variant() {
        assert_eq!(TableCellKind::ColumnLabel.to_string(), "column label");
        assert_eq!(TableCellKind::StubHead.to_string(), "stub head");
        assert_eq!(TableCellKind::Body.to_string(), "body");
        assert_eq!(TableCellKind::StubRowLabel.to_string(), "stub row label");
        assert_eq!(TableCellKind::Spanner.to_string(), "spanner");
        assert_eq!(TableCellKind::Title.to_string(), "title");
        assert_eq!(TableCellKind::Subtitle.to_string(), "subtitle");
        assert_eq!(TableCellKind::Caption.to_string(), "caption");
        assert_eq!(TableCellKind::Filler.to_string(), "filler");
        assert_eq!(TableCellKind::GroupHeading.to_string(), "group heading");
    }

    #[test]
    fn discretise_hjust_folds_hjust_into_a_class() {
        let discretised = |n: f64| {
            let properties = crate::params! { "hjust" => ParameterValue::Number(n) };
            TableCell::new(TableCellKind::Body, 0, 0, 0, 0, String::new())
                .with_properties(properties)
                .discretise_hjust()
        };
        assert_eq!(discretised(0.0).classes, [TableClass::AlignLeft]);
        assert_eq!(discretised(0.1).classes, [TableClass::AlignLeft]);
        assert_eq!(discretised(0.5).classes, [TableClass::AlignCenter]);
        assert_eq!(discretised(0.9).classes, [TableClass::AlignRight]);
        assert_eq!(discretised(1.0).classes, [TableClass::AlignRight]);
        // hjust is consumed, not copied.
        assert!(discretised(1.0).properties.is_empty());

        // The keyword spellings classify identically to their numbers.
        let discretised_str = |s: &str| {
            let properties = crate::params! { "hjust" => ParameterValue::String(s.to_string()) };
            TableCell::new(TableCellKind::Body, 0, 0, 0, 0, String::new())
                .with_properties(properties)
                .discretise_hjust()
        };
        assert_eq!(discretised_str("left").classes, [TableClass::AlignLeft]);
        assert_eq!(discretised_str("right").classes, [TableClass::AlignRight]);
        assert_eq!(discretised_str("center").classes, [TableClass::AlignCenter]);
        assert_eq!(discretised_str("centre").classes, [TableClass::AlignCenter]);
        // No hjust → no class.
        assert!(
            TableCell::new(TableCellKind::Body, 0, 0, 0, 0, String::new())
                .discretise_hjust()
                .classes
                .is_empty()
        );
    }
}

/// What belongs at one column of a rendered row, decided once for the whole
/// table by `TableLayout::slots_by_row` rather than worked out inline while
/// a writer walks columns. (The HTML spec's table model uses the same term:
/// it assigns cells to slots.)
pub(crate) enum Slot<'a> {
    /// A real cell starting at this column, `Filler` included — same render
    /// path as any other kind.
    Cell(&'a TableCell),
    /// A column a rowspan from an earlier row already claims — nothing
    /// rendered here at all.
    Skip,
}

/// A table's layout: its cells alongside one `TableRow` **per row index they
/// occupy** — not one per cell, since several cells can share a row (a
/// column-label row has one cell per column, but is still a single row) —
/// and one `TableColumn` per column index. Both the build-time composition
/// unit and the resolved handoff to a writer: every `create_*` helper below
/// builds all three together, so `rows` is never derived from `cells` and a
/// row's classification (`is_header`, `Heading`) is decided where its cells
/// are built.
///
/// The type is public because `Writer::write_table` takes one; construction
/// and composition stay crate-internal.
#[derive(Debug, Clone, Serialize)]
pub struct TableLayout {
    pub(crate) columns: Vec<TableColumn>,
    pub(crate) rows: Vec<TableRow>,
    pub(crate) cells: Vec<TableCell>,
}

impl TableLayout {
    /// Build a `TableLayout`, `debug_assert`ing that `rows.len()` matches
    /// the row extent `cells` implies and that `cells` stays within
    /// `columns`' width — a part-way layout (e.g. spanners covering only
    /// some columns) may be narrower; `validate` requires the full width
    /// once composed.
    pub(crate) fn new(
        columns: Vec<TableColumn>,
        rows: Vec<TableRow>,
        cells: Vec<TableCell>,
    ) -> TableLayout {
        debug_assert_eq!(
            rows.len(),
            count_cell_rows(&cells),
            "TableLayout's row count doesn't match its own cells' row extent"
        );
        debug_assert!(
            columns.len() >= count_cell_cols(&cells),
            "TableLayout's cells exceed its columns' width"
        );
        TableLayout {
            columns,
            rows,
            cells,
        }
    }

    /// Number of rows in the layout — heading, spanner, and column-label
    /// rows included, not just data rows.
    pub fn nrow(&self) -> usize {
        self.rows.len()
    }

    /// Number of columns in the layout.
    pub fn ncol(&self) -> usize {
        self.columns.len()
    }

    /// The layout's cells: one per column label and per data value.
    pub fn cells(&self) -> &[TableCell] {
        &self.cells
    }

    /// Resolved per-column properties — a writer wanting a whole-column
    /// value (e.g. `width`) reads it here instead of the same value repeated
    /// across the column's cells.
    pub fn columns(&self) -> &[TableColumn] {
        &self.columns
    }

    /// Resolved per-row properties, symmetric with `columns`.
    pub fn rows(&self) -> &[TableRow] {
        &self.rows
    }

    /// Row indices partitioned into header and body (each ascending), per
    /// `TableRow::is_header`. A caption's row (`TableRow::is_caption`)
    /// belongs to neither, so the two vecs' combined length is the
    /// caption-free row count.
    pub fn header_and_body_rows(&self) -> (Vec<usize>, Vec<usize>) {
        let mut header_rows = Vec::new();
        let mut body_rows = Vec::new();
        for (idx, row) in self.rows.iter().enumerate() {
            if row.is_caption {
                continue;
            }
            if row.is_header {
                header_rows.push(idx);
            } else {
                body_rows.push(idx);
            }
        }
        (header_rows, body_rows)
    }

    /// What belongs at every column of every header/body row, decided once
    /// for the whole table in one pass over the cells — a cell's
    /// rowspan/colspan footprint is marked as the cell itself is placed.
    /// Keyed by row index, each value one `Slot` per column. Caption cells
    /// stay out: the caption's row is the layout's last (`validate`
    /// enforces), outside this grid, and a writer renders the caption
    /// outside the row flow anyway.
    ///
    /// Every grid position is expected to already be a real `Cell` or a
    /// `Skip` by the time this runs; see the `expect` below.
    pub(crate) fn slots_by_row(&self) -> BTreeMap<usize, Vec<Slot<'_>>> {
        let (header_rows, body_rows) = self.header_and_body_rows();
        let nrow = header_rows.len() + body_rows.len();
        let ncol = self.ncol();
        let mut grid: Vec<Vec<Option<Slot<'_>>>> = (0..nrow)
            .map(|_| (0..ncol).map(|_| None).collect())
            .collect();
        for cell in self
            .cells
            .iter()
            .filter(|cell| cell.kind != TableCellKind::Caption)
        {
            for row in &mut grid[cell.top..=cell.bottom] {
                for col in &mut row[cell.left..=cell.right] {
                    *col = Some(Slot::Skip);
                }
            }
            grid[cell.top][cell.left] = Some(Slot::Cell(cell));
        }

        grid.into_iter()
            .enumerate()
            .map(|(row, row_slots)| {
                let slots = row_slots
                    .into_iter()
                    .map(|slot| {
                        slot.expect(
                            "a resolved table's cells cover every grid position; a gap here is an \
                             execute bug",
                        )
                    })
                    .collect();
                (row, slots)
            })
            .collect()
    }

    /// Stack `bottom` below `self`, offsetting `bottom`'s cells down by
    /// `self`'s row extent and concatenating both sides' `rows` — no
    /// offsetting needed there, since a `TableRow`'s position *is* its
    /// index, unlike a `TableCell`'s rectangle.
    pub(crate) fn rowbind(self, mut bottom: TableLayout) -> TableLayout {
        debug_assert_eq!(
            self.columns, bottom.columns,
            "rowbind both sides to have identical columns"
        );
        if self.rows.is_empty() {
            return bottom;
        }
        if bottom.rows.is_empty() {
            return self;
        }

        let row_offset = self.nrow();
        for cell in &mut bottom.cells {
            cell.offset_rows(row_offset);
        }

        let mut rows = self.rows;
        rows.extend(bottom.rows);
        let mut cells = self.cells;
        cells.extend(bottom.cells);

        TableLayout::new(self.columns, rows, cells)
    }

    /// Check a fully composed layout: shape extents, caption placement,
    /// header-before-body ordering, and cell overlaps — one `validate_*`
    /// helper per invariant.
    pub fn validate(&self) -> Result<()> {
        self.validate_shape()?;
        self.validate_caption()?;
        self.validate_row_order()?;
        self.validate_overlaps()
    }

    /// `rows` and `columns` must match the extents `cells` implies.
    fn validate_shape(&self) -> Result<()> {
        let row_extent = count_cell_rows(&self.cells);
        if self.rows.len() != row_extent {
            return Err(GgsqlError::ValidationError(format!(
                "Table layout has {} rows but its cells span {row_extent}",
                self.rows.len()
            )));
        }
        if !self.cells.is_empty() {
            let col_extent = count_cell_cols(&self.cells);
            if self.columns.len() != col_extent {
                return Err(GgsqlError::ValidationError(format!(
                    "Table layout has {} columns but its cells span {col_extent}",
                    self.columns.len()
                )));
            }
        }
        Ok(())
    }

    /// The caption row is the one row a `Caption` cell may occupy: at most
    /// one, always the layout's last, never a header.
    fn validate_caption(&self) -> Result<()> {
        let caption_rows: Vec<usize> = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(idx, row)| row.is_caption.then_some(idx))
            .collect();
        if caption_rows.len() > 1 {
            return Err(GgsqlError::ValidationError(format!(
                "Table layout has {} caption rows; at most one is allowed",
                caption_rows.len()
            )));
        }
        let caption_cells: Vec<&TableCell> = self
            .cells
            .iter()
            .filter(|cell| cell.kind == TableCellKind::Caption)
            .collect();
        if let Some(&caption_row) = caption_rows.first() {
            if self.rows[caption_row].is_header {
                return Err(GgsqlError::ValidationError(
                    "Table layout's caption row is also marked as a header row".to_string(),
                ));
            }
            if caption_row != self.nrow() - 1 {
                return Err(GgsqlError::ValidationError(format!(
                    "Table layout's caption row is row {caption_row}, not its last row"
                )));
            }
            if caption_cells.len() != 1 || caption_cells[0].top != caption_row {
                return Err(GgsqlError::ValidationError(format!(
                    "Table layout's caption row (row {caption_row}) must be occupied by exactly one Caption cell"
                )));
            }
        } else if !caption_cells.is_empty() {
            return Err(GgsqlError::ValidationError(
                "Table layout has a Caption cell but no caption row".to_string(),
            ));
        }
        Ok(())
    }

    /// Every header row must sit above every body row — writers render the
    /// two as separate blocks (HTML's `<thead>`/`<tbody>`).
    fn validate_row_order(&self) -> Result<()> {
        let (header_rows, body_rows) = self.header_and_body_rows();
        if let (Some(&max_header_row), Some(&min_body_row)) =
            (header_rows.last(), body_rows.first())
        {
            if max_header_row >= min_body_row {
                return Err(GgsqlError::ValidationError(format!(
                    "Table layout renders headers and body as separate blocks, so every header \
                     row must sit above every body row; found a header row at {max_header_row} \
                     at or below a body row at {min_body_row}"
                )));
            }
        }
        Ok(())
    }

    /// No two cells may claim the same grid position.
    ///
    /// Walks every cell's full footprint into a map of occupied positions to
    /// the `TableCellKind` that claimed each one, erroring — naming both
    /// kinds — on the first double claim. `O(total cell area)`.
    fn validate_overlaps(&self) -> Result<()> {
        let mut occupied: std::collections::HashMap<(usize, usize), TableCellKind> =
            std::collections::HashMap::new();

        for cell in &self.cells {
            for row in cell.top..=cell.bottom {
                for col in cell.left..=cell.right {
                    if let Some(existing_kind) = occupied.insert((row, col), cell.kind) {
                        return Err(GgsqlError::ValidationError(format!(
                            "Table layout has a {existing_kind} cell and a {} cell clashing at row {row}, column {col}",
                            cell.kind
                        )));
                    }
                }
            }
        }

        Ok(())
    }

    /// Consume `self` into just its cells.
    #[cfg(test)]
    pub(crate) fn into_cells(self) -> Vec<TableCell> {
        self.cells
    }
}
/// Build the title/subtitle heading rows (gt's `title_row`/`subtitle_row`),
/// each spanning the table's full width and numbered locally from
/// `top == 0`. Each row carries `TableClass::Heading` (gt's `gt_heading`).
pub(crate) fn create_heading(
    title: Option<&str>,
    subtitle: Option<&str>,
    columns: &[TableColumn],
) -> TableLayout {
    let ncol = columns.len();
    let mut cells = Vec::new();
    if let Some(title) = title {
        cells.push(TableCell::new_title(ncol, title.to_string()));
    }
    if let Some(subtitle) = subtitle {
        let row = cells.len();
        cells.push(TableCell::new_subtitle(row, ncol, subtitle.to_string()));
    }
    let rows = vec![
        TableRow {
            classes: vec![TableClass::Heading],
            ..TableRow::header()
        };
        cells.len()
    ];
    TableLayout::new(columns.to_vec(), rows, cells)
}
/// Build the caption cell (gt's `tab_caption()`), spanning the table's full
/// width at local row 0; `rowbind` places it at the very end of the layout.
/// `HtmlWriter` pulls this cell out of the grid before rendering, since HTML
/// requires `<caption>` outside `<thead>`/`<tbody>`. Its row carries no
/// class — a caption never lands in a rendered `<tr>`.
pub(crate) fn create_caption(caption: Option<&str>, columns: &[TableColumn]) -> TableLayout {
    match caption {
        Some(caption) => TableLayout::new(
            columns.to_vec(),
            vec![TableRow::caption()],
            vec![TableCell::new_caption(columns.len(), caption.to_string())],
        ),
        None => TableLayout::new(columns.to_vec(), Vec::new(), Vec::new()),
    }
}
/// Build one `ColumnLabel` cell per non-stub column, numbered locally from
/// `top == 0`. Skips every stub column; `create_stubhead` builds those.
pub(crate) fn create_column_labels(columns: &[TableColumn]) -> Vec<TableCell> {
    columns
        .iter()
        .enumerate()
        .filter(|(_, column)| !column.is_stub())
        .map(|(index, column)| {
            TableCell::new_column_label(index, column.label.clone())
                .with_properties(column.properties.clone())
        })
        .collect()
}

/// A table's resolved `TITLE main`/`sub`/`caption` texts.
#[derive(Debug, Clone, Default)]
pub(crate) struct TableTitles {
    pub title: Option<String>,
    pub subtitle: Option<String>,
    pub caption: Option<String>,
}

/// Pop the reserved `main`/`sub`/`caption` keys out of a `TABULATE`
/// `TITLE` clause's resolved map into `TableTitles`, leaving only genuine
/// column-name overrides behind. `.flatten()` treats "key absent" and "key
/// present but NULL" the same: neither produces a title/subtitle/caption.
pub(crate) fn extract_table_titles(titles: &mut Titles) -> TableTitles {
    TableTitles {
        title: titles.titles.remove("main").flatten(),
        subtitle: titles.titles.remove("sub").flatten(),
        caption: titles.titles.remove("caption").flatten(),
    }
}

/// Move every stub column to the front — group stub columns first, in
/// nesting-depth order, then STUB columns — preserving each section's
/// relative order. Runs after `reorder_table_columns`, as the final word on
/// column position — a SPAN can never cover a stub column
/// (`Table::validate_boundaries`).
pub(crate) fn move_stub_columns(mut columns: Vec<TableColumn>) -> Vec<TableColumn> {
    columns.sort_by_key(|c| c.target.sort_order());
    columns
}
/// Stack spanner rows above column labels, letting a column with no spanner
/// covering it stretch its own label upward over the gap, then fill the
/// remaining gaps.
pub(crate) fn compose_header(spanners: TableLayout, column_labels: TableLayout) -> TableLayout {
    let num_spanner_rows = spanners.nrow();
    let header = spanners.rowbind(column_labels);
    let header = stretch_unspanned_column_labels(header, num_spanner_rows);
    fill_spanner_gaps(header, num_spanner_rows)
}

/// Grow a column's label cell upward into every consecutive spanner row
/// above it (starting from the row closest to the labels) that has no
/// spanner covering that column, stopping at the first one that does —
/// turning those rows into a `rowspan` on the label instead of separate
/// blank filler cells. gt only stretches into the single row immediately
/// above the labels, even when rows further up are also empty. Only touches
/// cells — row count/order is unaffected.
fn stretch_unspanned_column_labels(
    mut header: TableLayout,
    num_spanner_rows: usize,
) -> TableLayout {
    if num_spanner_rows == 0 {
        return header;
    }

    let ncol = header.ncol();
    let mut stretch_depth = vec![0usize; ncol];
    for (column, depth) in stretch_depth.iter_mut().enumerate() {
        for row in (0..num_spanner_rows).rev() {
            let covered = header.cells.iter().any(|c| {
                c.kind == TableCellKind::Spanner
                    && c.top == row
                    && c.left <= column
                    && column <= c.right
            });
            if covered {
                break;
            }
            *depth += 1;
        }
    }

    for label in header
        .cells
        .iter_mut()
        // A stub column can never be spanned (`Table::validate_boundaries`),
        // so its stretch always reaches the full spanner height.
        .filter(|c| matches!(c.kind, TableCellKind::ColumnLabel | TableCellKind::StubHead))
    {
        // Assumes every label cell is exactly one column wide (true of
        // everything create_column_labels/create_stubhead produce) — a wider
        // one would need its own stretch depth reconciled across its whole
        // span, not just `left`.
        label.top -= stretch_depth[label.left];
    }

    header
}

/// Fill every spanner-row position the stretch above couldn't reach with a
/// real, empty `Filler` cell.
fn fill_spanner_gaps(mut header: TableLayout, num_spanner_rows: usize) -> TableLayout {
    let ncol = header.ncol();

    // Coverage set, O(area) like `TableLayout::validate`.
    let mut occupied: HashSet<(usize, usize)> = HashSet::new();
    for cell in &header.cells {
        for row in cell.top..=cell.bottom {
            for col in cell.left..=cell.right {
                occupied.insert((row, col));
            }
        }
    }

    for row in 0..num_spanner_rows {
        for col in 0..ncol {
            if occupied.contains(&(row, col)) {
                continue;
            }
            header.cells.push(
                TableCell::new(TableCellKind::Filler, row, row, col, col, String::new())
                    .with_classes(vec![TableClass::Spanner]),
            );
        }
    }

    header
}

#[cfg(test)]
mod assembly_tests {
    use super::*;
    use crate::params::Parameters;
    use crate::{ColumnSection, GgsqlError};

    fn column(name: &str, label: &str) -> TableColumn {
        TableColumn {
            name: name.to_string(),
            label: label.to_string(),
            properties: Parameters::new(),
            target: ColumnSection::Body,
        }
    }

    fn stub_column(name: &str) -> TableColumn {
        TableColumn {
            target: ColumnSection::Stub,
            ..column(name, name)
        }
    }
    #[test]
    fn create_column_labels_builds_one_cell_per_column_at_row_zero() {
        let columns = vec![column("id", "id"), column("name", "name")];

        let labels = create_column_labels(&columns);

        assert_eq!(labels.len(), 2);
        assert_eq!(labels[0].kind, TableCellKind::ColumnLabel);
        assert_eq!(labels[0].top, 0);
        assert_eq!(labels[0].bottom, 0);
        assert_eq!(labels[0].left, 0);
        assert_eq!(labels[0].right, 0);
        assert_eq!(labels[0].content, "id");
        assert_eq!(labels[1].left, 1);
        assert_eq!(labels[1].right, 1);
        assert_eq!(labels[1].content, "name");
    }

    #[test]
    fn create_column_labels_skips_a_stub_column() {
        let columns = vec![stub_column("region"), column("sales", "sales")];

        let labels = create_column_labels(&columns);

        assert_eq!(labels.len(), 1);
        assert_eq!(labels[0].kind, TableCellKind::ColumnLabel);
        assert_eq!(labels[0].left, 1);
        assert_eq!(labels[0].content, "sales");
    }

    #[test]
    fn move_stub_columns_moves_stub_columns_to_the_front_preserving_relative_order() {
        let columns = vec![
            column("a", "a"),
            stub_column("b"),
            column("c", "c"),
            stub_column("d"),
        ];

        let result = move_stub_columns(columns);

        assert_eq!(
            result.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            vec!["b", "d", "a", "c"]
        );
    }

    #[test]
    fn move_stub_columns_puts_group_stubs_first_in_depth_order() {
        let group_stub = |name: &str, depth: usize| TableColumn {
            target: ColumnSection::GroupStub(depth),
            ..column(name, name)
        };
        let columns = vec![
            column("a", "a"),
            stub_column("b"),
            group_stub("c", 1),
            group_stub("d", 0),
        ];

        let result = move_stub_columns(columns);

        assert_eq!(
            result.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            vec!["d", "c", "b", "a"]
        );
    }

    #[test]
    fn move_stub_columns_is_a_no_op_with_no_stub_columns() {
        let columns = vec![column("a", "a"), column("b", "b")];

        let result = move_stub_columns(columns);

        assert_eq!(
            result.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            vec!["a", "b"]
        );
    }
    fn cell(kind: TableCellKind, top: usize, bottom: usize, content: &str) -> TableCell {
        TableCell::new(kind, top, bottom, 0, 0, content.to_string())
    }

    /// Wrap a hand-built `Vec<TableCell>` into a `TableLayout` for a test,
    /// with exactly as many default rows and columns as `cells` implies —
    /// satisfies `TableLayout::new`'s invariants without every test having
    /// to spell out `rows`/`columns` vecs of its own.
    fn layout(cells: Vec<TableCell>) -> TableLayout {
        let ncol = count_cell_cols(&cells);
        layout_wide(cells, ncol)
    }

    /// `layout`, with an explicit column count — for a part that doesn't
    /// itself touch every column of the table it belongs to (a spanner row
    /// covering only some columns, or an empty part).
    fn layout_wide(cells: Vec<TableCell>, ncol: usize) -> TableLayout {
        let columns = (0..ncol).map(|i| column(&i.to_string(), "")).collect();
        let rows = vec![TableRow::default(); count_cell_rows(&cells)];
        TableLayout::new(columns, rows, cells)
    }

    #[test]
    fn rowbind_shifts_the_bottom_below_a_single_top_row() {
        let column_labels = vec![cell(TableCellKind::ColumnLabel, 0, 0, "id")];
        let body = vec![
            cell(TableCellKind::Body, 0, 0, "1"),
            cell(TableCellKind::Body, 1, 1, "2"),
        ];

        let cells = layout(column_labels).rowbind(layout(body)).cells;

        assert_eq!(cells.len(), 3);
        assert_eq!(cells[0].kind, TableCellKind::ColumnLabel);
        assert_eq!(cells[0].top, 0);
        assert_eq!(cells[1].kind, TableCellKind::Body);
        assert_eq!(cells[1].top, 1);
        assert_eq!(cells[1].bottom, 1);
        assert_eq!(cells[2].top, 2);
        assert_eq!(cells[2].bottom, 2);
    }

    #[test]
    fn rowbind_offsets_by_the_top_rows_actual_extent_not_a_hardcoded_one() {
        // `rowbind` offsets by `top.rows.len()` rather than assuming exactly
        // one row — pin that down directly, independent of whichever caller
        // happens to produce a multi-row `top`.
        let column_labels = vec![cell(TableCellKind::ColumnLabel, 0, 1, "id")];
        let body = vec![cell(TableCellKind::Body, 0, 0, "1")];

        let cells = layout(column_labels).rowbind(layout(body)).cells;

        assert_eq!(cells[1].top, 2);
        assert_eq!(cells[1].bottom, 2);
    }

    #[test]
    fn rowbind_returns_bottom_unchanged_when_top_is_empty() {
        let body = vec![cell(TableCellKind::Body, 0, 0, "1")];

        let cells = layout_wide(Vec::new(), 1).rowbind(layout(body)).cells;

        assert_eq!(cells.len(), 1);
        assert_eq!(cells[0].top, 0);
    }

    #[test]
    fn rowbind_offsets_by_rows_even_when_the_top_has_no_cells() {
        let mut top = layout_wide(Vec::new(), 1);
        top.rows = vec![TableRow::default(); 2];
        let body = vec![cell(TableCellKind::Body, 0, 0, "1")];

        let cells = top.rowbind(layout(body)).cells;

        assert_eq!(cells[0].top, 2);
        assert_eq!(cells[0].bottom, 2);
    }

    #[test]
    fn rowbind_returns_top_unchanged_when_bottom_is_empty() {
        let column_labels = vec![cell(TableCellKind::ColumnLabel, 0, 0, "id")];

        let cells = layout(column_labels)
            .rowbind(layout_wide(Vec::new(), 1))
            .cells;

        assert_eq!(cells.len(), 1);
        assert_eq!(cells[0].top, 0);
    }

    #[test]
    fn compose_header_stretches_an_unspanned_columns_label_over_the_gap() {
        // "G" covers a, b (columns 0, 1) at the one spanner row; c has no
        // spanner at all. c is a StubHead: a stub column is never spanned,
        // so it stretches the same way an unspanned ColumnLabel does.
        let spanners = vec![cell_at(TableCellKind::Spanner, 0, 0, 0, 1)];
        let column_labels = vec![
            cell_at(TableCellKind::ColumnLabel, 0, 0, 0, 0),
            cell_at(TableCellKind::ColumnLabel, 0, 0, 1, 1),
            cell_at(TableCellKind::StubHead, 0, 0, 2, 2),
        ];

        let header = compose_header(layout_wide(spanners, 3), layout(column_labels)).cells;

        let a = header
            .iter()
            .find(|c| c.kind == TableCellKind::ColumnLabel && c.left == 0)
            .unwrap();
        let c = header
            .iter()
            .find(|c| c.kind == TableCellKind::StubHead && c.left == 2)
            .unwrap();
        assert_eq!((a.top, a.bottom), (1, 1));
        assert_eq!((c.top, c.bottom), (0, 1));
    }

    #[test]
    fn compose_header_stops_stretching_at_the_first_row_that_covers_the_column() {
        // "Outer" (row 0, the far level) covers both a and b; "Inner" (row
        // 1, next to the labels) covers only a. b's row-1 gap is contiguous
        // with the labels, so it stretches by one row — but row 0 already
        // covers b, so the stretch must stop there, not skip past it.
        let spanners = vec![
            cell_at(TableCellKind::Spanner, 0, 0, 0, 1),
            cell_at(TableCellKind::Spanner, 1, 1, 0, 0),
        ];
        let column_labels = vec![
            cell_at(TableCellKind::ColumnLabel, 0, 0, 0, 0),
            cell_at(TableCellKind::ColumnLabel, 0, 0, 1, 1),
        ];

        let header = compose_header(layout(spanners), layout(column_labels)).cells;

        let a = header
            .iter()
            .find(|c| c.kind == TableCellKind::ColumnLabel && c.left == 0)
            .unwrap();
        let b = header
            .iter()
            .find(|c| c.kind == TableCellKind::ColumnLabel && c.left == 1)
            .unwrap();
        assert_eq!((a.top, a.bottom), (2, 2));
        assert_eq!((b.top, b.bottom), (1, 2));
    }

    #[test]
    fn compose_header_stretches_across_every_row_when_none_of_them_cover_the_column() {
        // "G" (row 1) covers only a; "H" (row 0) covers only b; c has no
        // spanner at either level, so its label absorbs both rows.
        let spanners = vec![
            cell_at(TableCellKind::Spanner, 0, 0, 1, 1),
            cell_at(TableCellKind::Spanner, 1, 1, 0, 0),
        ];
        let column_labels = vec![
            cell_at(TableCellKind::ColumnLabel, 0, 0, 0, 0),
            cell_at(TableCellKind::ColumnLabel, 0, 0, 1, 1),
            cell_at(TableCellKind::ColumnLabel, 0, 0, 2, 2),
        ];

        let header = compose_header(layout_wide(spanners, 3), layout(column_labels)).cells;

        let c = header
            .iter()
            .find(|cell| cell.kind == TableCellKind::ColumnLabel && cell.left == 2)
            .unwrap();
        assert_eq!((c.top, c.bottom), (0, 2));
    }

    #[test]
    fn compose_header_fills_a_spanner_gap_a_stretch_cant_reach() {
        // Stub column a, plus X(b,c) level 1, Y(c,d) level 2, Z(b,c) level 3:
        // d at Z's row (topmost) and b at Y's row (middle) are gaps neither
        // the stub head nor d's own label stretch reaches.
        let spanners = vec![
            cell_at(TableCellKind::Spanner, 0, 0, 1, 2), // Z, topmost
            cell_at(TableCellKind::Spanner, 1, 1, 2, 3), // Y, middle
            cell_at(TableCellKind::Spanner, 2, 2, 1, 2), // X, bottom-most
        ];
        let column_labels = vec![
            cell_at(TableCellKind::StubHead, 0, 0, 0, 0),
            cell_at(TableCellKind::ColumnLabel, 0, 0, 1, 1),
            cell_at(TableCellKind::ColumnLabel, 0, 0, 2, 2),
            cell_at(TableCellKind::ColumnLabel, 0, 0, 3, 3),
        ];

        let header = compose_header(layout(spanners), layout(column_labels)).cells;

        let fillers: Vec<_> = header
            .iter()
            .filter(|c| c.kind == TableCellKind::Filler)
            .collect();
        assert_eq!(fillers.len(), 2);
        let d3 = fillers.iter().find(|c| c.top == 0 && c.left == 3).unwrap();
        assert_eq!(d3.classes, vec![TableClass::Spanner]);
        let b2 = fillers.iter().find(|c| c.top == 1 && c.left == 1).unwrap();
        assert_eq!(b2.classes, vec![TableClass::Spanner]);

        // d's own label absorbs the third gap (row 2, X's row) via the
        // stretch — no filler there.
        let d_label = header
            .iter()
            .find(|c| c.kind == TableCellKind::ColumnLabel && c.left == 3)
            .unwrap();
        assert_eq!((d_label.top, d_label.bottom), (2, 3));
    }

    #[test]
    fn compose_header_does_nothing_when_there_are_no_spanners() {
        let column_labels = vec![cell_at(TableCellKind::ColumnLabel, 0, 0, 0, 0)];

        let header = compose_header(layout_wide(Vec::new(), 1), layout(column_labels)).cells;

        assert_eq!((header[0].top, header[0].bottom), (0, 0));
    }

    fn cell_at(
        kind: TableCellKind,
        top: usize,
        bottom: usize,
        left: usize,
        right: usize,
    ) -> TableCell {
        TableCell::new(kind, top, bottom, left, right, String::new())
    }

    #[test]
    fn header_and_body_rows_partitions_and_excludes_the_caption_row() {
        let cells = vec![
            cell_at(TableCellKind::ColumnLabel, 0, 0, 0, 0),
            cell_at(TableCellKind::Body, 1, 1, 0, 0),
            cell_at(TableCellKind::Caption, 2, 2, 0, 0),
        ];
        let rows = vec![
            TableRow::header(),
            TableRow::body(),
            // The caption's own row: flagged, so excluded from both vecs.
            TableRow::caption(),
        ];
        let layout = TableLayout::new(vec![column("a", "a")], rows, cells);

        let (header_rows, body_rows) = layout.header_and_body_rows();

        assert_eq!(header_rows, [0]);
        assert_eq!(body_rows, [1]);
    }

    #[test]
    fn validate_rejects_a_header_row_below_a_body_row() {
        let cells = vec![
            cell_at(TableCellKind::Body, 0, 0, 0, 0),
            cell_at(TableCellKind::ColumnLabel, 1, 1, 0, 0),
        ];
        let rows = vec![TableRow::body(), TableRow::header()];
        let layout = TableLayout::new(vec![column("a", "a")], rows, cells);

        assert!(layout.validate().is_err());
    }

    #[test]
    fn slots_by_row_returns_empty_for_no_cells() {
        assert!(layout(vec![]).slots_by_row().is_empty());
    }

    #[test]
    fn slots_by_row_marks_a_rowspans_continuation_row_as_skip() {
        // Column 1 spans rows 0-1 — row 1's column 1 is a continuation, not
        // a gap. Columns 0 and 2 are filled at every row too, since every
        // grid position needs a real cell.
        let cells = vec![
            cell_at(TableCellKind::ColumnLabel, 0, 1, 1, 1),
            cell_at(TableCellKind::ColumnLabel, 0, 0, 0, 0),
            cell_at(TableCellKind::ColumnLabel, 0, 0, 2, 2),
            cell_at(TableCellKind::ColumnLabel, 1, 1, 0, 0),
            cell_at(TableCellKind::ColumnLabel, 1, 1, 2, 2),
        ];

        let layout = layout(cells);
        let slots = layout.slots_by_row();

        let row1 = &slots[&1];
        assert_eq!(row1.len(), 3);
        assert!(matches!(&row1[0], Slot::Cell(cell) if cell.left == 0));
        assert!(matches!(&row1[1], Slot::Skip));
        assert!(matches!(&row1[2], Slot::Cell(cell) if cell.left == 2));
    }

    #[test]
    fn slots_by_row_excludes_the_caption() {
        let cells = vec![
            cell_at(TableCellKind::Body, 0, 0, 0, 0),
            cell_at(TableCellKind::Caption, 1, 1, 0, 0),
        ];
        let layout = TableLayout::new(
            vec![column("a", "a")],
            vec![TableRow::body(), TableRow::caption()],
            cells,
        );

        let slots = layout.slots_by_row();

        assert_eq!(slots.len(), 1);
        assert!(slots.contains_key(&0));
    }

    #[test]
    #[should_panic(expected = "a resolved table's cells cover every grid position")]
    fn slots_by_row_panics_on_a_genuine_gap() {
        // execute is expected to have already filled this with a real
        // Filler cell — reaching a writer at all means a bug upstream.
        let cells = vec![cell_at(TableCellKind::Spanner, 0, 0, 0, 0)];

        layout_wide(cells, 2).slots_by_row();
    }

    #[test]
    fn validate_overlaps_accepts_a_disjoint_layout() {
        let cells = vec![
            cell_at(TableCellKind::ColumnLabel, 0, 0, 0, 0),
            cell_at(TableCellKind::ColumnLabel, 0, 0, 1, 1),
            cell_at(TableCellKind::Body, 1, 1, 0, 0),
            cell_at(TableCellKind::Body, 1, 1, 1, 1),
        ];

        assert!(layout(cells).validate().is_ok());
    }

    #[test]
    fn validate_overlaps_rejects_two_cells_at_the_same_position() {
        let cells = vec![
            cell_at(TableCellKind::Body, 0, 0, 0, 0),
            cell_at(TableCellKind::Body, 0, 0, 0, 0),
        ];

        let error = layout(cells).validate().unwrap_err();
        assert!(matches!(error, GgsqlError::ValidationError(msg)
            if msg.contains("row 0, column 0") && msg.contains("body cell and a body cell")));
    }

    #[test]
    fn validate_overlaps_rejects_a_spanning_cell_overlapping_a_later_one() {
        // A cell spanning columns 0..=1 on row 0 overlapping a second cell
        // that only touches column 1 on the same row — the shape a spanner
        // bug or a bad spanner declaration would produce, not something
        // disjoint labels/body can create on their own.
        let cells = vec![
            cell_at(TableCellKind::ColumnLabel, 0, 0, 0, 1),
            cell_at(TableCellKind::Spanner, 0, 0, 1, 1),
        ];

        let error = layout(cells).validate().unwrap_err();
        assert!(matches!(error, GgsqlError::ValidationError(msg)
            if msg.contains("column label cell and a spanner cell")));
    }
}
