//! Turning a resolved ggsql `TableLayout` into a live table in a composition.
//!
//! The table-side counterpart to [`compose`](super::compose): everything up to
//! the point where an output format matters. Each writer calls [`prepare`] and
//! then rasterises, renders or serialises the result, so the translation lives
//! here rather than in any one writer.
//!
//! ggsql's `TableLayout` and the renderer's `Table` share one model — a grid
//! of positioned, kind-tagged cells the producer arranges — so the translation
//! is nearly a rename. What this module actually owns:
//!
//! - **Body-row ordinals.** ggsql numbers grid rows; the renderer numbers
//!   *body* rows (for striping parity and pick items), and a ggsql facet
//!   interleaves group-heading rows among them. The ordinal map is computed
//!   here, once, over `layout.rows()`.
//! - **Kind disambiguation.** ggsql's `GroupHeading` kind covers both a
//!   full-width group label and a group-stub label; the renderer splits those
//!   (`RowGroup` vs `StubRowGroup`, which share the `row_group` theme layer
//!   but sit in different rule regions). The `StubRowGroup` class tells them
//!   apart and sets the per-cell top alignment a rowspanned label reads with.
//! - **The ggsql table theme** ([`ggsql_table_theme`]): the renderer's
//!   default gt look, with the chrome's markdown switched back off — table
//!   text is data, never parsed.

use hephaestus::composition::{grid, Composition, Element, Patch};
use hephaestus::layout::Extent;
use hephaestus::plot::theme::{HAlign, Theme};
use hephaestus::plot::{
    PlotComposition, Table as HTable, TableCell as HCell, TableCellAesthetic,
    TableCellKind as HKind,
};

use super::wiring;
use crate::plot::ParameterValue;
use crate::table::standardise_hjust;
use crate::{GgsqlError, Result, TableCell, TableCellKind, TableClass, TableLayout, TableRow};

/// The one patch a table-only composition has.
const PATCH_ID: &str = "table";

/// A canvas dimension or count above which the renderer's `u16` grid
/// coordinates overflow — rejected up front with a message rather than by
/// truncation.
const MAX_GRID: usize = u16::MAX as usize;

/// Validate `layout` and build its composition — the two steps every writer
/// runs before it does anything of its own, mirroring
/// [`compose::prepare`](super::compose::prepare).
///
/// The composition is a single patch holding the table, themed by
/// [`ggsql_table_theme`].
///
/// # Errors
///
/// Returns `GgsqlError` if the layout fails its own validation, if its grid
/// exceeds [`MAX_GRID`] in either dimension, or if the assembled composition
/// fails the renderer's validation.
pub fn prepare(layout: &TableLayout) -> Result<PlotComposition> {
    layout.validate()?;
    if layout.nrow() > MAX_GRID || layout.ncol() > MAX_GRID {
        return Err(GgsqlError::WriterError(format!(
            "a {}x{} table is too large to render: no dimension may exceed {MAX_GRID}",
            layout.nrow(),
            layout.ncol()
        )));
    }
    let composition = grid(1, 1, vec![Element::from(Patch::new(PATCH_ID))]);
    let table = build_table(&composition, layout);
    let view = PlotComposition::new(&composition)
        .theme(ggsql_table_theme())
        .with_table(table);
    let issues = view.validate();
    if !issues.is_empty() {
        return Err(GgsqlError::WriterError(format!(
            "the plot renderer could not lay this table out: {issues:?}"
        )));
    }
    Ok(view)
}

/// Which axes of a table render follow the table's natural size rather than
/// the configured canvas.
///
/// A plot stretches to its canvas, but a table has an intrinsic size, and an
/// axis the caller never sized is better fitted to the table than padded or
/// clipped by the default canvas. Each writer records what was asked for: an
/// explicit dimension — a `new(width, height, dpi)` constructor, or a
/// `width` / `height` writer option — pins its axis; anything not asked for
/// fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TableFit {
    /// Fit the canvas width to the table's natural width.
    pub width: bool,
    /// Fit the canvas height to the table's natural height.
    pub height: bool,
}

impl TableFit {
    /// Neither axis fits: the canvas is used exactly as configured, which is
    /// what an explicit `new(width, height, dpi)` asks for.
    pub(super) const CANVAS: Self = Self {
        width: false,
        height: false,
    };
}

/// Nothing asked, nothing pinned: a default-constructed writer fits both
/// axes.
impl Default for TableFit {
    fn default() -> Self {
        Self {
            width: true,
            height: true,
        }
    }
}

impl TableFit {
    /// The fit a set of writer options asks for: each axis fits unless its
    /// dimension was given.
    pub(super) fn from_options(options: &crate::writer::WriterOptions) -> Self {
        Self {
            width: options.get("width").is_none(),
            height: options.get("height").is_none(),
        }
    }
}

/// The canvas to actually render `view` on: the configured one, with each
/// fitted axis replaced by the table's natural size at the canvas's dpi.
///
/// The natural size is the table's intrinsic minimum — rendering at exactly
/// it clips nothing. A fitted axis rounds up to whole pixels and never goes
/// below one, so even an empty table leaves a renderable canvas. A `%`
/// column width resolves against the canvas and so floors at zero in the
/// natural width: give the canvas an explicit width when sizing columns in
/// `%`.
pub(super) fn fit_canvas(
    view: &PlotComposition,
    canvas: &super::canvas::Canvas,
    fit: TableFit,
) -> super::canvas::Canvas {
    if fit == TableFit::CANVAS {
        return *canvas;
    }
    let natural = view.natural_size(canvas.dims.dpi);
    let axis = |fitted: bool, natural: f64, configured: u32| {
        if fitted {
            natural.ceil().max(1.0) as u32
        } else {
            configured
        }
    };
    let mut canvas = *canvas;
    canvas.dims.width = axis(fit.width, natural.width, canvas.dims.width);
    canvas.dims.height = axis(fit.height, natural.height, canvas.dims.height);
    canvas
}

/// Translate the layout's cells, columns and rows into a renderer `Table`
/// bound to the composition's one patch.
fn build_table(composition: &Composition, layout: &TableLayout) -> HTable {
    let ordinals = body_ordinals(layout);

    let mut table = HTable::new(composition, PATCH_ID);
    for cell in layout.cells() {
        if let Some(hcell) = convert_cell(cell, &layout.rows()[cell.top], &ordinals) {
            table = table.cell(hcell);
        }
    }
    for (idx, column) in layout.columns().iter().enumerate() {
        if column.is_stub() || column.is_group_stub() {
            table = table.stub_column(idx);
        }
        if let Some(width) = column_extent(column) {
            table = table.column_width(idx, width);
        }
    }
    for (idx, row) in layout.rows().iter().enumerate() {
        if row.is_header {
            table = table.header_row(idx);
        }
        if row.is_caption {
            // The caption sits below the body, which is what a footer row is.
            table = table.footer_row(idx);
        }
    }
    // Row-group tags drive the renderer's group separator: one dense id
    // per distinct facet key, in encounter order. Only grouped rows are
    // tagged — the separator fires between two tags, never at a chrome
    // row's edge.
    let rows = layout.rows();
    let mut keys: Vec<&[usize]> = Vec::new();
    for (idx, row) in rows.iter().enumerate() {
        if row.group.is_empty() {
            continue;
        }
        let tag = keys
            .iter()
            .position(|key| *key == row.group.as_slice())
            .map(|tag| tag as u32)
            .unwrap_or_else(|| {
                keys.push(&row.group);
                (keys.len() - 1) as u32
            });
        table = table.row_group(idx, tag);
    }
    table
}

/// The renderer's body-row ordinal for each of the layout's grid rows.
/// Header and caption rows share their successor's ordinal (and never hold a
/// body cell, so it is never read); group-heading rows do the same, since a
/// `RowGroup` cell takes no ordinal.
fn body_ordinals(layout: &TableLayout) -> Vec<usize> {
    let mut ordinal = 0;
    let mut ordinals = vec![0; layout.nrow()];
    for (idx, row) in layout.rows().iter().enumerate() {
        ordinals[idx] = ordinal;
        if !row.is_header && !row.is_caption && !row.classes.contains(&TableClass::GroupHeadingRow)
        {
            ordinal += 1;
        }
    }
    ordinals
}

/// One ggsql cell as a renderer cell, or `None` for a `Filler` — it labels
/// and draws nothing, and the renderer needs no cell to hold a grid position,
/// so it goes unrepresented rather than arriving as an empty cell of some
/// other kind.
fn convert_cell(cell: &TableCell, table_row: &TableRow, ordinals: &[usize]) -> Option<HCell> {
    let row = ordinals[cell.top];
    let kind = match cell.kind {
        TableCellKind::Title => HKind::Title,
        TableCellKind::Subtitle => HKind::Subtitle,
        TableCellKind::Caption => HKind::Caption,
        TableCellKind::Spanner => HKind::Spanner,
        TableCellKind::ColumnLabel => HKind::ColumnLabel,
        TableCellKind::StubHead => HKind::StubHead,
        TableCellKind::Body => HKind::Body { row },
        TableCellKind::StubRowLabel => HKind::Stub { row },
        // ggsql's one kind covers two structures: a full-width group label is
        // a `RowGroup`, a group label rowspanned in a stub column a
        // `StubRowGroup` — styled the same, but a member of the stub's rule
        // region so the stub's verticals pass around it. The class, not the
        // kind, records which.
        TableCellKind::GroupHeading => {
            if cell.classes.contains(&TableClass::StubRowGroup) {
                HKind::StubRowGroup
            } else {
                HKind::RowGroup
            }
        }
        // Summary rows split by scope: a grand summary's rule region nests
        // one deeper than a group summary's, and the row's classes are what
        // records which this row is.
        TableCellKind::SummaryValue | TableCellKind::SummaryLabel => {
            if table_row.classes.contains(&TableClass::GrandSummary) {
                HKind::GrandSummary {
                    row: ordinals[cell.top],
                }
            } else {
                HKind::Summary {
                    row: ordinals[cell.top],
                }
            }
        }
        TableCellKind::Filler => return None,
    };
    let mut hcell = HCell::new(
        kind,
        cell.top as u16,
        cell.left as u16,
        cell.content.as_str(),
    )
    .span(cell.height() as u16, cell.width() as u16);
    if cell.classes.contains(&TableClass::StubRowGroup) {
        // A rowspanned group label reads from the first row of its group
        // (gt's `vertical-align: top`), unlike a plain stub label.
        hcell = hcell.fixed(TableCellAesthetic::Valign, "top");
    }
    if let Some(align) = cell.properties.get("hjust").and_then(standardise_hjust) {
        // The same bucketing the HTML writer's `hjust_class` uses, so the two
        // agree on where a numeric hjust lands.
        hcell = hcell.align(if align <= 0.25 {
            HAlign::Start
        } else if align >= 0.75 {
            HAlign::End
        } else {
            HAlign::Center
        });
    }
    Some(hcell)
}

/// A column's resolved `width` (`FORMAT` `SETTING`, e.g. `"240px"` or
/// `"20%"`) as a renderer column extent. `%` resolves against the panel's
/// width, as it does against the table's in HTML. `px` is a device pixel
/// here — unlike the HTML writer, where CSS fixes it to the 96-dpi
/// reference pixel — so an absolute width's physical size varies with the
/// render dpi and the two writers disagree on it.
fn column_extent(column: &crate::TableColumn) -> Option<Extent> {
    let Some(ParameterValue::String(width)) = column.properties.get("width") else {
        return None;
    };
    if let Some(px) = width.strip_suffix("px") {
        px.parse().ok().map(Extent::px)
    } else if let Some(percent) = width.strip_suffix('%') {
        percent
            .parse::<f64>()
            .ok()
            .map(|p| Extent::percent(p / 100.0))
    } else {
        None
    }
}

/// The gt look is the renderer's default table theme, so the only override
/// left is the chrome's markdown: table text is data — a cell holding `*x*`
/// means the literal characters — and must not inherit the root's
/// `markdown = true`. Built on the plot chrome's theme so a mixed figure
/// shares one root text.
pub fn ggsql_table_theme() -> Theme {
    let mut theme = wiring::ggsql_theme();
    theme.text.markdown = Some(false);
    theme
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_px_column_width_is_a_device_pixel() {
        // Unlike the HTML writer, where CSS fixes px to the 96-dpi reference
        // pixel — so an absolute width's physical size follows the render
        // dpi and the two writers disagree on it.
        let column = crate::TableColumn {
            name: "x".to_string(),
            label: "x".to_string(),
            properties: [(
                "width".to_string(),
                ParameterValue::String("150px".to_string()),
            )]
            .into_iter()
            .collect(),
            target: crate::ColumnSection::Body,
        };
        assert_eq!(column_extent(&column), Some(Extent::px(150.0)));
    }

    #[test]
    fn table_text_never_inherits_the_chromes_markdown() {
        // A cell holding `*x*` means the literal characters, so the theme
        // turns off the markdown the root chrome element opts into.
        let theme = ggsql_table_theme();
        assert_eq!(theme.text.markdown, Some(false));
    }
}
