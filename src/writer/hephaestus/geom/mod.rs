//! ggsql geom → hephaestus geom dispatch. Each module declares its channel
//! specs; [`build_into_plot`] picks the concrete hephaestus geom and builds it
//! through the shared wiring. Composite geoms (boxplot, violin) and the geoms
//! needing unit conversion (text, spatial) supply their own builder instead.

mod area;
mod boxplot;
mod densified;
mod hinge;
mod line;
mod point;
mod polygon;
mod rect;
mod segment;
mod spatial;
mod text;
mod violin;

use hephaestus::plot::{Plot as HPlot, PointGeom, RectGeom, SegmentGeom};

use super::wiring::{build_and_add, Ctx};
use crate::plot::layer::geom::GeomType;
use crate::plot::ParameterValue;
use crate::{GgsqlError, Layer, Result};

/// How a layer's vertices are connected, from its `interpolate` setting:
/// straight segments, or one of the renderer's three spline families
/// (approximating B-spline, interpolating S9, interpolating Catmull-Rom).
/// The line, band and polygon surfaces each have a spline counterpart geom
/// per family, which the geoms below dispatch to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    Linear,
    BSpline,
    S9,
    CatmullRom,
}

/// The layer's `interpolate` setting. Absent or unrecognised values fall
/// back to `linear` — validation has already constrained the vocabulary.
pub fn interpolation(layer: &Layer) -> Interpolation {
    match layer
        .parameters
        .get("interpolate")
        .and_then(ParameterValue::as_str)
    {
        Some("bspline") => Interpolation::BSpline,
        Some("s9") => Interpolation::S9,
        Some("catmull-rom") => Interpolation::CatmullRom,
        _ => Interpolation::Linear,
    }
}

/// Build the layer's geom into `plot`: set its channels, bind them to the scales
/// named in `ctx`, and record any legends on `ctx`.
pub fn build_into_plot(plot: &mut HPlot, ctx: &Ctx) -> Result<()> {
    // A layer ggsql expanded into projected vertices draws as a polyline or a
    // polygon rather than as its usual mark, whatever the geom (see `densified`).
    // Checked first, mirroring the Vega-Lite writer's renderers, so a densified
    // rule takes this path rather than the diagonal-abline one.
    if densified::applies(ctx.layer) {
        return densified::build(plot, ctx);
    }
    match ctx.layer.geom.geom_type() {
        GeomType::Point => build_and_add::<PointGeom>(plot, point::spec(ctx), ctx),
        GeomType::Line | GeomType::Path | GeomType::Smooth => line::build(plot, ctx),
        GeomType::Bar | GeomType::Histogram | GeomType::Tile => {
            build_and_add::<RectGeom>(plot, rect::spec(ctx), ctx)
        }
        GeomType::Area | GeomType::Ribbon | GeomType::Density => area::build(plot, ctx),
        GeomType::Polygon => polygon::build(plot, ctx),
        GeomType::Rule if segment::is_diagonal(ctx.layer) => segment::build_diagonal(plot, ctx),
        // A range's `hinge` caps are extra segments beside the interval itself.
        GeomType::Range => {
            build_and_add::<SegmentGeom>(plot, segment::spec(ctx), ctx)?;
            segment::build_hinges(plot, ctx)
        }
        GeomType::Segment | GeomType::Rule => {
            build_and_add::<SegmentGeom>(plot, segment::spec(ctx), ctx)
        }
        GeomType::Text => text::build(plot, ctx),
        GeomType::Spatial => spatial::build(plot, ctx),
        GeomType::Boxplot => boxplot::build(plot, ctx),
        GeomType::Violin => violin::build(plot, ctx),
        other => Err(GgsqlError::WriterError(format!(
            "the plot renderer does not support the '{other}' geom yet"
        ))),
    }
}

/// Geoms this writer can render (used by `validate`).
pub fn is_supported(geom: GeomType) -> bool {
    matches!(
        geom,
        GeomType::Point
            | GeomType::Line
            | GeomType::Path
            | GeomType::Smooth
            | GeomType::Bar
            | GeomType::Histogram
            | GeomType::Tile
            | GeomType::Area
            | GeomType::Ribbon
            | GeomType::Density
            | GeomType::Polygon
            | GeomType::Segment
            | GeomType::Range
            | GeomType::Rule
            | GeomType::Text
            | GeomType::Spatial
            | GeomType::Boxplot
            | GeomType::Violin
    )
}
