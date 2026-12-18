//! `line`, `path`, and `smooth` geoms → hephaestus `LineGeom`.
//!
//! Rows are grouped into separate polylines by the layer's partition columns;
//! within a group hephaestus connects rows in source order (ggsql pre-orders
//! line by pos1, path keeps raw order, smooth emits the fitted curve). The
//! `interpolate` setting swaps the polyline for one of the spline curve geoms.

use hephaestus::plot::{BSplineGeom, CatmullRomGeom, LineGeom, Plot as HPlot, S9Geom};
use zygos::color::rgb8;

use super::super::scales::RangeKind;
use super::super::wiring::{
    build_and_add, stroke_style_constants, Ctx, GeomSpec, LegendKind, MatDefault, MaterialSpec,
    PanelAxis, PositionSpec,
};
use super::{interpolation, Interpolation};
use crate::plot::layer::geom::GeomType;
use crate::Result;

/// Draw the layer: a polyline per group, or a spline curve per group when
/// `interpolate` selects one of the spline families.
pub fn build(plot: &mut HPlot, ctx: &Ctx) -> Result<()> {
    let spec = spec(ctx);
    match interpolation(ctx.layer) {
        Interpolation::Linear => build_and_add::<LineGeom>(plot, spec, ctx),
        Interpolation::BSpline => build_and_add::<BSplineGeom>(plot, spec, ctx),
        Interpolation::S9 => build_and_add::<S9Geom>(plot, spec, ctx),
        Interpolation::CatmullRom => build_and_add::<CatmullRomGeom>(plot, spec, ctx),
    }
}

pub fn spec(ctx: &Ctx) -> GeomSpec {
    // ggsql defaults: line is black @ 1.5pt; smooth is blue (#3366FF) @ 2pt.
    let (stroke, linewidth) = if ctx.layer.geom.geom_type() == GeomType::Smooth {
        (rgb8(51, 102, 255), 2.0)
    } else {
        (rgb8(0, 0, 0), 1.5)
    };
    GeomSpec {
        positions: vec![
            PositionSpec::new("x", "pos1", PanelAxis::X),
            PositionSpec::new("y", "pos2", PanelAxis::Y),
        ],
        material: vec![
            MaterialSpec::new(
                "stroke",
                "stroke",
                RangeKind::Color,
                MatDefault::Color(stroke),
            ),
            MaterialSpec::new(
                "linewidth",
                "linewidth",
                RangeKind::Number,
                MatDefault::Number(linewidth),
            ),
            MaterialSpec::new(
                "opacity",
                "stroke_opacity",
                RangeKind::Number,
                MatDefault::None,
            ),
            MaterialSpec::new(
                "linetype",
                "linetype",
                RangeKind::Linetype,
                MatDefault::None,
            ),
        ],
        raw_strings: &[],
        constants: stroke_style_constants(ctx.layer),
        raw_numbers: vec![],
        data_channels: vec![],
        legend_key: LegendKind::Line,
        grouped: true,
    }
}
