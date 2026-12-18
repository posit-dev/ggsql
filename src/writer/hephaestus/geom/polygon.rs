//! `polygon` geom → hephaestus `PolygonGeom`. Rows are grouped into separate
//! closed polygons by the layer's partition columns. The `interpolate`
//! setting swaps the straight-edged outline for a closed spline.

use hephaestus::plot::{
    Plot as HPlot, PolygonBSplineGeom, PolygonCatmullRomGeom, PolygonGeom, PolygonS9Geom,
};
use zygos::color::rgb8;

use super::super::scales::RangeKind;
use super::super::wiring::{
    build_and_add, stroke_style_constants, Ctx, GeomSpec, LegendKind, MatDefault, MaterialSpec,
    PanelAxis, PositionSpec,
};
use super::{interpolation, Interpolation};
use crate::Result;

/// Draw the layer: a closed polygon per group, or a closed spline per group
/// when `interpolate` selects one of the spline families.
pub fn build(plot: &mut HPlot, ctx: &Ctx) -> Result<()> {
    let spec = spec(ctx);
    match interpolation(ctx.layer) {
        Interpolation::Linear => build_and_add::<PolygonGeom>(plot, spec, ctx),
        Interpolation::BSpline => build_and_add::<PolygonBSplineGeom>(plot, spec, ctx),
        Interpolation::S9 => build_and_add::<PolygonS9Geom>(plot, spec, ctx),
        Interpolation::CatmullRom => build_and_add::<PolygonCatmullRomGeom>(plot, spec, ctx),
    }
}

pub fn spec(ctx: &Ctx) -> GeomSpec {
    GeomSpec {
        positions: vec![
            PositionSpec::new("x", "pos1", PanelAxis::X),
            PositionSpec::new("y", "pos2", PanelAxis::Y),
        ],
        material: vec![
            MaterialSpec::new(
                "fill",
                "fill",
                RangeKind::Color,
                MatDefault::Color(rgb8(0, 0, 0)),
            ),
            MaterialSpec::new("stroke", "stroke", RangeKind::Color, MatDefault::None),
            MaterialSpec::new(
                "opacity",
                "fill_opacity",
                RangeKind::Number,
                MatDefault::Number(0.8),
            ),
            MaterialSpec::new(
                "linewidth",
                "linewidth",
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
        legend_key: LegendKind::Rect,
        grouped: true,
    }
}
