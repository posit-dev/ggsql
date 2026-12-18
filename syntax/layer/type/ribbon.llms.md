# Ribbon

> Layers are declared with the [`DRAW` clause](../../../syntax/clause/draw.llms.md). Read the documentation for this clause for a thorough description of how to use it.

The ribbon layer is used to display extrema over a sorted x-axis. It can be seen as an [area chart](../../../syntax/layer/type/area.llms.md) that is unanchored from zero.

## Aesthetics

The following aesthetics are recognised by the ribbon layer.

### Required

- Primary axis (e.g. `x`): Position along the primary axis
- Secondary axis min (e.g. `ymin`): Lower position along the secondary axis.
- Secondary axis max (e.g. `ymax`): Upper position along the secondary axis.

### Optional

- `stroke`: The colour of the contour lines.
- `fill`: The colour of the inner area.
- `colour`: Shorthand for setting `stroke` and `fill` simultaneously.
- `opacity`: The opacity of the colours.
- `linewidth`: The width of the contour lines.

## Settings

- `linecap`: The style of line endings, including the ends of dashes in dashed lines. One of `'butt'` (default), `'round'`, or `'square'`.
- `linejoin`: The style of corners where line segments meet. One of `'miter'`/`'mitre'` (default), `'round'`, or `'bevel'`.
- `interpolate`: How the points of the band’s edge curves are connected. One of `'linear'` (default, straight segments), `'bspline'` (an approximating B-spline), `'s9'`, or `'catmull-rom'` (splines passing through every point).
- `position`: Position adjustment. One of `'identity'` (default), `'stack'`, `'dodge'`, or `'jitter'`
- `aggregate` Aggregation functions to apply per group:
  - `null` apply no group aggregation (default).
  - A single string or an array of strings. See an overview of aggregation function in [the `DRAW` documentation](../../../syntax/clause/draw.llms.md#aggregate) and more information in the *Data transformation* section below.

## Data transformation

This layer supports aggregation through the `aggregate` setting. Within each group, defined by `PARTITION BY` and all discrete mappings, every numeric mapping is replaced in place by its aggregated value, producing one ribbon per group. Ribon is a range layer with two defaults: the first applies to the start point (`xmin`/`ymin`) and the second applies to the end point (`xmax`/`ymax`). Use a single default like `'mean'` to apply the same function to all values, or target individual aesthetics with `'<aes>:<func>'`. See [the `DRAW` documentation](../../../syntax/clause/draw.llms.md#aggregate) for the full setting shape.

## Orientation

Ribbon layers are sorted and connected along their primary axis. The orientation is deduced directly from the mapping, because the interval is mapped to the secondary axis. To create a vertical ribbon layer you map the independent variable to `y` instead of `x` and the interval to `xmin` and `xmax` (assuming a default Cartesian coordinate system).

## Examples

A ribbon plot with arbitrary values as minima/maxima

```ggsql
VISUALISE FROM ggsql:airquality
DRAW ribbon
  MAPPING Date AS x, Wind AS ymin, Temp AS ymax
```

[![](ribbon_files/figure-html/cell-2-output-1.svg)](ribbon_files/figure-html/cell-2-output-1.svg)

Ribbon plots are great for showing the range of some aggregation.

```ggsql
// Weekly aggregation of temperature
SELECT
  Week,
  MAX(Temp) AS MaxTemp,
  AVG(Temp) AS MeanTemp,
  MIN(Temp) AS MinTemp
FROM ggsql:airquality
GROUP BY Week

VISUALISE Week AS x
DRAW ribbon 
  MAPPING MinTemp AS ymin, MaxTemp AS ymax
  SETTING opacity => 0.5
DRAW line
  MAPPING MeanTemp AS y
```

[![](ribbon_files/figure-html/cell-3-output-1.svg)](ribbon_files/figure-html/cell-3-output-1.svg)

Use aggregation to calculate bounds on the fly. The two untargeted aggregation functions target the `ymin` and `ymax` aesthetics automatically.

```ggsql
VISUALISE Day AS x, Temp AS ymin, Temp AS ymax FROM ggsql:airquality
DRAW ribbon
  SETTING aggregate => ('min', 'max')
```

[![](ribbon_files/figure-html/cell-4-output-1.svg)](ribbon_files/figure-html/cell-4-output-1.svg)

Set `interpolate` to smooth the ribbon’s edge curves with a spline. Splines behave best on gently varying data, such as the monthly temperature ranges below.

```ggsql
SELECT
  Month,
  MIN(Temp) AS MinTemp,
  MAX(Temp) AS MaxTemp
FROM ggsql:airquality
GROUP BY Month

VISUALISE Month AS x
DRAW ribbon
  MAPPING MinTemp AS ymin, MaxTemp AS ymax
  SETTING interpolate => 's9'
```

[![](ribbon_files/figure-html/cell-5-output-1.svg)](ribbon_files/figure-html/cell-5-output-1.svg)
