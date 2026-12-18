# Line

> Layers are declared with the [`DRAW` clause](../../../syntax/clause/draw.llms.md). Read the documentation for this clause for a thorough description of how to use it.

The line layer is used to create lineplots. Lineplots always connects records along the x-axis, in contrast to [path layers](../../../syntax/layer/type/path.llms.md) which use the order of data to connect records. Lines are divided due to their grouping, which is the combination of the discrete mapped aesthetics and the columns specified in the layers [`PARTITION BY`](../../../syntax/clause/draw.llms.md#partition-by).

## Aesthetics

The following aesthetics are recognised by the line layer.

### Required

- Primary axis (e.g. `x`): The value of the independent variable.
- Secondary axis (e.g. `y`): The value of the dependent variable.

### Optional

- `colour`/`stroke`: The colour of the line.
- `opacity`: The opacity of the line.
- `linewidth`: The width of the line. If `linewidth` varies within a group, `linetype` is incompatible.
- `linetype`: The type of line, i.e. the dashing pattern.

## Settings

- `linecap`: The style of line endings, including the ends of dashes in dashed lines. One of `'butt'` (default), `'round'`, or `'square'`.
- `linejoin`: The style of corners where line segments meet. One of `'miter'`/`'mitre'` (default), `'round'`, or `'bevel'`.
- `interpolate`: How the points of each line are connected. One of `'linear'` (default, straight segments), `'bspline'` (an approximating B-spline), `'s9'`, or `'catmull-rom'` (splines passing through every point).
- `position`: Position adjustment. One of `'identity'` (default), `'stack'`, `'dodge'`, or `'jitter'`
- `orientation`: The orientation of the layer, see the [Orientation section](#orientation). One of the following:
  - `'aligned'` to align the layer’s primary axis with the coordinate system’s first axis.
  - `'transposed'` to align the layer’s primary axis with the coordinate system’s second axis.
- `aggregate` Aggregation functions to apply per group:
  - `null` apply no group aggregation (default).
  - A single string or an array of strings. See an overview of aggregation function in [the `DRAW` documentation](../../../syntax/clause/draw.llms.md#aggregate) and more information in the *Data transformation* section below.

## Data transformation

This layer supports aggregation through the `aggregate` setting. Aggregation groups are defined by `PARTITION BY`, all discrete mappings, but also the primary axis. Within each group, every numeric mapping is replaced in place by its aggregated value. Use a default like `'mean'` or target individual aesthetics with `'<aes>:<func>'`. See [the `DRAW` documentation](../../../syntax/clause/draw.llms.md#aggregate) for the full setting shape.

Further, the line layer sorts the data along its primary axis before returning it.

If the line has a variable `stroke` or `opacity` aesthetic within groups, the line is broken into segments. Each segment gets the property of the preceding datapoint, so the last datapoint in a group does not transfer these properties.

## Orientation

Line plots are sorted and connected along their primary axis. Since the primary axis cannot be deduced from the mapping it must be specified using the `orientation` setting. If you wish to create a vertical line plot, you need to set `orientation => 'transposed'` to indicate that the primary layer axis follows the second axis of the coordinate system.

## Examples

Standard lineplot

```ggsql
VISUALISE FROM ggsql:airquality
DRAW line
  MAPPING Date AS x, Temp AS y
```

[![](line_files/figure-html/cell-2-output-1.svg)](line_files/figure-html/cell-2-output-1.svg)

Use `PARTITION BY` to create multiple lines

```ggsql
VISUALISE FROM ggsql:airquality
DRAW line
  MAPPING Day AS x, Temp AS y
  PARTITION BY Month
```

[![](line_files/figure-html/cell-3-output-1.svg)](line_files/figure-html/cell-3-output-1.svg)

or split them with a *discrete* aesthetic. We can make a continuous variable (`Month`) discrete by using an ordinal scale.

```ggsql
VISUALISE FROM ggsql:airquality
DRAW line
  MAPPING Day AS x, Temp AS y, Month AS stroke
  SCALE ordinal stroke
```

[![](line_files/figure-html/cell-4-output-1.svg)](line_files/figure-html/cell-4-output-1.svg)

When `stroke` or `opacity` varies, a gradient is created between the vertices of the line.

```ggsql
WITH data(x, y, z) AS (VALUES
  (1, 2, 1),
  (2, 5, 3),
  (3, 3, 5),
)
VISUALISE x, y FROM data
DRAW line
  MAPPING z AS stroke
SCALE stroke TO ('red', 'green', 'blue')
```

[![](line_files/figure-html/cell-5-output-1.svg)](line_files/figure-html/cell-5-output-1.svg)

The `linewidth` aesthetic can vary point to point.

```ggsql
WITH data(x, y, z) AS (VALUES
  (1, 2, 1),
  (2, 5, 3),
  (3, 3, 5),
)

VISUALISE x, y FROM data
DRAW line
  MAPPING z AS linewidth
SCALE linewidth TO (0, 30)
```

[![](line_files/figure-html/cell-6-output-1.svg)](line_files/figure-html/cell-6-output-1.svg)

Use aggregation to draw min and max lines from a set of observations on a single layer. Targeting `y` twice produces one summary row per function within the same group. A synthetic `aggregate` column tags each row with the different function names, that you can remap to colour the lines distinctly:

```ggsql
VISUALISE Day AS x, Temp AS y FROM ggsql:airquality
DRAW line
  REMAPPING aggregate AS stroke
  SETTING aggregate => ('y:min', 'y:max')
DRAW point
```

[![](line_files/figure-html/cell-7-output-1.svg)](line_files/figure-html/cell-7-output-1.svg)

Set `interpolate` to connect the points with a spline instead of straight segments. Smooth lines work well for bump charts, where the exact values matter less than how the rankings flow over time.

```ggsql
WITH data(week, product, sold) AS (VALUES
  (1, 'Alpha', 12), (1, 'Beta', 20), (1, 'Gamma', 8),
  (2, 'Alpha', 15), (2, 'Beta', 14), (2, 'Gamma', 12),
  (3, 'Alpha', 10), (3, 'Beta', 16), (3, 'Gamma', 18),
  (4, 'Alpha', 22), (4, 'Beta', 12), (4, 'Gamma', 14)
)
SELECT
  week,
  product,
  RANK() OVER (PARTITION BY week ORDER BY sold DESC) AS rank
FROM data

VISUALISE week AS x, rank AS y, product AS colour
DRAW line
  SETTING interpolate => 'catmull-rom'
DRAW point
```

[![](line_files/figure-html/cell-8-output-1.svg)](line_files/figure-html/cell-8-output-1.svg)
