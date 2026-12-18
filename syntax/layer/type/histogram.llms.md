# Histogram

> Layers are declared with the [`DRAW` clause](../../../syntax/clause/draw.llms.md). Read the documentation for this clause for a thorough description of how to use it.

Visualise the distribution of a single continuous variable by dividing the primary axis into bins and counting the number of observations in each bin. If providing a weight then a weighted histogram is calculated instead.

## Aesthetics

The following aesthetics are recognised by the histogram layer.

### Required

- Primary axis (e.g. `x`): The continuous variable to bin

### Optional

- `colour`: The default colour of each bar
- `stroke`: The colour of the stroke around each bar. Overrides `colour`
- `fill`: The fill colour of each bar. Overrides `colour`
- `opacity`: The opacity of the bar fill
- `linewidth`: The width of the stroke
- `linetype`: The type of stroke, i.e. the dashing pattern

## Settings

- `linecap`: The style of line endings, including the ends of dashes in dashed lines. One of `'butt'` (default), `'round'`, or `'square'`.
- `linejoin`: The style of corners where line segments meet. One of `'miter'`/`'mitre'` (default), `'round'`, or `'bevel'`.
- `position`: Position adjustment. One of `'identity'`, `'stack'` (default), `'dodge'`, or `'jitter'`
- `bins`: The number of bins to calculate. Whole number \>= 1. Defaults to `30`
- `binwidth`: The width of each bin (must be \> 0). If provided it will override the binwidth calculated from `bins`
- `closed`: Either `'left'` or `'right'` (default). Determines whether the bin intervals are closed to the left or right side

## Data transformation

The histogram layer will bin the records in each group and count them. By default it will map the count to the secondary axis.

### Properties

- `weight`: If mapped, the sum of the weights within each bin is calculated instead of the count in each bin

### Calculated statistics

- `count`: The count or, if `weight` have been mapped, sum of weights in each bin.
- `fraction`: The groupwise fraction, i.e. the `count` divided by the sum of `count` among all bins within each group
- `density`: The groupwise density, i.e. the `fraction` divided by the binwidth. The total area of a single histogram adds up to 1, so it aligns with the [density](../../../syntax/layer/type/density.llms.md) layer’s `density` variable

### Default remappings

- `count AS <secondary axis>`: By default the histogram will show count as the height of the bars

## Orientation

The histogram has its primary axis along the binned variable. The orientation is deduced directly from the mapping. To create a horizontal histogram, you map the variable to `y` instead of `x` (assuming a default Cartesian coordinate system).

## Examples

Show the number of each species in the data

```ggsql
VISUALISE FROM ggsql:penguins
DRAW histogram
  MAPPING body_mass AS x
```

[![](histogram_files/figure-html/cell-2-output-1.svg)](histogram_files/figure-html/cell-2-output-1.svg)

Split the histogram in two by mapping sex to fill

```ggsql
VISUALISE FROM ggsql:penguins
DRAW histogram
  MAPPING body_mass AS x, sex AS fill
```

[![](histogram_files/figure-html/cell-3-output-1.svg)](histogram_files/figure-html/cell-3-output-1.svg)

The default is to stack multiple histograms. To compare them from a baseline of 0 set position to identity

```ggsql
VISUALISE FROM ggsql:penguins
DRAW histogram
  MAPPING body_mass AS x, sex AS fill
  SETTING position => 'identity'
```

[![](histogram_files/figure-html/cell-4-output-1.svg)](histogram_files/figure-html/cell-4-output-1.svg)

Make the two histograms the same scale by remapping to fraction

```ggsql
VISUALISE FROM ggsql:penguins
DRAW histogram
  MAPPING body_mass AS x, sex AS fill
  REMAPPING fraction AS y
```

[![](histogram_files/figure-html/cell-5-output-1.svg)](histogram_files/figure-html/cell-5-output-1.svg)

Specify an exact binwidth if needed

```ggsql
VISUALISE FROM ggsql:penguins
DRAW histogram
  MAPPING body_mass AS x
  SETTING binwidth => 100
```

[![](histogram_files/figure-html/cell-6-output-1.svg)](histogram_files/figure-html/cell-6-output-1.svg)

Create a histogram along the y axis by changing the mapping

```ggsql
VISUALISE FROM ggsql:penguins
DRAW histogram
  MAPPING body_mass AS y
```

[![](histogram_files/figure-html/cell-7-output-1.svg)](histogram_files/figure-html/cell-7-output-1.svg)
