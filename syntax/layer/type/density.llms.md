# Density

> Layers are declared with the [`DRAW` clause](../../../syntax/clause/draw.llms.md). Read the documentation for this clause for a thorough description of how to use it.

Visualise the distribution of a single continuous variable by computing a kernel density estimate. It has a similar interpretation as a histogram but smoothing out observations rather than binning them.

## Aesthetics

The following aesthetics are recognised by the density layer.

### Required

- Primary axis (e.g. `x`): The continuous variable for which to estimate density.

### Optional

- `stroke`: The colour of the contour lines.
- `fill`: The colour of the inner area.
- `colour`: Shorthand for setting `stroke` and `fill` simultaneously.
- `opacity`: The opacity of the colours.
- `linewidth`: The width of the contour lines.
- `linetype` The dash pattern of the contour line.

## Settings

- `linecap`: The style of line endings, including the ends of dashes in dashed lines. One of `'butt'` (default), `'round'`, or `'square'`.
- `linejoin`: The style of corners where line segments meet. One of `'miter'`/`'mitre'` (default), `'round'`, or `'bevel'`.
- `position`: Position adjustment. One of `'identity'` (default), `'stack'`, `'dodge'`, or `'jitter'`
- `bandwidth`: Smoothing bandwidth (must be \> 0). If absent (default), the bandwidth will be computed using Silverman’s rule of thumb.
- `adjust`: Multiplier for the `bandwidth` setting (must be \> 0). Defaults to 1.
- `kernel`: Determines the smoothing kernel shape. Can be one of the following:
  - `'gaussian'` (default)
  - `'epanechnikov'`
  - `'triangular'`
  - `'rectangular'` or `'uniform'`
  - `'biweight'` or `'quartic'`
  - `'cosine'`

## Data transformation

The density layer will compute a 1-dimensional grid using the range of the data. The distances between the grid locations and observations are computed ($x - x_i$) and serve as input for a kernel function. The contributions of each observation is then averaged across the grid.

$$\frac{1}{(\sum_{i=1}^{n}w_i)h}\sum_{i=1}^{n}w_iK \left(\frac{x - x_i}{h}\right)$$

Where:

- $K$ is the kernel function
- $h$ is the bandwidth
- $w_i$ is the weight of observation $i$

By default $w_i = 1$, so the procedure simplifies thus:

$$\frac{1}{nh}\sum_{i=1}^{n}K \left(\frac{x - x_i}{h}\right)$$

### Properties

- `weight`: If mapped, it sets the relative contribution of an observation $w_i$ to the density estimate.

### Calculated statistics

- `density`: The estimated probability density per point on the grid. The total area of a single density curve adds up to 1.
- `intensity`: Also termed ‘probability intensity estimation’, it is the precursor of the `density` variable. Specifically it is the same as the density without normalisation, i.e. it omits the $\frac{1}{nh}$ part of the computation. You can use `REMAPPING intensity AS y` if you want to reflect differences in group sizes.

### Default remappings

- `density AS <secondary axis>`: By default the density layer will display the computed density along the secondary axis.

## Orientation

The density has its primary axis along the variable for which density is computed. The orientation can be deduced from the mapping. To create a horizontal density plot, map the variable to `y` instead of `x` (assuming a default Cartesian coordinate system).

## Examples

A typical KDE computation with different groups:

```ggsql
VISUALISE bill_dep AS x, species AS colour FROM ggsql:penguins
DRAW density
```

[![](density_files/figure-html/cell-2-output-1.svg)](density_files/figure-html/cell-2-output-1.svg)

Changing the relative bandwidth through the `adjust` setting.

```ggsql
VISUALISE bill_dep AS x, species AS colour FROM ggsql:penguins
DRAW density 
  SETTING adjust => 0.1
```

[![](density_files/figure-html/cell-3-output-1.svg)](density_files/figure-html/cell-3-output-1.svg)

Stacking the different groups instead of overlaying them.

```ggsql
VISUALISE bill_dep AS x, species AS colour FROM ggsql:penguins
DRAW density 
  SETTING position => 'stack'
```

[![](density_files/figure-html/cell-4-output-1.svg)](density_files/figure-html/cell-4-output-1.svg)

Using weighted estimates by mapping a column to the optional weight aesthetic. Note that the difference in output is subtle.

```ggsql
VISUALISE bill_dep AS x, species AS colour FROM ggsql:penguins
DRAW density 
  MAPPING body_mass AS weight
```

[![](density_files/figure-html/cell-5-output-1.svg)](density_files/figure-html/cell-5-output-1.svg)

If you want to compare a histogram and a density layer, you can remap the histogram to its `density` computed variable so that both layers share the same scale.

```ggsql
VISUALISE bill_len AS x FROM ggsql:penguins
DRAW histogram 
  REMAPPING density AS y
  SETTING opacity => 0.5
DRAW density
  SETTING opacity => 0.5
```

[![](density_files/figure-html/cell-6-output-1.svg)](density_files/figure-html/cell-6-output-1.svg)

Using the intensity rather than the density also portrays differences in group sizes better. Note the relative height of the groups.

```ggsql
VISUALISE bill_dep AS x, species AS colour FROM ggsql:penguins
DRAW density 
  REMAPPING intensity AS y
```

[![](density_files/figure-html/cell-7-output-1.svg)](density_files/figure-html/cell-7-output-1.svg)
