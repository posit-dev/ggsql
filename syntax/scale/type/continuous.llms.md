# Continuous

> Scales are declared with the [`SCALE` clause](../../../syntax/clause/scale.llms.md). Read the documentation for this clause for a thorough description of its syntax.

The continuous scale type maps various continuous data types into a continuous output domain. The most common of these are basic numbers, but also dates in various forms are considered continuous.

## Input range

The input range for continuous scales are defined by their minimum and maximum values. These can be given explicitly or deduced from the mapped data. If `FROM` is omitted then the range of the mapped data is used. If provided as an array of length 2 then the first element will set the minimum and the second element will set the maximum. If either of these elements are `null` then that part of the range will be deduced from the data. As an example `SCALE x FROM (0, null)` will set the minimum part of the range to 0 and the maximum part to the maximal value of the mapped data.

Position aesthetics (`x` and `y`) will have their range expanded based on the `expand` setting. If values in the mapped data falls outside of the input domain the values will be changed based on the `oob` setting.

The input range is converted to the type defined by the transformation. This means that a time range can both be given as a `%H:%M:%S` string or as a numeric giving the number of nanoseconds since midnight.

### Examples

#### Explicit setting the full range

```ggsql
VISUALISE bill_len AS x, bill_dep AS y FROM ggsql:penguins
DRAW point
SCALE x FROM (40, 50)
```

[![](continuous_files/figure-html/cell-2-output-1.svg)](continuous_files/figure-html/cell-2-output-1.svg)

#### Allow one end of the range to be imputed

```ggsql
VISUALISE bill_len AS x, bill_dep AS y FROM ggsql:penguins
DRAW point
SCALE x FROM (0, null)
```

[![](continuous_files/figure-html/cell-3-output-1.svg)](continuous_files/figure-html/cell-3-output-1.svg)

## Output range

The output range can either be given as an array of values or a named palette. For continuous scales the only palettes of relevance are [those for color](../../../syntax/scale/aesthetic/1_color.llms.md#continuous-palettes). Values will, after transformation, be mapped onto the range by interpolating between the provided values. For colors the interpolation will happen in oklab space. Colors can be specified either as hex values, CSS color name or a valid CSS color function (e.g. `hsl(300, 76%, 72%)`)

All aesthetics have a default output range so it is never required to provide one unless you want to change from the default. The defaults are as follows:

- `x`/`y`: Ignored (values used directly)
- `stroke`/`fill`: The `sequential` palette
- `size`/`linewidth`: `(1, 6)` (points)
- `opacity`: `(0.1, 1.0)` (0 being fully transparent and 1 being fully opaque)

The remaining aesthetics don’t have a meaningful continuous output domain and don’t work with continuous scales. Consider using a [binned scale](../../../syntax/scale/type/binned.llms.md) for these if necessary.

### Examples

#### Choose a different palette

```ggsql
VISUALISE bill_len AS x, bill_dep AS y, body_mass AS color FROM ggsql:penguins
DRAW point
SCALE color TO batlow
```

[![](continuous_files/figure-html/cell-4-output-1.svg)](continuous_files/figure-html/cell-4-output-1.svg)

#### Define a palette manually

```ggsql
VISUALISE bill_len AS x, bill_dep AS y, body_mass AS color FROM ggsql:penguins
DRAW point
SCALE color TO ('black', 'red', 'white')
```

[![](continuous_files/figure-html/cell-5-output-1.svg)](continuous_files/figure-html/cell-5-output-1.svg)

## Transformation

The transformation of the scale both defines how the input data is parsed as well as any mathematical transformation applied before it is mapped to the output range. The default transformation is deduced from a combination of the mapped data and the aesthetic the scale is applied to.

- `linear`: The default transformation unless stated otherwise. Creates a linear mapping between the input and output range.
- `log`/`log2`/`ln`: Creates a mapping between the logarithm of the input to the output range.
- `exp10`/`exp2`/`exp`: Inverse of the log transformations
- `sqrt`: Creates a mapping between the square root of the input to the output range.
- `square`: Inverse of `sqrt` transformation
- `asinh`: Creates a mapping between the inverse hyperbolic sine of the input to the output range. This approaches the natural logarithm but is well defined for negative values as well, which can make it a good choice for transforming values that exhibit logarithmic growth but span positive and negative values.
- `pseudo_log`/`pseudo_log2`/`pseudo_ln`: A slightly different transformation that exhibits the same characteristics as `asinh` but where it is possible to choose the base of the logarithm it should approach.
- `integer`: Like `linear` but will convert input to integer by removing the decimal part.
- `date`: Default when mapping a DATE column. Like `linear` but will cast input to date if not already (for strings this assumes the date is formatted as YYYY-MM-DD, for numbers it will be the number of days since 1970-01-01).
- `datetime`: Default when mapping a DATETIME column. Like `linear` but will cast input to datetime if not already (for strings a range of different permutations of the YYYY-MM-DDTHH:MM:SS.fTZ is tried, for number it will be the number of microseconds since 1970-01-01T00:00:00).
- `time`: Default when mapping a TIME column. Like `linear` but will cast input to time if not already (for strings it assumes the time is formatted as HH:MM:SS.f with both the fractional and second part optional, for number it will be the number of nanoseconds since start of measurement).

### Breaks

If not provided explicitly by the user the breaks for the scales will be calculated for you. The transformation will be responsible for the algorithm used to find good break values. It will use the breaks setting and the pretty setting and make a best effort at honouring this.

- `linear`:
  - `pretty => true`: Will use Wilkinsons Extended algorithm to attempt to find nice breaks in the given interval close to the number of breaks requested
  - `pretty => false`: Will produce the requested number of evenly spaced breaks within the scale range
- `log`/`log2`/`ln`: Uses the 1-2-5 pattern on every power of the base (e.g. 1, 2, 5, 10, 20, 50 for log10), adding 3 and 7 on narrow ranges when many breaks are requested and keeping only the powers on very wide ranges, where powers are skipped to stay near the requested number of breaks. Multipliers above the base are dropped, so `log2` breaks are powers of 2. The `pretty` setting has no effect
- `exp10`/`exp2`/`exp`: Like `linear`, on the exponents
- `sqrt`: Like `linear` but the range is first converted to sqrt space and the breaks are then converted back
- `square`: Like `linear`
- `asinh`/`pseudo_log`/`pseudo_log2`/`pseudo_ln`: Like `log` (in base 10 for `asinh`, in their own base for the others) but includes zero and negates the breaks for the negative part
- `integer`: Like `linear` except disallowing breaks at fractional parts
- `date`/`datetime`/`time`:
  - `breaks => <interval>`: If breaks are given as an interval (e.g. `week`, `30 seconds` or `5 years`) then the breaks will get that spacing aligned to a calendar grid of that size (Jan 1 for years, Mondays for weeks, and e.g. January/April/July/October for `3 months` or years divisible by 5 for `5 years`). This ignores the `pretty` setting
  - `pretty => true`: An appropriate interval is chosen that approximates the requested number of breaks and then used as above
  - `pretty => false`: Linear spacing in integer space as close to the requested number of breaks

### Minor breaks

Minor breaks are the unlabelled sub-divisions between two breaks — drawn as shorter ticks and fainter gridlines. They carry no labels, so unlike `breaks` they are never affected by `LABEL` or a label template.

Where `breaks => 5` asks for about five breaks across the whole scale, `minor_breaks => 3` asks for three minor breaks *inside each interval between two breaks*.

If not given, the transformation picks the count:

- `linear`/`integer`/`sqrt`/`square`/`exp10`/`exp2`/`exp`: one minor break per interval, i.e. at the midpoint
- `log`/`log2`/`ln`/`asinh`/`pseudo_log`/`pseudo_log2`/`pseudo_ln`: the whole-number multiples between powers of the base, giving the familiar 2-9 pattern for base 10 (and the geometric midpoint for base 2)
- `date`/`datetime`/`time`: when the breaks step by a calendar interval (chosen automatically or given as an interval), the next calendar unit down — quarters under years, months under quarters, weeks under months, days under weeks, and so on — while a multiple of a unit divides within it (months under `2 months`). Otherwise three per interval

Automatically derived minor breaks are always placed relative to the breaks, so changing `breaks` moves them too. Set them explicitly to break that link:

- `minor_breaks => <number>`: that many evenly spaced minor breaks inside every interval. `0` removes them entirely. The log-family transforms keep their whole-number multiples for any other number
- `minor_breaks => (…)`: an array of exact positions. Values outside the scale range are dropped
- `minor_breaks => <interval>`: for `date`/`datetime`/`time` only, an interval (e.g. `week` or `6 hours`) aligned at the interval boundary, exactly as `breaks` treats an interval

> **NOTE:**
>
> Minor breaks are only drawn by writers that support them. The Vega-Lite writer has no concept of a minor break and ignores the setting; every other writer draws them.

### The size aesthetic

The size aesthetic requires special attention. To the user, size is given as radius in points (1/72 inch), but internally the provided values are converted to area, and the scale operates on area transformed values. This means that while you provide the output range in radius, the scaling is proportional to the area, even when using the default linear transformation. While this seems somewhat complicated we have chosen this approach to satisfy two opposing needs:

1.  Humans are better at understanding a size when provided as radius/diameter
2.  When making comparison between shape sizes we should compare area

If you wish to scale by the radius (not advised) you should do so using the `square` transformation (`SCALE size VIA square`)

### Examples

#### Automatic use of date transformation for x axis

```ggsql
VISUALISE Date AS x, Temp AS y FROM ggsql:airquality
DRAW line
```

[![](continuous_files/figure-html/cell-6-output-1.svg)](continuous_files/figure-html/cell-6-output-1.svg)

#### Applying a log transformation to the y axis

```ggsql
VISUALISE Date AS x, Temp AS y FROM ggsql:airquality
DRAW line
SCALE y VIA log
```

[![](continuous_files/figure-html/cell-7-output-1.svg)](continuous_files/figure-html/cell-7-output-1.svg)

#### Setting breaks to exactly dividing the input range

```ggsql
VISUALISE Date AS x, Temp AS y FROM ggsql:airquality
DRAW line
SCALE y
  SETTING breaks => 5, pretty => false
```

[![](continuous_files/figure-html/cell-8-output-1.svg)](continuous_files/figure-html/cell-8-output-1.svg)

#### Using an interval size for temporal breaks

```ggsql
VISUALISE Date AS x, Temp AS y FROM ggsql:airquality
DRAW line
SCALE x
  SETTING breaks => '2 months'
```

[![](continuous_files/figure-html/cell-9-output-1.svg)](continuous_files/figure-html/cell-9-output-1.svg)

## Settings

The following settings are recognised by continuous scales:

- `expand` (only for `x`/`y`): Either a scalar number or 2-element array of numbers (values must be \>= 0). Sets the expansion of the scale to either side of the range. If a scalar it gives the multiplicative expansion. If an array the first element is a multiplication factor and the second element is an additive constant. Defaults to `0.05` (5 %). Expansion is only applied to values that are not explicitly given by the user, i.e. if setting the range as `SCALE x FROM (0, null)` expansion will only be applied to the upper range. Expansion is applied in the transformed space of the scale, so on a transformed scale both parts are measured in transformed units: on a `log` scale a factor of `0.05` pads by 5 % of the visible decades and an additive `1` pads by one decade.
- `oob`: How should values outside of the scale input range be treated. One of `'keep'` (keep the values as-is), `'censor'` (set to `null`), or `'squish'` (set to the nearest values within the range). Default for `x`/`y` is `'keep'`, for the remaining it is `'censor'`.
- `breaks`: Either a scalar (whole number \>= 1) as described in [the section on breaks](#breaks), or an array of values to place breaks at. Defaults to `5`.
- `minor_breaks`: Placement of the minor breaks that fall between the breaks, as described in [the section on minor breaks](#minor-breaks). Either a scalar (whole number \>= 0) giving the number of minor breaks *per interval between two breaks*, an array of values to place them at, or (for temporal transformations) an interval. Use `minor_breaks => 0` to remove them. Defaults to a value chosen by the transformation.
- `pretty`: A boolean indicating which algorithm to use for automatic calculation of breaks as described in [the section on breaks](#breaks). Defaults to `true`.
- `reverse`: A boolean indicating whether the scale direction should be reversed. Defaults to `false`.
- `missing` (not available for `x`/`y`): The output value missing (`null`) data should be mapped to, in the same terms as the scale’s output range — e.g. `missing => 'gray'` on a colour scale. Unset by default, which leaves missing values unmapped.

### Examples

#### Change expansion of x axis to add a fixed value

```ggsql
VISUALISE bill_len AS x, bill_dep AS y FROM ggsql:penguins
DRAW point
SCALE x
  SETTING expand => (0.0, 10)
```

[![](continuous_files/figure-html/cell-10-output-1.svg)](continuous_files/figure-html/cell-10-output-1.svg)

#### Squish all y values to show them in the margin of the plot

```ggsql
VISUALISE bill_len AS x, bill_dep AS y FROM ggsql:penguins
DRAW point
SCALE y FROM (15, 20)
  SETTING oob => 'squish'
```

[![](continuous_files/figure-html/cell-11-output-1.svg)](continuous_files/figure-html/cell-11-output-1.svg)

#### Set breaks explicitly

```ggsql
VISUALISE bill_len AS x, bill_dep AS y FROM ggsql:penguins
DRAW point
SCALE x
  SETTING breaks => (37, 42, 55)
```

[![](continuous_files/figure-html/cell-12-output-1.svg)](continuous_files/figure-html/cell-12-output-1.svg)

#### Reverse the x axis

```ggsql
VISUALISE bill_len AS x, bill_dep AS y FROM ggsql:penguins
DRAW point
SCALE x
  SETTING reverse => true
```

[![](continuous_files/figure-html/cell-13-output-1.svg)](continuous_files/figure-html/cell-13-output-1.svg)

## Renaming

Breaks are generally named by their value. However, you may wish to rename one, several, or all of these. The `LABEL` subclause allows you to do that both by directly renaming a specific break or by providing a formatting function.

### Direct renaming

When you provide a break value on the left and a break exists at that value then it will take on the label specified on the right. For example adding `LABEL 0 => 'Nil'` will ensure that if there is a break at 0 it will appear as “Nil” on the legend/axis

### Label formatting

Besides direct renaming you can also provide a formatting string if you want the same to happen to all labels, e.g. add a prefix or suffix. The syntax for this is `LABEL * => '... {} ...'`. The current label will be inserted into the `{}` to produce the new label. Besides simply inserting the break value into the string, we can also provide a formatter. Of special interest to continuous scales are the `:time` and `:num` formatters which lets you control how temporal and numeric values are presented. You can read more about these formatters in [the break formatting section of the `SCALE` documentation](../../../syntax/clause/scale.llms.md#break-formatting)

You can combine formatting with direct renaming in which case the direct renaming has priority over the formatting.

### Examples

#### Renaming a single value

```ggsql
VISUALISE bill_len AS x, bill_dep AS y FROM ggsql:penguins
DRAW point
SCALE x
  LABEL 50 => 'Fifty'
```

[![](continuous_files/figure-html/cell-14-output-1.svg)](continuous_files/figure-html/cell-14-output-1.svg)

#### Adding suffix to break labels

```ggsql
VISUALISE bill_len AS x, bill_dep AS y FROM ggsql:penguins
DRAW point
SCALE x
  LABEL * => '{} mm'
```

[![](continuous_files/figure-html/cell-15-output-1.svg)](continuous_files/figure-html/cell-15-output-1.svg)

#### Using a formatter to control temporal formats

```ggsql
VISUALISE Date AS x, Temp AS y FROM ggsql:airquality
DRAW line
SCALE x
  LABEL * => '{:time %B}'
```

[![](continuous_files/figure-html/cell-16-output-1.svg)](continuous_files/figure-html/cell-16-output-1.svg)

#### Using a formatter to control number formats

```ggsql
VISUALISE bill_len AS x, bill_dep AS y FROM ggsql:penguins
DRAW point
SCALE x
  LABEL * => '{:num %.3e}'
```

[![](continuous_files/figure-html/cell-17-output-1.svg)](continuous_files/figure-html/cell-17-output-1.svg)
