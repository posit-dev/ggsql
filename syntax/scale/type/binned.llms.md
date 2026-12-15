# Binned

> Scales are declared with the [`SCALE` clause](../../../syntax/clause/scale.llms.md). Read the documentation for this clause for a thorough description of its syntax.

The binned scale type maps continuous data types into a discrete output domain. It can either be used to bin continuous data for layers that needs a discrete scale, e.g. the [bar layer](../../../syntax/layer/type/bar.llms.md), or to discretize a continuous output range to make clearer visual separation between the groups. Lastly, while generally not advised, it can also be used to map continuous data to an aesthetic that is otherwise only meaningful for discrete data (e.g. `shape`).

The binned scale is never chosen automatically so it must be selected explicitly if needed using `SCALE BINNED ...`

## Input range

The input range for binned scales are defined by their minimum and maximum values. These can be given explicitly or deduced from the mapped data. If `FROM` is omitted then the range will be given as the minimum and maximum break values, whether provided directly or calculated. If provided as an array of length 2 then the first element will set the minimum and the second element will set the maximum. If either of these elements are `null` then that part of the range will be deduced from the data. As an example `SCALE BINNED x FROM (0, null)` will set the minimum part of the range to 0 and the maximum part to the maximal value of the mapped data. However, if neither input range nor explicit breaks are provided then the input range will be modified so that the calculated bins are even sized and include all data. This means that the range in most cases will expand past the minimum and maximum data values.

Position aesthetics (`x` and `y`) will have their range expanded based on the `expand` setting. If values in the mapped data falls outside of the input domain the values will be changed based on the `oob` setting.

The input range is converted to the type defined by the transform. This means that a time range can both be given as a `%H:%M:%S` string or as a numeric giving the number of nanoseconds since midnight.

If your data is discrete in nature but does have ordering, consider using the [ordinal scale type](../../../syntax/scale/type/ordinal.llms.md).

### Examples

#### Not providing input range will ensure even bin size

```ggsql
VISUALISE body_mass AS x FROM ggsql:penguins
DRAW bar
SCALE BINNED x
```

[![](binned_files/figure-html/cell-2-output-1.svg)](binned_files/figure-html/cell-2-output-1.svg)

#### Setting input range will force boundary of terminal bins

```ggsql
VISUALISE body_mass AS x FROM ggsql:penguins
DRAW bar
SCALE BINNED x FROM (2700, 6300)
```

[![](binned_files/figure-html/cell-3-output-1.svg)](binned_files/figure-html/cell-3-output-1.svg)

## Output range

The output range can either be given as an array of values or a named palette. For interpretable aesthetics (`color`, `opacity`, `size`, and `linewidth`) the value for each bin will be interpolated from the output range based on the central value of the bin. For linetype there is a special sequential palette which is used by default. It will construct linetype patterns that gradually increase in ink-density for the number of bins needed (up to 15 bins). For shape the values will be selected directly from the output range. If there are fewer values than there are bins an error is emitted.

All aesthetics have a default output range so it is never required to provide one unless you want to change from the default. The defaults are as follows:

- `x`/`y`: Ignored (values used directly)
- `stroke`/`fill`: The `ggsql` palette
- `size`/`linewidth`: `(1, 6)` (points)
- `opacity`: `(0.1, 1.0)` (0 being fully transparent and 1 being fully opaque)
- `linetype`: The `sequential` palette
- `shape`: The `shapes` palette

While it is possible to use a binned scale to map continuous data to linetype and shape you should generally refrain from doing this. Even with the sequential linetype palette it is one of the weakest visual mappings only surpassed by shape which doesn’t show an inherent order in its representation at all.

### Examples

#### Select a continuous color palette

```ggsql
VISUALISE bill_len AS x, bill_dep AS y, body_mass AS color FROM ggsql:penguins
DRAW point
SCALE BINNED color TO viridis
```

[![](binned_files/figure-html/cell-4-output-1.svg)](binned_files/figure-html/cell-4-output-1.svg)

## Transform

The transform of the scale both defines how the input data is parsed as well as any mathematical transform applied before it is mapped to the output range. The default transform is deduced from a combination of the mapped data and the aesthetic the scale is applied to.

- `linear`: The default transform unless stated otherwise. Creates a linear mapping between the input and output range.
- `log`/`log2`/`ln`: Creates a mapping between the logarithm of the input to the output range.
- `exp10`/`exp2`/`exp`: Inverse of the log transforms
- `sqrt`: Creates a mapping between the square root of the input to the output range.
- `square`: Inverse of `sqrt` transform
- `asinh`: Creates a mapping between the inverse hyperbolic sine of the input to the output range. This approaches the natural logarithm but is well defined for negative values as well, which can make it a good choice for transforming values that exhibit logarithmic growth but span positive and negative values.
- `pseudo_log`/`pseudo_log2`/`pseudo_ln`: A slightly different transform that exhibit the same characteristics as `asinh` but where it is possible to choose the base of the logarithm it should approach.
- `integer`: Like `linear` but will convert input to integer by removing the decimal part.
- `date`: Default when mapping a DATE column. Like `linear` but will cast input to date if not already (for strings this assumes the date is formatted as YYYY-MM-DD, for numbers it will be the number of days since 1970-01-01).
- `datetime`: Default when mapping a DATETIME column. Like `linear` but will cast input to datetime if not already (for strings a range of different permutations of the YYYY-MM-DDTHH:MM:SS.fTZ is tried, for number it will be the number of microseconds since 1970-01-01T00:00:00).
- `time`: Default when mapping a TIME column. Like `linear` but will cast input to time if not already (for strings it assumes the time is formatted as HH:MM:SS.f with both the fractional and second part optional, for number it will be the number of nanoseconds since start of measurement).

### Breaks

If not provided explicitly by the user the breaks for the scales will be calculated for you. The transform will be responsible for the algorithm used to find good break values. It will use the breaks setting and the pretty setting and make a best effort at honouring this.

Since breaks are not just presentational as it is with continuous scales the choice of transform and break calculation can impact further processing in the pipeline and change its result.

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

### The size aesthetic

The size aesthetic requires special attention. To the user, size is given as radius in points (1/72 inch), but internally the provided values are converted to area, and the scale operates on area transformed values. This means that while you provide the output range in radius, the scaling is proportional to the area, even when using the default linear transform. While this seems somewhat complicated we have chosen this approach to satisfy two opposing needs:

1.  Humans are better at understanding a size when provided as radius/diameter
2.  When making comparison between shape sizes we should compare area

If you wish to scale by the radius (not advised) you should do so using the `square` transform (`SCALE BINNED size VIA square`)

### Examples

#### Turn off pretty to get exact bins between range

```ggsql
VISUALISE body_mass AS x FROM ggsql:penguins
DRAW bar
SCALE BINNED x
  SETTING pretty => false
```

[![](binned_files/figure-html/cell-5-output-1.svg)](binned_files/figure-html/cell-5-output-1.svg)

#### Use a date transform to bin on months

```ggsql
VISUALISE Date AS x, Temp AS y FROM ggsql:airquality
DRAW boxplot
SCALE BINNED x VIA date
  SETTING breaks => 'month'
```

[![](binned_files/figure-html/cell-6-output-1.svg)](binned_files/figure-html/cell-6-output-1.svg)

## Settings

The following settings are recognised by binned scales:

- `expand` (only for `x`/`y`): Either a scalar number or 2-element array of numbers (values must be \>= 0). Sets the expansion of the scale to either side of the range. If a scalar it gives the multiplicative expansion. If an array the first element is a multiplication factor and the second element is an additive constant. Defaults to `0.05` (5 %). Expansion is only applied to values that are not explicitly given by the user, i.e. if setting the range as `SCALE x FROM (0, null)` expansion will only be applied to the upper range. Expansion is applied in the transformed space of the scale, so on a transformed scale both parts are measured in transformed units: on a `log` scale a factor of `0.05` pads by 5 % of the visible decades and an additive `1` pads by one decade.
- `oob`: How should values outside of the scale input range be treated. One of `'censor'` (set to `null`), or `'squish'` (set to the nearest bin). Default is `'censor'`. When set to `'squish'` the terminal bin labels will be removed to reflect that they extend to -Inf and Inf.
- `breaks`: Either a scalar (whole number \>= 1) as described in [the section on breaks](#breaks), or an array of values to place breaks at. Defaults to `5`.
- `pretty`: A boolean indicating which algorithm to use for automatic calculation of breaks as described in [the section on breaks](#breaks). Defaults to `true`.
- `reverse`: A boolean indicating whether the scale direction should be reversed. Defaults to `false`.
- `closed`: Either `'left'` or `'right'`. Determines which bin a value will be part of when it lies on the boundary. Defaults to `'left'`
- `missing` (not available for `x`/`y`): The output value missing (`null`) data should be mapped to, in the same terms as the scale’s output range — e.g. `missing => 'gray'` on a colour scale. Unset by default, which leaves missing values unmapped.

### Examples

#### Use oob =\> ‘squish’ to add data outside range to terminal bins

```ggsql
VISUALISE body_mass AS x FROM ggsql:penguins
DRAW bar
SCALE BINNED x
  SETTING
    oob => 'squish',
    breaks => (4000, 4250, 4500, 4750, 5000, 5250, 5500)
```

[![](binned_files/figure-html/cell-7-output-1.svg)](binned_files/figure-html/cell-7-output-1.svg)

## Renaming

Breaks are generally named by their value. However, you may wish to rename one, several, or all of these. The `LABEL` subclause allows you to do that both by directly renaming a specific break or by providing a formatting function.

### Direct renaming

When you provide a break value on the left and a break exists at that value then it will take on the label specified on the right. For example adding `LABEL 0 => 'Nil'` will ensure that if there is a break at 0 it will appear as “Nil” on the legend/axis

### Label formatting

Besides direct renaming you can also provide a formatting string if you want the same to happen to all labels, e.g. add a prefix or suffix. The syntax for this is `LABEL * => '... {} ...'`. The current label will be inserted into the `{}` to produce the new label. Besides simply inserting the break value into the string, we can also provide a formatter. Of special interest to binned scales are the `:time` and `:num` formatters which lets you control how temporal and numeric values are presented. You can read more about these formatters in [the break formatting section of the `SCALE` documentation](../../../syntax/clause/scale.llms.md#break-formatting)

You can combine formatting with direct renaming in which case the direct renaming has priority over the formatting.

### Labels in binned legends

With some writers the legend for binned scales looks like the standard legend but with the label showing the range of the bin. In these situations the renaming is applied before the range label is being created. For example, if you have a `LABEL 0 => 'zero'`, then the final label will become “zero – 10” (assuming the upper end of the bin is 10). There is currently no way to take control over the format of the range label.

If `oob => 'squish'` then the terminal labels are formatted as e.g. “≥ 10” to reflect the terminal bins are open-ended. It still applies that the renaming is applied before constructing the final label

### Examples

#### Rename a select break

```ggsql
VISUALISE bill_dep AS x FROM ggsql:penguins
DRAW bar
SCALE BINNED x
  LABEL 20 => 'Twenty'
```

[![](binned_files/figure-html/cell-8-output-1.svg)](binned_files/figure-html/cell-8-output-1.svg)

#### Adding suffix to break labels

```ggsql
VISUALISE bill_dep AS x FROM ggsql:penguins
DRAW bar
SCALE BINNED x
  LABEL * => '{} mm'
```

[![](binned_files/figure-html/cell-9-output-1.svg)](binned_files/figure-html/cell-9-output-1.svg)

#### Using a formatter to control number formats

```ggsql
VISUALISE bill_dep AS x FROM ggsql:penguins
DRAW bar
SCALE BINNED x
  LABEL * => '{:num %.1f}'
```

[![](binned_files/figure-html/cell-10-output-1.svg)](binned_files/figure-html/cell-10-output-1.svg)
