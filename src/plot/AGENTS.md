# `src/plot/` — Visualization AST

The typed Abstract Syntax Tree representing a parsed ggsql visualization spec. Built by the parser (`src/parser/`), consumed by the executor (`src/execute/`) and writers (`src/writer/`).

For ggsql language semantics, see [`/doc/syntax/`](../../doc/syntax/). This file describes the *Rust types*, not the language they model.

Clause structs own their data-independent validation (`validate()`); see "Validation vs execution" in [`../AGENTS.md`](../AGENTS.md) for the validate-vs-resolve naming convention.

## Top-level types

Defined in `main.rs` (the `Plot` struct) and `types.rs` (input/value types). All are re-exported through `mod.rs`.
The `SETTING`-parameter machinery (`ParameterValue`, `Parameters`, `ArrayElement`, the constraint types, `ParamDefinition::validate`) lives one level up in [`../params.rs`](../params.rs), shared with `table/`; `types.rs` re-exports it, so `plot::` paths keep working.
`Titles` lives in [`../titles.rs`](../titles.rs), likewise shared with `table/` and re-exported from `main.rs`.

| Type | Where | Role |
| --- | --- | --- |
| `Plot` | `main.rs` | Root spec: `global_mappings`, optional `source`, `layers`, `scales`, optional `facet`, `project`, `titles`, plus a derived `aesthetic_context`. |
| `Titles` | `../titles.rs` | Title/subtitle/axis/aesthetic labels merged from all `TITLE` clauses. Shared with `table/`. |
| `Mappings` | `types.rs` | Unified aesthetic mapping (`wildcard: bool` + `aesthetics: HashMap<String, AestheticValue>`); used for both global and per-layer mappings. |
| `AestheticValue` | `types.rs` | One side of a mapping: column reference, literal, annotation literal, or null. |
| `ParameterValue` | `../params.rs` | Value used in `SETTING` clauses: string / number / boolean / array. |
| `DataSource` | `types.rs` | `Identifier`, `FilePath`, or `Annotation` (PLACE) — the right-hand side of `FROM`. |
| `SqlExpression` | `types.rs` | Captured raw SQL fragment (e.g. for `FILTER`). |
| `Schema` / `ColumnInfo` | `types.rs` | Schema info computed from data; carries dtype, discreteness, min/max. |
| `ArrayElement` | `../params.rs` | Element of an array-valued parameter or range; date/time-aware. |
| `AestheticContext` | `aesthetic.rs` | Coord-aware mapping of user aesthetic names (`x`, `y`) to internal names (`pos1`, `pos2`). Computed once and stored on `Plot` so executor and writers agree. |

`aesthetic.rs` also exports the position-aesthetic predicates (`is_position_aesthetic`, `MATERIAL_AESTHETICS`, `POSITION_SUFFIXES`) that the rest of the pipeline reaches for.

## Subdirectory map

```
plot/
├── aesthetic.rs       Aesthetic naming + classification (position/facet/material)
├── main.rs            Plot
├── types.rs           Mappings, AestheticValue, DataSource, Schema, …
├── facet/             FACET clause
├── layer/             DRAW clause (layers)
│   ├── geom/          one file per layer type (point, line, bar, …)
│   ├── orientation.rs Layer transposition (horizontal vs vertical)
│   └── position/      identity, stack, dodge, jitter
├── projection/        PROJECT clause
│   └── coord/         cartesian, polar, map
└── scale/             SCALE clause
    ├── scale_type/    binned, continuous, discrete, identity, ordinal
    └── transform/     identity, log, sqrt, asinh, exp, square, pseudo_log,
                       date, datetime, time, integer, bool, string
```

### `layer/`

`Layer` itself lives in `layer/mod.rs`. The two big substructures:

- **`layer/geom/`** — one `.rs` per geom plus `mod.rs` (registry) and `types.rs`. The current set: `area`, `arrow`, `bar`, `boxplot`, `density`, `histogram`, `line`, `path`, `point`, `polygon`, `range`, `ribbon`, `rule`, `segment`, `smooth`, `spatial`, `text`, `tile`, `violin`. Each implements `GeomTrait` (declares supported aesthetics, parameters, defaults, stat behaviour, and optional `apply_projection` for coord-specific transforms). User-facing semantics live in [`/doc/syntax/layer/type/`](../../doc/syntax/layer/type/).
- **`layer/position/`** — `identity`, `stack`, `dodge`, `jitter`. Each implements `PositionTrait`. Semantics: [`/doc/syntax/layer/position/`](../../doc/syntax/layer/position/).

`layer/orientation.rs` decides whether a layer is "transposed" (horizontal bar vs vertical bar etc.) based on the mappings + geom type.

### `scale/`

`Scale` in `types.rs`, the kind enum + traits in `scale_type/`, the transformation logic in `transform/`. Other top-level files in `scale/`:

- `breaks.rs` — break/tick computation for axes. The algorithms live in the `zygos` crate; ggsql keeps only what zygos lacks: a few minor-break helpers, typed range filtering, and the temporal glue (`parse_temporal_interval`, `calendar_interval_breaks`). Details sit with the functions themselves.
- `colour.rs` — colour aesthetic helpers; interpolation delegates to `zygos::color`.
- `linetype.rs` — stroke-dash conversion over `zygos::patterns::linetype`.
- `palettes.rs` — adapts `zygos::palettes` (the tables live there) to ggsql's string vocabulary (hex colors, hex linetype patterns), plus the `ArrayElement`-typed `lookup_palette`. Shape-name → SVG-path conversion is not in `scale/` at all: it's a Vega-Lite concern and lives in `writer/vegalite/shape.rs` over `zygos::patterns::shape`.

OOB (out-of-bounds) policies use `zygos::OobPolicy`; the `OOB_*` string constants are the user-facing vocabulary in the SCALE clause.

Scale type / transform docs: [`/doc/syntax/scale/type/`](../../doc/syntax/scale/type/) and [`/doc/syntax/scale/aesthetic/`](../../doc/syntax/scale/aesthetic/).

### `facet/` and `projection/`

Each has a `types.rs` (data structure) and `resolve.rs` (logic that runs during execution). `projection/coord/` has two direct `CoordTrait` implementations (`cartesian`, `polar`) plus a blanket impl for map projections:

- **`cartesian`** — standard x/y. No special behaviour.
- **`polar`** — radius/angle (for pie/rose plots).
- **`map_projections`** — `MapProjectionTrait` extends `CoordTrait` via blanket impl. Each projection struct (Mercator, Orthographic, Robinson, etc.) implements `MapProjectionTrait` and gets `CoordTrait` for free. The shared `apply_projection_transforms` logic lives in `map.rs`. At execution time, `resolve_map_projection()` (also in `map.rs`) resolves numeric EPSG codes and rebuilds `UnknownProj` into the correct concrete projection. Properties: `target` (PROJ string), `source` (source EPSG), `clip` (bool), `bounds` ([xmin, ymin, xmax, ymax] with null/Inf fallback semantics).

`Projection` (in `types.rs`) wraps `Coord` + resolved aesthetics + properties + a `computed` map populated at execution time for the writer (e.g., `panel_boundary`, `bbox`, `graticule_lon`, `graticule_lat`).

Docs: [`/doc/syntax/clause/facet.qmd`](../../doc/syntax/clause/facet.qmd), [`/doc/syntax/coord/`](../../doc/syntax/coord/).

## Adding a new geom / scale type / coord

1. **Geom**: add `layer/geom/<name>.rs` implementing `GeomTrait`; register it in `layer/geom/mod.rs` and `layer/geom/types.rs` (`GeomType` enum). Update `src/parser/builder.rs` so the parser recognises the keyword. Add a doc page under `/doc/syntax/layer/type/`.
2. **Scale type**: add `scale/scale_type/<name>.rs` implementing `ScaleTypeTrait`; register in `scale/scale_type/mod.rs` (`ScaleTypeKind`). Update parser if a new keyword is needed. Doc page under `/doc/syntax/scale/type/`.
3. **Transform**: add `scale/transform/<name>.rs` implementing `TransformTrait`; register in `scale/transform/mod.rs` and `ALL_TRANSFORM_NAMES`.
4. **Coord**: add `projection/coord/<name>.rs` implementing `CoordTrait`; register in `projection/coord/mod.rs` (`CoordKind`). Doc page under `/doc/syntax/coord/`.

In every case the writer (`src/writer/vegalite/`) needs corresponding rendering support — see [`src/writer/vegalite/AGENTS.md`](../writer/vegalite/AGENTS.md).

## See also

- [`src/AGENTS.md`](../AGENTS.md) — module overview for the whole crate.
- [`src/writer/vegalite/AGENTS.md`](../writer/vegalite/AGENTS.md) — how the AST is rendered.
- [`/doc/syntax/`](../../doc/syntax/) — authoritative ggsql syntax reference.
