# Styling and theming in ggsql

Status: **design draft** — for iteration. Nothing here is implemented.

This document proposes a `STYLE` clause for ggsql: a top-level clause that picks
a complete theme (built-in, registry, or file) and/or applies inline tweaks.
The design leans on [agalma](https://github.com/posit-dev/agalma) as hard as
possible: the theme model, the built-in variants, the YAML file format, the
micro-grammars, and the merge semantics are all agalma's. ggsql only invents a
SQL-flavoured surface for what agalma already knows how to express.

## Goals

1. **One clause, three sources.** `STYLE` accepts a built-in theme name, a
   registry theme name, or a path to an agalma YAML theme file — and treats
   them uniformly, because agalma's loader already does.
2. **Inline tweaks that are the YAML format, transliterated.** A user who has
   read agalma's `docs/theme-yaml.md` should be able to write ggsql tweaks
   without learning anything new, and vice versa. ggsql adds no second theme
   model, no second set of element names, no second value grammar.
3. **No new semantics.** Everything a `STYLE` clause can express maps onto an
   agalma `Theme` or `ThemePart`. The clause is sugar; merging, cascading,
   blanking and validation stay in agalma.
4. **Single theme pipeline, two consumers.** The resolved theme drives the
   hephaestus writers directly (taking the place of today's fixed
   `ggsql_theme()` chrome wiring) and the HTML table writer by projection
   into CSS (see *Hand-off* below). (The Vega-Lite writer is being removed
   from ggsql and is deliberately not considered in this design.)

Non-goal for the first iteration: ggsql does not become a theme *registry host*
editor (no `STYLE EXPORT`, no theme authoring helpers). Registry support means
reading from a registry folder, nothing more.

## The clause

### Naming: `STYLE`, not `THEME`

ggsql's clauses are imperative verbs (`VISUALISE`, `DRAW`, `PLACE`, `SCALE`,
`FACET`, `TITLE`). `THEME` is a noun; `STYLE` reads as an instruction —
"style it thus" — and keeps the clause list grammatically uniform. The thing it
selects is still called a *theme* everywhere in prose and error messages.

### Forms

```ggsql
STYLE <item>, ...
```

where each item is either a **source** (a theme reference) or a **tweak**
(`<path> => <value>`) — one comma-separated list, with sources and tweaks
distinguished by the presence of `=>`:

1. **Sources only** — one or more theme references, applied left to right
   (see *Composition of sources* below).
2. **Sources plus inline tweaks** — `STYLE dark, axis.x.bottom.title => blank`.
   The tweaks form a `ThemePart` merged last, after all sources, exactly like
   a YAML document with `extends: <base>` followed by sparse overrides.
3. **Tweaks only** — a `ThemePart` merged over the ambient theme (ggsql's
   default chrome theme, or the theme of an enclosing composition / previous
   `STYLE` clause — see *Where the ambient theme comes from* below).

Form 2 is the important one: it mirrors agalma's `extends` semantics so that
`STYLE dark, axis.x.bottom.title => blank` is precisely the YAML document

```yaml
extends: dark
plot:
  axis:
    x:
      bottom: { title: blank }
```

transliterated to SQL.

### Composition of sources

Agalma theme *parts* can live in files and the registry just like complete
themes — the motivating example is a shared tweak such as a vertical-grid
remover that must not fork the theme tree. `STYLE` therefore takes a
**comma-separated list of sources**, applied left to right:

```ggsql
STYLE dark, 'no-vgrid'
STYLE './brand.yaml', 'no-vgrid', 'big-labels', title.size => 1.4x
```

The merge rule has one branch:

- a source that loads as a **part** merges over what's accumulated so far;
- a source that loads as a **complete theme** *re-bases*: it replaces
  everything accumulated before it (including the ambient theme).

So `STYLE dark, 'no-vgrid'` is dark minus vertical grids, while
`STYLE 'no-vgrid', dark` is just dark — the re-base discards the part.
This is predictable ("later wins, completely if it's complete"), matches the
left-to-right reading, and makes order meaningful in a way users can reason
about. Inline tweaks always apply last, over whatever the sources produced,
regardless of where in the comma list they appear — position among items only
orders sources relative to each other.

**Multiple `STYLE` clauses** in one query compose identically — each clause's
sources and tweaks append to the accumulation in written order — so

```ggsql
STYLE dark
STYLE 'no-vgrid'
```

is `STYLE dark, 'no-vgrid'` spelled across two clauses. This matters for
generated queries (a host injecting a house theme before the user's clause)
and for composition, where an outer query's `STYLE` and an inner plot's
`STYLE` merge the same way.

### Sources

| Syntax | Resolves to |
| --- | --- |
| `STYLE dark` | built-in variant (`default`, `dark`, `minimal`, `classic`, `bw`, `void`) |
| `STYLE corporate` | registry theme named `corporate` (single-word, identifier-shaped) |
| `STYLE 'corporate dark'` | registry theme with a freeform name |
| `STYLE '@corporate'` | explicit registry reference (agalma's `@` sigil, quoted) |
| `STYLE './themes/brand.yaml'` | an agalma YAML theme file |

Notes:

- **Bare identifiers for themes, quotes for everything else.** Built-in
  variant names and single-word registry names may be written bare —
  from the user's perspective a theme is a theme. Paths, `@` names, and
  registry names containing spaces or other non-identifier characters need
  quotes. Resolution order for a bare identifier: built-in first, then
  registry. The collision this opens is unreachable, because agalma's
  registry already rejects files named after a built-in variant.
- **Typos fail at resolution, with suggestions.** Since any identifier may
  name a registry theme, `STYLE drak` parses and fails when the source
  resolves: "unknown theme `drak`; not a built-in variant and not in the
  registry — did you mean `dark`?" Same fail-fast promise as agalma's
  unknown-key errors, one pipeline stage later.
- **`@` names must be quoted.** `@` is not valid in a bare SQL identifier.
  The `@` form forces registry interpretation (a path may never begin with
  `@`) and exists for fidelity with agalma's file format; it is the
  canonical spelling in error messages.
- **No registry configured.** A non-built-in source with no registry in
  scope is a resolution error naming the missing piece ("no theme registry
  configured; `corporate` is not a built-in theme").
- **What the YAML file may contain.** Whatever agalma's loader accepts:
  `extends` chains (including further paths and `@name`s), `complete: true`,
  palette sections, `api_version`. ggsql passes the file through untouched.
  Whether the file loads as a `Theme` or a `ThemePart` follows agalma's kind
  rule, and its position in the source list decides what it does: a part
  merges over the accumulation (or the ambient theme when it's first), a
  complete theme re-bases — see *Composition of sources*.
- **Relative paths** resolve against the query file's directory when the query
  comes from a file (CLI, kernel cell with a known working directory), else
  against the process working directory. This matches agalma's rule for
  `extends: <path>`.

### Inline tweaks

The heart of the design. A tweak list is a comma-separated list of
assignments:

```ggsql
-- in a VISUALISE query (plot. implied throughout)
STYLE
  text.size => 13pt,
  text.font.family => 'Source Sans 3',
  panel.grid.major.x => blank,
  axis.all.text.size => 0.85x,
  geom.line.stroke => accent,
  geom.line.width => 1.5pt,
  legend.key.width => 1.2 * text.lineheight,
  palette.accent => '#d55e00',
  palette.named.brand => '#e53e3e'
```

#### Path syntax

The assignment target is a **dotted path that names agalma YAML keys
verbatim** — the same keys, in the same nesting order, as the file format,
just flattened with dots:

```yaml
plot:
  axis:
    x:
      bottom:
        title: blank
```

is `plot.axis.x.bottom.title => blank`. This is the one rule to learn: *dot
together the YAML keys*. Container slots (`all`, `x`, `y`, `bottom`, `odd`,
`even`), element fields (`size`, `width`, `margin`), grouped prefixes
(`plot.panel.grid.major`, `plot.strip.background`) and root sections (`text`,
`line`, `rect`, `palette`, `scales`, `rich_text`, `table`) all use exactly the
names agalma documents. Unknown path components are parse-time errors with
"did you mean" suggestions, mirroring agalma's unknown-key behaviour.

#### The section prefix is implied by context

One deliberate deviation from pure transcription: just as `VISUALISE` implies
"we are working on the plot" and `TABULATE` implies "we are working on the
table", the `STYLE` clause implies the section. In a `VISUALISE` query the
leading `plot.` is optional; in a `TABULATE` query the leading `table.` is
optional:

```ggsql
-- VISUALISE query: these two are identical
STYLE panel.grid.major.x => blank
STYLE plot.panel.grid.major.x => blank
```

This is unambiguous because the key sets are disjoint — the plot subtree's
top-level keys (`panel`, `axis`, `legend`, `strip`, `geom`) and the theme
root's keys (`text`, `line`, `rect`, `title`, `subtitle`, `caption`,
`palette`, `scales`, `rich_text`, `background`, `margin`, `padding`) never
overlap, and likewise for the `table` subtree. A path starting with a root
key (`text.size => 13pt`) needs no prefix anywhere; a path starting with a
plot-subtree key in a `VISUALISE` query resolves into `plot.*`. The full
path always remains valid — it is the canonical spelling in error messages,
and the spelling that round-trips to YAML. The prefix is only *elidable*,
never wrong. (Agalma must guarantee the disjointness holds as the format
evolves; the builder validates paths against the *resolved* full key set, so
a future collision would surface as a validation error, not silent
reinterpretation.)

The agalma subtree-blank sugar carries over by assigning `blank` to a path
that names a container rather than an element slot:

```ggsql
STYLE axis => blank                               -- every axis, both channels
STYLE axis => blank, axis.x.bottom.title.size => 1x   -- …with an exemption
```

(later tweaks in the same clause merge after earlier ones, so the exemption
reads naturally; this is just sequential `ThemePart` merging.)

#### Value syntax

Values follow agalma's scalar micro-grammars. The translation rules:

| agalma YAML | ggsql | Notes |
| --- | --- | --- |
| `size: 11pt` | `=> 11pt` | unit-suffixed numeric literal: `pt`, `x`, `deg`, `rad`, `pi` |
| `size: 0.5 * text.size` | `=> 0.5 * text.size` | arithmetic with anchors, constant-folded at parse time |
| `margin: [0, 0, 5.5pt, 0]` | `=> [0, 0, 5.5pt, 0]` | list literal, CSS shorthand order |
| `fill: "#3373d9"` | `=> '#3373d9'` | hex colors are strings (SQL has no `#` literal) |
| `color: mix(panel, ink, 0.15)` | `=> mix(panel, ink, 0.15)` | color functions written bare, unquoted |
| `fill: paper` / `accent` / `ink` | `=> paper` / `accent` / `ink` | palette anchors as bare identifiers |
| `stroke: none` | `=> none` | the reset word, bare |
| `title: blank` | `=> blank` | hide the slot, bare |
| `slot: inherit` | `=> inherit` | explicit no-opinion, bare |
| `family: "Inter"` | `=> 'Inter'` | free strings are SQL string literals |
| `named: { brand: "#e53e3e" }` | `palette.named.brand => '#e53e3e'` | map entries are dotted through |

The two places where SQL-ness shows and the YAML author must adjust:

1. **Strings are quoted with single quotes** (`'Source Sans 3'`, `'#d55e00'`),
   because that's SQL.
2. **Bare color names** (`paper`, `ink`, `accent`, palette entries, CSS
   keywords) and the structural words (`blank`, `inherit`, `none`) are
   unquoted keywords of the value grammar. A *typo'd* bare name errors at
   parse time — same fail-fast promise as agalma — unless it's a CSS keyword,
   where it resolves to the keyword exactly as agalma's lookup order dictates.

#### No nested maps — paths are flat

Where YAML nests a map, ggsql does not. Every tweak is a full dotted path to
a leaf, assigned one value:

```ggsql
STYLE geom.point.fill => accent, geom.point.size => 2.5, geom.point.stroke => none
```

is

```yaml
plot:
  geom:
    point: { fill: accent, size: 2.5, stroke: none }
```

This is a deliberate divergence from a literal transcription, for two
reasons. First, consistency: no other ggsql clause has a braced block, and
`STYLE` shouldn't introduce the first. Second, posture: inline tweaks are for
small, surgical adjustments. A tweak list long enough that you miss map
grouping is a theme that wants to be a YAML file — in the registry, shared,
and referenced by name — and a little unergonomy at that boundary is a
feature, since it nudges in that direction.

#### What tweaks *cannot* express

Anything agalma's format itself can't spell, ggsql can't either (border-array
clearing, feature-tag removal — agalma documents these as inexpressible).
Additionally out of scope for inline tweaks:

- **`extends`, `complete`, `api_version`, metadata** — these are document-level
  properties. Inline tweaks always produce a `ThemePart`; completeness and
  inheritance belong to the base source, not to tweaks. A tweak list never
  re-bases the theme; use a YAML file for that.
- **`scales` sequences** (default color/shape/linetype ramps) are allowed but
  use the list literal: `scales.color.discrete => [accent, panel, '#440154']`.
  (Allowed because it's just a value; flagged here because it's the one place
  where theme meets `SCALE` and we should think about precedence — see Open
  questions.)

### A complete example

```ggsql
SELECT date, revenue, region FROM sales WHERE year = 2024
VISUALISE date AS x, revenue AS y, region AS color
DRAW line
TITLE main => 'Sales by **Region**'
STYLE dark,
  text.font.family => 'Source Sans 3',
  panel.grid.major.x => blank,
  geom.line.width => 1.5pt,
  title.size => 1.4x,
  title.font.weight => 700,
  palette.accent => '#d55e00'
```

Equivalent YAML:

```yaml
extends: dark
text: { font: { family: "Source Sans 3" } }
plot:
  panel: { grid: { major: { x: blank } } }
  geom: { line: { width: 1.5pt } }
title: { size: 1.4x, font: { weight: 700 } }   -- two tweaks, one YAML subtree
palette: { accent: "#d55e00" }
```

## Semantics

### Resolution pipeline

1. Parse: the clause becomes a `Style` node on the `Plot` AST holding an
   optional base reference (built-in / registry name / path / none) and an
   ordered tweak list.
2. Lower: tweaks lower to an agalma `ThemePart` by **emitting the equivalent
   YAML document and re-parsing it through agalma's loader** — never by
   constructing `ThemePart` fields directly. The builder first restores the
   implied section prefix (`plot.` in a `VISUALISE` query, `table.` in a
   `TABULATE` query) on every path that needs it, then walks the tweak list
   and folds the flat dotted paths into nested YAML maps (a small serializer
   with proper quoting of strings and color expressions), and calls
   `load_theme_part`. This keeps the micro-grammars, key tables, validation,
   and future `api_version` evolution in exactly one place: agalma. It also
   means inline tweaks and YAML files can never drift apart in what they
   accept — the emitted document is one agalma could have read from disk.
   The cost is error indirection, handled by a **path→span table**: the
   builder records which tweak produced each emitted YAML path, and maps
   agalma's error (which names the offending key) back to the tweak's span in
   the query. Unknown-path errors are caught even earlier — the builder
   validates dotted paths against agalma's key set as it emits, so "did you
   mean `panel.border`?" points at the query directly.
3. Base resolution: built-in → `Theme::dark()` etc.; path →
   `ThemeLoader::load`; bare name / `'name'` / `'@name'` → host registry.
4. Merge: start from the ambient theme; apply each source left to right
   (part → `Theme::merge` over the accumulation; complete theme → re-base);
   apply the tweak part last. Multiple `STYLE` clauses in one query append to
   the same accumulation in written order — later wins, completely when the
   later source is a complete theme.
5. Hand-off, per consumer:
   - **hephaestus writers** take the resolved `Theme` in place of today's
     `ggsql_theme()`. That wiring's few pinned overrides (the colorbar
     frame, markdown text) are re-expressed as a ggsql-owned YAML part
     layered over the built-in `default` variant, so there is a single theme
     pipeline from built-in to rendered output.
   - **the HTML writer** (the `TABULATE` writer) projects the resolved
     theme's `table.*` section — plus the root elements it cascades from
     (`text`, `line`, `rect`) — into CSS declarations, in both of its
     existing modes: rendered into each element's `style` attribute in
     `inline` mode, and into the `<style>` block backing the `ggsql_*`
     classes in `class` mode. Cell backgrounds and text styles, rule widths
     and colors (including per-side frame borders), paddings, and the
     alternating row/column layers all have direct CSS equivalents, so the
     projection is nearly total; what has no CSS analogue (pt lengths are
     converted, `Length::Anchored` is resolved against the effective theme
     first) is resolved before projection, never dropped silently. This
     replaces the HTML writer's current styling wholesale — the writer
     stops owning any appearance defaults and reads the theme like every
     other consumer.

### Where the ambient theme comes from

- A standalone query with no `STYLE` gets ggsql's default chrome theme: the
  built-in `default` variant with ggsql's few pinned overrides (the colorbar
  frame, markdown text) merged over it as a ggsql-owned YAML part — the same
  pipeline user `STYLE` clauses feed into, per step 5 above.
- Composition (`UNION`-style plot composition, `.hep` documents): a `STYLE`
  clause on an outer query sets the theme for contained plots; a `STYLE`
  clause on an inner plot merges a part over it. This is agalma's
  `PlotComposition::set_theme_override_at` semantics restated.
- **The registry.** ggsql's default registry is the folder
  `~/.config/ggsql/themes/` (platform config dir), scanned with agalma's
  `ThemeRegistry::load_dir`; every `name:`d file there becomes available to
  `STYLE`. Two overrides: the CLI flag `--theme-dir <dir>` and the env var
  `GGSQL_THEME_DIR`, with the flag winning over the env var. Hosts (Jupyter,
  VS Code, the playground) may substitute their own registry or resolver —
  registration is a host concern, ggsql consumes agalma's `ThemeRegistry`.

### Default scale sequences

A theme's `scales` section is optional at every slot — agalma treats a
missing sequence as "no opinion". But ggsql's scales need actual values:
today the executor has its own default color / shape / linetype ramps baked
in. The design moves those defaults into the theme pipeline rather than
leaving them beside it:

- After the theme is fully resolved (base, sources, tweaks — step 4), the
  executor inspects the `scales` section. For every scale the plot actually
  uses whose sequence is unset, it **injects ggsql's default ramp** into the
  theme before hand-off. Injection is per slot (`scales.color.discrete`,
  `scales.shape.discrete`, …), so a theme that sets only
  `scales.color.continuous` still gets ggsql's defaults for the discrete
  color ramp and the other aesthetics.
- The hephaestus writers then simply read the theme: every sequence a scale
  consults is populated by the time the writer sees it. Writer-side fallback
  ramps are deleted, not mirrored — the rule is *defaults live in the theme
  pipeline, consumers read the theme*.
- Injection happens **after** merging, not in the ggsql-owned base part, for
  two reasons. First, a complete theme that re-bases (mid-list, per
  *Composition of sources*) discards everything merged before it, including
  the base part — defaults injected there would vanish. Second, "if used":
  injection can consult the resolved plot and only fill sequences for scales
  that exist, keeping the theme honest about what it needed to say.
- ggsql's current built-in ramps are the injected values, re-expressed in
  agalma's sequence syntax — so a query with no `STYLE` at all renders
  identically to today.

### Brand files: `_brand.yml` auto-detection

Following Quarto's precedent, ggsql should pick up a
[brand.yml](https://github.com/posit-dev/brand.yml) file when one is present
— brand defaults that apply without the query asking:

- **Discovery.** When a query runs, ggsql looks for `_brand.yml` (or
  `brand.yml`, same precedence rules as Quarto) in the calling directory —
  the query file's directory when there is one, else the process working
  directory. No upward search in the first iteration: Quarto can search
  because it has a project notion; ggsql doesn't yet, and a surprising
  theme from a parent directory is worse than none. Discovery can be
  disabled with `--no-brand` / `GGSQL_NO_BRAND=1`.
- **Precedence: ambient, below `STYLE`.** A discovered brand is *not* a
  source in the clause sense — it's part of the ambient theme. The
  accumulation becomes: built-in `default` → ggsql chrome part → **brand
  part** → explicit `STYLE` sources and tweaks. An explicit `STYLE` always
  wins over the brand, and a complete theme mid-list still re-bases away
  from it — the brand is a default, never an override the user has to fight.
- **Translation, not native loading.** brand.yml's model (color palette,
  typography, logo) is much smaller than agalma's theme tree; ggsql
  translates it into a `ThemePart` with a fixed mapping, e.g.
  `color.primary` → `palette.accent`, `color.foreground`/`background` →
  `palette.ink`/`paper`, the named brand palette → `palette.named.*`,
  `typography.base` → `text.font.family`/`size`, `typography.headings` →
  `title`/`subtitle` fonts. The mapping table lives in ggsql (the brand.yml
  Rust crate gives us parsing; the translation is ours), so the YAML-emit
  lowering applies here too: translation emits an agalma part document.
- **Scale sequences.** If the brand defines a categorical color sequence,
  it maps to `scales.color.discrete` — and because it lands *before* the
  post-merge default injection, a brand palette replaces ggsql's built-in
  ramp exactly like a theme would.
- **Surfacing.** `ggsql query --verbose` (or equivalent) reports when a
  brand was found and applied; silent theming is how "why is my plot
  purple?" bugs are born.

### Interaction with other clauses

- **`TITLE`** sets label *text*; `STYLE` sets label *appearance*
  (`title.size`, `plot.axis.all.text.color`, …). No overlap. One naming
  mismatch is inherited and documented, not fixed: `TITLE`'s target is `sub`
  while agalma's element is `subtitle`, so `STYLE subtitle => ...` styles
  what `TITLE sub => ...` writes. Tweak paths use agalma's `subtitle` only —
  the verbatim-keys rule stays absolute, and the `TITLE`/`STYLE` docs
  cross-reference each other.
- **`TABULATE`.** `STYLE` applies to `TABULATE` queries identically — the
  agalma theme tree already covers tables (`table.*`: cell themes, rule
  regions, paddings). All table chrome styling goes through the same clause
  and the same tweak syntax; no table-specific forms. In a `TABULATE` query
  the implied prefix is `table.`, so `STYLE rules.body.horizontal.width =>
  1pt` is the elided spelling of `table.rules.body.horizontal.width`. The
  resolved theme is what the HTML writer projects into CSS, so `STYLE` is
  the *only* styling surface for HTML tables — there are no writer-owned
  appearance knobs left. (`plot.*` tweaks in a `TABULATE` query style
  nothing and are inert, not errors — same as agalma merging a part whose
  slots nothing draws.)
- **`SCALE`** sets per-scale values explicitly; the theme's `scales` section
  only supplies defaults when the plot doesn't. Explicit `SCALE` always wins —
  same precedence as `VISUALISE` constants vs theme geom defaults.
- **`DRAW ... SETTING`** (layer settings) vs `plot.geom.<layer>` defaults:
  explicit layer settings win over the theme, which is agalma's own rule that
  geom defaults only apply where the plot supplies nothing.

## Resolved decisions

Recorded here so the rationale doesn't have to be reconstructed:

1. **Lowering: emit YAML, re-parse via agalma.** Inline tweaks are serialized
   to the equivalent agalma YAML document and loaded with `load_theme_part`.
   Fidelity with the file format is guaranteed by construction; error spans
   are recovered through a path→span table kept by the emitter.
2. **Registry config:** `~/.config/ggsql/themes/` by default;
   `--theme-dir` flag and `GGSQL_THEME_DIR` env var; flag wins over env.
3. **`sub` vs `subtitle`:** tweaks use agalma's `subtitle` only. The
   `TITLE`/`STYLE` mismatch is documented, not aliased away — the
   verbatim-keys rule has no exceptions.
4. **Bare registry names allowed.** `STYLE corporate` works like
   `STYLE dark`; built-ins resolve first, then the registry. Quotes are for
   paths, `@` names, and freeform names. Typos are resolution errors with
   suggestions.
5. **`TABULATE`:** `STYLE` applies identically; table chrome styling uses the
   same tweak paths (`table.*`) with no table-specific forms.
6. **Naming split confirmed:** `STYLE` is the keyword; "theme" is the
   user-facing noun in docs and error messages.
7. **Section prefix elision:** the leading `plot.` (in `VISUALISE`) or
   `table.` (in `TABULATE`) is optional in tweak paths — the clause context
   implies the section, mirroring how the clauses themselves are scoped.
   Safe because the root, plot, and table key sets are disjoint; the full
   path remains valid and canonical everywhere. The builder restores the
   prefix before emitting YAML, so agalma never sees the elided form.
8. **Source composition:** `STYLE` takes a comma-separated list of items —
   sources and tweaks in one list, distinguished by `=>`: `STYLE dark,
   'no-vgrid', title.size => 1.4x`. Parts merge left to right; a complete
   theme re-bases, discarding what came before. Inline tweaks always apply
   last, regardless of position.
9. **No nested maps in tweaks.** Paths are flat; every tweak assigns one
   leaf value. Consistent with the rest of ggsql's syntax (no braced blocks
   anywhere) and deliberate posture: inline tweaks are for surgical
   adjustments, and anything larger should be a theme file in the registry.
10. **Default scale sequences are injected, not fallen back to.** After the
    theme resolves, the executor fills any `scales.*` slot the plot uses but
    the theme leaves unset with ggsql's default ramp; writers read the theme
    and keep no fallbacks of their own. Injection is post-merge (survives
    re-basing) and per used scale ("if used").

## Open questions

1. **Wasm/playground hosts.** No `std::fs`, so no default registry folder and
   no path sources — the playground supplies themes through
   `ThemeLoader::resolver` (fetched sources indexed by name). Consequences to
   pin down: how `STYLE './path.yaml'` errors in wasm ("paths are unavailable
   in this host; use a registry name"), and whether the playground wants its
   own built-in theme gallery exposed as a resolver. The YAML-emit lowering
   is unaffected (pure string processing), which is part of why it was
   chosen.
2. **`scales.*` precedence with `SCALE` clauses.** Injection covers themes
   that say nothing; the remaining question is the explicit-`SCALE`
   interaction. Intended order: explicit `SCALE` values > theme `scales`
   sequences > injected ggsql defaults. Worth pinning down exactly where in
   the executor scale resolution reads the theme, so this precedence is
   structural rather than emergent.
3. **Registry snapshot semantics for long-lived sessions.** A Jupyter kernel
   holds a `ThemeRegistry` snapshot; dropping a new file into the theme
   folder isn't picked up until rescan. Do we rescan on each `STYLE`
   resolution (cheap, one-level dir scan) or expose an explicit refresh?
4. **Brand file scope.** The `_brand.yml` design above leaves open: upward
   directory search once ggsql has a project notion (e.g. alongside a future
   `_ggsql.yml`?); whether the Jupyter kernel treats the server's working
   directory or the notebook's directory as the calling directory; and how
   much of brand.yml beyond color/typography (logo placement is anatomy,
   not theme) should ever map.

## Sketch of the grammar addition

```
style_clause := 'STYLE' style_item (',' style_item)*
style_item   := style_source | tweak               -- a tweak is the item with '=>';
                                                 --   sources merge/re-base in order,
                                                 --   tweaks apply last regardless of position
style_source := IDENT | STRING                   -- dark | corporate | 'corporate dark'
                                                 --   | '@name' | './path.yaml'
                                                 -- built-in vs registry is decided at
                                                 -- resolution, not in the grammar
tweak_list   := tweak (',' tweak)*
tweak        := tweak_path '=>' tweak_value
tweak_path   := IDENT ('.' IDENT)*               -- validated against agalma keys
tweak_value  := 'blank' | 'inherit' | 'none'
              | NUMBER length_suffix?            -- 11pt, 1.2x, 45deg
              | length_expr                      -- 0.5 * text.size, (4pt + 1pt) / 2
              | STRING                           -- 'Source Sans 3', '#d55e00'
              | color_expr                       -- paper, ink, accent, brand,
                                                 --   mix(a, b, 0.15), alpha(ink, 0.5), ...
              | list_literal                     -- [0, 0, 5.5pt, 0]
                                                 -- (no nested maps — paths are flat)
```

The `blank` / `inherit` / `none` words, palette anchors and CSS color names
parse as identifiers and are disambiguated semantically (path position
determines whether a bare word is a color, a structural word, or an error) —
the same resolution order agalma specifies, enforced at build time rather than
in the grammar.

## What this deliberately does not do

- **No `THEME()` function or per-layer theme overrides.** The theme is
  plot-level (plus composition scoping); per-layer appearance stays in layer
  settings.
- **No theme authoring verbs.** No `STYLE EXPORT`, no diffing — agalma's
  exporter exists if a host wants to build that.
- **No second color grammar.** If it's not in agalma's color grammar, it's not
  in ggsql's `STYLE`.
