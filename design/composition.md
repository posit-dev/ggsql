# Composition

Design proposal for plot/table composition in ggsql, built on CTEs. Not yet
implemented — this document records the agreed design direction.

## Foundation: heterogeneous CTEs

ggsql queries may open with a `WITH` clause whose entries are not just data
(as in plain SQL) but any ggsql output: a plot, a table, or another
composition. CTEs become "named query results" of mixed type:

```ggsql
WITH
filtered AS (
  SELECT date, revenue, region FROM sales WHERE year = 2024
),
plot1 AS (
  VISUALISE date AS x, revenue AS y FROM filtered DRAW line
),
plot2 AS (
  VISUALISE region AS x, revenue AS y FROM filtered DRAW bar
),
table1 AS (
  TABULATE * FROM filtered
)
...
```

Rules:

- Any CTE may reference any prior CTE, regardless of type — data feeding a
  plot, a plot feeding a composition, a composition feeding a larger
  composition. This last case is what lets a complex nested composition be
  broken into named, readable parts.
- Clauses inside a plot/table CTE (`PROJECT`, `SCALE`, `TITLE`, `FACET`, ...)
  are scoped to that CTE. Nothing leaks between siblings.

## DISPLAY

A bare identifier is not valid SQL, so rendering a named result uses an
explicit terminal clause:

```ggsql
WITH plot1 AS (...)
DISPLAY plot1
```

`DISPLAY` accepts a reference to a data, plot, table, or composition CTE. A
data CTE is rendered as if by `TABULATE *` — i.e. `DISPLAY data_cte` is sugar
for `SELECT * FROM data_cte TABULATE *`.

## COMPOSE

`COMPOSE` lays out two or more named results into a single figure. It takes
one of five layout verbs — `STACK`, `BESIDE`, `WRAP`, `INSIDE`, `LAYOUT` —
or no verb at all (see [bare COMPOSE](#bare-compose)).

Layout verbs nest without restriction: any element of a composition may itself
be a nested `COMPOSE` group (written inline, parenthesised) or a reference to
a CTE holding a composition. Nesting is unlimited until proven wrong.

Every layout verb (and the bare form) accepts per-node `SETTING` and `TITLE`
modifiers, which apply to that layout node — relative sizing, gaps, alignment,
and an overall title for the group:

```ggsql
COMPOSE STACK plot1, plot2
  SETTING heights => (2, 1)
  TITLE main => 'Sales overview'
```

### Elements

An element is one of:

- a CTE reference (plot, table, or composition)
- `null` — an empty region (the analogue of patchwork's `plot_spacer()`)
- a parenthesised nested composition, e.g. `(BESIDE plot1, plot2)`

### STACK

Vertical arrangement, top to bottom in order:

```ggsql
COMPOSE STACK plot1, plot2, table1
```

### BESIDE

Horizontal arrangement, left to right in order:

```ggsql
COMPOSE BESIDE plot1, null, plot2
```

Here `null` leaves an empty column between the two plots.

### WRAP

Flow layout: elements are placed left-to-right, top-to-bottom, wrapping to a
new row as needed (the analogue of patchwork's `wrap_plots()`).

```ggsql
COMPOSE WRAP plot1, plot2, plot3, plot4, plot5
```

By default the grid dimensions are chosen to keep the overall figure
square-ish, using the same algorithm `facet_wrap` uses to deduce `ncol`/`nrow`.
Override with `SETTING`:

```ggsql
COMPOSE WRAP plot1, plot2, plot3, plot4, plot5
  SETTING ncol => 2
```

### INSIDE

Inset layout: overlay elements on top of a host element at a stated position
(the analogue of patchwork's `inset_element()`). The host is the first
element; each subsequent element is inset with a mandatory `AT` giving its
bounding box as `(left, top, right, bottom)` in host-relative coordinates
(0–1):

```ggsql
COMPOSE INSIDE map, histogram AT (0.6, 0.95, 0.98, 0.55)
```

`AT` is part of the element rather than a `SETTING` because it is required
every time — there is no sensible default inset position.

A non-obvious use case: a `null` host gives free placement on a blank
background —

```ggsql
COMPOSE INSIDE null, plot1 AT (0.1, 0.9, 0.5, 0.4)
```

— which is the closest analogue to absolute positioning the syntax offers.

### LAYOUT

Explicit grid layout via a template of single-character area names — the
escape hatch for arrangements the verbs above can't express. Characters name
cells; repetition spans rows/columns; `.` is an empty cell:

```ggsql
COMPOSE LAYOUT 'aab',
               'ccb'
  USING plot1 AS a, plot2 AS b, table1 AS c
```

The template strings are the rows of the grid, top to bottom; all rows must
have equal length and every named region must be rectangular. The template
form is the only `LAYOUT` notation — explicit coordinates are deliberately
omitted unless demand shows up.

This covers the patchwork feature set with one exception: the partial
overlap of regions allowed by `patchwork::area()` — arguably a niche use
case. Template regions tile the grid without overlapping; `INSIDE` remains
the way to place one element on top of another.

### Bare COMPOSE

`COMPOSE` with no verb is equivalent to `COMPOSE WRAP`:

```ggsql
COMPOSE plot1, plot2, plot3
-- same as
COMPOSE WRAP plot1, plot2, plot3
```

This emulates the ergonomics of patchwork's `+` operator without operators.

## Grammar sketch

Informal EBNF; `<ref>` is a CTE identifier, `<setting>`/`<title>` follow the
existing `SETTING`/`TITLE` clause forms.

```
query        := (WITH cte (, cte)*)? (display | compose | plot_or_table)
cte          := ident AS (plot_or_table | compose)
display      := DISPLAY ref

compose      := COMPOSE layout (SETTING ...) (TITLE ...)
layout       := stack | beside | wrap | inside | grid | flow
stack        := STACK elements
beside       := BESIDE elements
wrap         := WRAP elements
inside       := INSIDE ref_or_group (, inset)+
inset        := element AT (num, num, num, num)
grid         := LAYOUT string (, string)* USING (ref AS ident, ...)*
flow         := elements            -- bare COMPOSE; == WRAP

elements     := element (, element)+
element      := ref | null | (layout)
ref_or_group := ref | (layout)
```

## Alignment

Alignment across panels is handled by hephaestus — there is no alignment
syntax on the ggsql side, and currently no way to opt out (the analogue of
patchwork's `free()`). If an opt-out is ever added, it belongs in `SETTING`
like everything else: width, height, gaps, and any other per-node layout
tweaks are all `SETTING` keys.

## Grammar implications

Checked against `tree-sitter-ggsql/grammar.js`:

- **No lexical conflicts.** `COMPOSE`, `DISPLAY`, `STACK`, `BESIDE`, `WRAP`,
  `INSIDE`, `LAYOUT`, and `AT` appear nowhere in the grammar, and the grammar
  has no global reserved-word list (`word: bare_identifier`, keywords matched
  contextually). New verbs should follow the established pattern of explicit
  high-precedence keyword tokens, e.g. `visualise_keyword` is
  `token(prec(10, ...))`.
- **`NULL`, `USING`, `WITH` are reused in place.** `NULL` already exists
  (`null_literal`, `is_suffix`, expression token bags) and reads consistently
  for spacers. `USING` exists only in `join_condition`; `LAYOUT ... USING` is
  a disjoint context. `WITH`/`cte_definition` is where heterogeneous CTEs
  hook in.
- **CTE bodies must be extended.** `cte_definition` currently accepts only
  `with_statement | select_statement | subquery_body`. It needs to admit a
  SELECT with a VISUALISE/TABULATE tail (the tail currently exists only in
  the top-level `query` rule) and `compose_statement`, roughly:
  `seq(optional(select_statement), choice(visualise_statement, tabulate_statement, compose_statement))`.
- **New terminal statements.** `with_statement`'s tail is currently
  `optional(choice(select_statement, from_statement))`; `DISPLAY` and
  `COMPOSE` statements are added there and to the top-level `query` repeat.
- **Reserved-in-position names.** With bare `COMPOSE` (no verb), an
  identifier after `COMPOSE` is ambiguous between a verb and a CTE reference.
  High-precedence verb tokens resolve this in the parser, with the
  consequence that `stack`, `beside`, `wrap`, `inside`, `layout`, `at`, and
  `null` cannot be used as CTE names in element position; quoted identifiers
  may remain an escape hatch.
- **`INSIDE ... AT (l, t, r, b)`** introduces a parenthesised 4-tuple, but it
  lives entirely inside the compose rule and does not interact with
  `in_value_list` or subqueries.

## Appendix: operator syntax (rejected)

The obvious ask from patchwork users is an operator form:

```ggsql
COMPOSE (plot1 | plot2) / table1
```

It is rejected, and recorded here so the reasoning doesn't have to be
rediscovered:

- `/` and `|` are live SQL operators (division; bitwise-or or string
  concatenation depending on dialect) — both already appear as tokens in
  `select_body`, `join_condition_expression`, and other expression rules in
  the tree-sitter grammar. Using them for layout creates genuine ambiguity
  in the parts of a query that remain SQL-ish.
- Operators imply a precedence system (does `/` bind tighter than `|`?) that
  users must memorise to predict nesting — patchwork users get this wrong in R
  even with documented S3 dispatch behind it.
- There is no natural slot for modifiers (sizing, alignment, titles) on an
  operator expression; they would have to hang off the operands in ad-hoc
  positions. The clause form absorbs these uniformly via `SETTING`/`TITLE`.
- The ergonomics people actually want from `+`/`|`,`/` are covered by bare
  `COMPOSE` (== `WRAP`) and `STACK`/`BESIDE` — one extra word each.
