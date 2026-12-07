# Changelog

## 0.6.0 - 2026-12-07

- The extension now registers a ggsql data importer, so dragging a
  csv/tsv/parquet/json file into Positron offers to generate the ggsql code
  that loads it into a table, including any filters and sorts shown in the
  Data Explorer (#536).
- The extension now registers a bundled agent skill, so agents automatically
  discover how to write and run ggsql queries (#536).
- In a Positron console, a query result can be opened in the Data Explorer
  from an "Open in Data Explorer" link under its table, with sorting,
  filtering, profiles, export and Convert to Code.

## 0.5.2 - 2026-09-11

- No user facing changes.

## 0.5.1 - 2026-09-11

- No user facing changes.

## 0.5.0 - 2026-09-10

- The extension now ships the `ggsql-jupyter` kernel, so installing it is enough
  to run queries in Positron. It is the default, and is offered alongside every
  ggsql kernel found on this machine — a Jupyter kernelspec, a native install,
  one on `PATH`, or the path in `ggsql.kernelPath`.
- Each runtime is named for the version its kernel reports, as in `ggsql 0.4.1`,
  with the kernels that are not the bundled one qualified by where they came
  from: `ggsql 0.4.1 (System)`.
- Fixed: no ggsql runtime is offered when no kernel can be found, rather than one
  that fails at session start with `KS-19: Kernel path not found`.
- The bundled kernel is run before it is offered, and the kernels installed on
  the machine remain available when it does not start. If nothing on the machine
  can run, the extension points at the install instructions once rather than
  offering a runtime that fails at session start.

## 0.3.2

- Improved configuration options shown in Positron Connection pane for sqlite
and Snowflake ODBC connections (#421)

## 0.3.0

- Add cell delimiters and code lens actions when running in Positron (#366)

## 0.2.1 - 0.2.7

- Switch macOS installer from .dmg to .pkg
- Install ODBC in release GHA workflows (#317)

## 0.2.0

Alpha release.

- Fix implicit mapping (#280)
- Minor grammar edit (#283)
- Finish Get started section (#274)
- Manage ggsql kernel spec in Positron extension (#277)
- Add animated linecharts to the background (#275)
- Fix: global mappings silently dropped for stat geom aesthetics (#284)
- Unify rule and linear layers (#252)
- Send the ggsql REST binary to Valhalla (#286)
- Add watermark icon to interactive editor (#279)
- Ridgeline plot (#242)
- Treat violin `side = 'both'` case correctly (#288)
- (Non)Position aesthetics name formatting (#241)
- Initial ODBC reader & integration with Positron connections pane and data viewer (#282)
- Fix typo in pseudo_log description (#294)
- Positron: improve execution of ggsql code (#296)
- PLACE layers distinguish arrays for aesthetics vs arrays for parameters (#299)
- Support multi-line text labels by splitting on newlines (#301)
- Allow setting titles to null in LABEL (#302)
- Boxplot width always uses bandwidth-expression instead of band (#291)
- Variable width/color/opacity lines (#298)
- Use 'transformation' rather than 'transform' for noun usage (#295)
- Make sure syntax is current (#201)
- Additional gallery examples (#293)
- Improve legends when using line/path with `linewidth` (#308)
- Add Quarto option to generate documentation for LLMs (#305)
- Fix global mappings and aesthetic aliases in validation (#306)
- Fix donuts (#309)
- Proper bindings to rust library in R package (#281)
- Move R package to own repo (#313)
- Use parentheses for lists in grammar (#312)
- Fix live editor output (#314)
- Polish validation (#311)

## 0.1.9

Pre-alpha release.

- Improvements to website (#225, #247, #260, #261, #263)
- Add bidirectionality to layers (#183)
- Text layer (#155)
- Rectangles (#168)
- Fix: remove invalid `stack` property from secondary position channels (#237)
- Update color palettes (#198)
- Annotations (#172)
- Smooth layer (#223)
- Validate mapping (#230)
- Change dimension name to angle (#243)
- Add input validation (#235)
- CI: Audit node packages, update ESLint & uri-js, update Node in workflows (#246)
- Allow for using other readers in ggsql cli (#251)
- Fix: compute position stacking per-facet-panel instead of globally (#245)
- Add logo and update README.md for the VSCode/Positron extension (#255)
- Fix warnings/errors in wasm sysroot (#253)
- Universal query for place (#249)
- Tweaks to avoid cache rate limit (#258, #266, #267, #273)
- Various rect fixes (#262)
- Last batch of housekeeping (#265)
- Add code links to docs (#269)

## 0.1.8

- Initial pre-alpha release.

## 0.1.1

- Rename the WITH clause to DRAW

## 0.1.0

- Initial release of ggsql syntax highlighting
- Complete TextMate grammar for ggsql language
- Support for SQL keywords (SELECT, FROM, WHERE, JOIN, WITH, etc.)
- Support for ggsql visualization clauses:
  - VISUALISE/VISUALIZE AS statements
  - WITH clause with geom types (point, line, bar, area, histogram, etc.)
  - SCALE clause with scale types (linear, log10, date, viridis, etc.)
  - PROJECT clause with projection types (cartesian, polar, flip)
  - FACET clause (WRAP, BY with scale options)
  - LABEL clause (title, subtitle, axis labels, caption)
  - THEME clause (minimal, classic, dark, etc.)
- Aesthetic name highlighting (x, y, color, fill, size, shape, etc.)
- String and number literal highlighting
- Comment support (line comments `--` and block comments `/* */`)
- Bracket matching and auto-closing for `()`, `[]`, `{}`, `''`, `""`
- File extension associations: `.ggsql`, `.ggsql.sql` and `.gsql`.
- Language configuration for proper editor behavior
- Comprehensive README with examples and usage instructions
- Syntax highlighting for all ggsql constructs
- Compatible with all VSCode color themes
- Auto-closing pairs for quotes and brackets
- Comment toggling with keyboard shortcuts
- Word pattern configuration for proper word selection
