//! Table types for ggsql specification
//!
//! Defines the typed `Table` structure that represents parsed `TABULATE`
//! statements, parallel to how `plot` defines `Plot` for `VISUALISE`
//! statements: `source` (from `TABULATE FROM`), `selection` (from
//! `TABULATE`'s own column list), `titles` (from `TABULATE TITLE`), `spans`
//! (from `TABULATE SPAN`), `formats` (from `TABULATE FORMAT`), `facet`
//! (from `TABULATE FACET`), and `summaries` (from `TABULATE SUMMARISE`) are
//! populated so far.

mod facet;
mod layout;
mod spanner;
mod summary;

pub(crate) use facet::{groups_are_woven, resolve_settings as resolve_facet_settings};
pub(crate) use layout::{
    compose_header, create_caption, create_column_labels, create_heading, extract_table_titles,
    move_stub_columns, standardise_hjust, Slot, TableTitles,
};
pub use layout::{TableCell, TableCellKind, TableClass, TableColumn, TableLayout, TableRow};
pub use spanner::Spanner;
pub(crate) use spanner::{create_spanners, reorder_table_columns};
pub(crate) use summary::{parse_template, BinOp, StatExpr, TemplateSegment};
pub use summary::{Summary, SummaryOperation, SummaryScope, SUMMARY_OPERATIONS};

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::params::{
    DefaultParamValue, NumberConstraint, ParamConstraint, ParamDefinition, Parameters,
};
use crate::plot::facet::Facet;
use crate::titles::Titles;
use crate::DataSource;

/// Complete ggsql table specification.
///
/// Parallel to [`crate::Plot`], but for `TABULATE` statements.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Table {
    /// `FROM` source (CTE, table, or file path) from `TABULATE FROM`. Unlike
    /// `Plot`, there are no layers to hold a per-layer source override, so
    /// this is the only place a `TABULATE`'s data source can come from.
    pub source: Option<DataSource>,
    /// Column selection from `TABULATE`'s own column list, right after the
    /// keyword (e.g. `TABULATE bill_len, bill_dep AS Depth`) — mandatory in
    /// the grammar. Defaults to `*` for a `Table` built without the parser.
    pub selection: Vec<SelectionItem>,
    /// Column display labels (from `TABULATE TITLE`). Reuses `titles::Titles`
    /// as-is — the same "name → text, None = suppress" shape applies
    /// unchanged, just keyed by column name instead of aesthetic name. An
    /// empty `Titles` means no overrides at all.
    pub titles: Titles,
    /// Column spanners (from `TABULATE SPAN`), one per `SPAN` clause written
    /// — a query with several `SPAN` clauses produces one `Spanner` each,
    /// not one `Spanner` with several groups (`SPAN` itself never bundles
    /// more than one group per clause).
    pub spans: Vec<Spanner>,
    /// Cell formatting (from `TABULATE FORMAT`), one per `FORMAT` clause
    /// written — same one-clause-per-group model as `spans`.
    pub formats: Vec<Format>,
    /// Row grouping (from `TABULATE FACET`). Only the wrap form is
    /// meaningful for tables; the builder rejects `BY`.
    pub facet: Option<Facet>,
    /// Row summaries (from `TABULATE SUMMARISE`), one per `SUMMARISE` clause
    /// written — same one-clause-per-row model as `formats`.
    pub summaries: Vec<Summary>,
}

/// One item in a TABULATE column selection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SelectionItem {
    /// `*`.
    Wildcard,
    /// A source column. `id` is the dequoted column name; `alias` is the
    /// dequoted `AS` name, if any.
    Column { id: String, alias: Option<String> },
    /// A constant. `value` is the literal verbatim as written (e.g. `'x'`);
    /// `alias` is its dequoted `AS` name, which the grammar requires.
    Constant { value: String, alias: String },
}

impl SelectionItem {
    /// The output column name: the alias when written, else the column's
    /// own name, dequoted. `None` for a wildcard.
    pub fn name(&self) -> Option<&str> {
        match self {
            SelectionItem::Wildcard => None,
            SelectionItem::Column { id, alias } => Some(alias.as_deref().unwrap_or(id)),
            SelectionItem::Constant { alias, .. } => Some(alias),
        }
    }
}

impl Table {
    /// Create a new empty Table.
    pub fn new() -> Self {
        Self {
            source: None,
            selection: vec![SelectionItem::Wildcard],
            titles: Titles::default(),
            spans: Vec::new(),
            formats: Vec::new(),
            facet: None,
            summaries: Vec::new(),
        }
    }
}

impl Default for Table {
    fn default() -> Self {
        Self::new()
    }
}

impl Table {
    /// Expand a SPAN's `OVER` entry that names an earlier spanner's `id`
    /// into that spanner's own columns — `SPAN y OVER x_id, c` (after
    /// `SPAN x_id OVER a, b`) resolves to columns a, b, c for `y`. Only
    /// Duplicates within the expanded columns are dropped, keeping the
    /// first occurrence. Only
    /// genuine typo, is left as a literal string and caught downstream as
    /// an unknown column, the same as any other bad reference.
    ///
    /// Lives here rather than alongside its sibling spanner-resolution
    /// steps in `execute::table::spanner` because it operates on `Spanner`
    /// alone, with no `DataFrame` involved — `validate()` calls it directly
    /// to catch a duplicate id without depending on `execute`.
    pub fn resolve_spanner_ids(&self) -> Result<Vec<Spanner>, String> {
        let mut resolved: Vec<Spanner> = Vec::with_capacity(self.spans.len());
        let mut ids: HashMap<String, usize> = HashMap::new();

        for span in &self.spans {
            // Dedup after id expansion: a repeated column or an id naming
            // already-listed columns would otherwise trip gather_columns.
            let mut seen = std::collections::HashSet::new();
            let columns: Vec<String> = span
                .columns
                .iter()
                .flat_map(|entry| match ids.get(entry) {
                    Some(&idx) => resolved[idx].columns.clone(),
                    None => vec![entry.clone()],
                })
                .filter(|column| seen.insert(column.clone()))
                .collect();

            let mut resolved_span = span.clone();
            resolved_span.columns = columns;

            if ids
                .insert(resolved_span.id.clone(), resolved.len())
                .is_some()
            {
                return Err(format!("Duplicate SPAN id '{}'", resolved_span.id));
            }
            resolved.push(resolved_span);
        }

        Ok(resolved)
    }

    /// Reject columns claimed by two table features at once: a SPAN over a
    /// STUB or FACET column, a FORMAT STUB over a FACET column, or a
    /// SUMMARISE of a STUB or FACET column.
    ///
    /// `resolved_spans` must come from `resolve_spanner_ids`, so every check
    /// compares real column names, never a SPAN id. Needs no DataFrame, so
    /// this runs from both `validate()` and real execution
    /// (`setup_spanners`).
    pub fn validate_boundaries(&self, resolved_spans: &[Spanner]) -> Result<(), String> {
        let stub_columns: Vec<String> = self
            .formats
            .iter()
            .filter(|format| format.target == Some(ColumnSection::Stub))
            .flat_map(|format| &format.columns)
            .flat_map(
                |name| match resolved_spans.iter().find(|span| &span.id == name) {
                    Some(span) => span.columns.clone(),
                    None => vec![name.clone()],
                },
            )
            .collect();

        for (idx, span) in resolved_spans.iter().enumerate() {
            span.validate_boundary(&stub_columns, "stub")
                .map_err(|e| format!("SPAN {}: {}", idx + 1, e))?;
        }
        for (idx, summary) in self.summaries.iter().enumerate() {
            summary
                .validate_boundary(&stub_columns, "stub")
                .map_err(|e| format!("SUMMARISE {}: {}", idx + 1, e))?;
        }

        let Some(facet) = &self.facet else {
            return Ok(());
        };
        let facet_variables = facet.get_variables();
        for (idx, span) in resolved_spans.iter().enumerate() {
            span.validate_boundary(&facet_variables, "facet")
                .map_err(|e| format!("SPAN {}: {}", idx + 1, e))?;
        }
        if let Some(name) = facet_variables.iter().find(|v| stub_columns.contains(v)) {
            return Err(format!("FORMAT STUB cannot target FACET group '{name}'"));
        }
        for (idx, summary) in self.summaries.iter().enumerate() {
            summary
                .validate_boundary(&facet_variables, "facet")
                .map_err(|e| format!("SUMMARISE {}: {}", idx + 1, e))?;
        }

        Ok(())
    }

    /// Validate everything checkable without the query result's schema:
    /// each clause's settings, spanner ids, feature boundaries, and each
    /// `SUMMARISE`'s operation. Column existence is execution's job.
    /// Returns one message per problem found.
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        for (idx, spanner) in self.spans.iter().enumerate() {
            if let Err(e) = spanner.validate() {
                errors.push(format!("SPAN {}: {}", idx + 1, e));
            }
        }
        match self.resolve_spanner_ids() {
            Ok(resolved_spans) => {
                if let Err(e) = self.validate_boundaries(&resolved_spans) {
                    errors.push(e);
                }
            }
            Err(e) => errors.push(e),
        }
        for (idx, format) in self.formats.iter().enumerate() {
            if let Err(e) = format.validate() {
                errors.push(format!("FORMAT {}: {}", idx + 1, e));
            }
        }
        for (idx, summary) in self.summaries.iter().enumerate() {
            if let Err(e) = summary.validate() {
                errors.push(format!("SUMMARISE {}: {}", idx + 1, e));
            }
        }
        if let Err(e) = facet::validate_settings(&self.facet) {
            errors.push(format!("FACET: {}", e));
        }
        errors
    }

    /// Fully resolve this table's spanners for execution: `OVER` ids folded,
    /// setting defaults filled, columns checked against the real schema, and
    /// each `label` overlaid with any `TITLE <id> => ...` entry. Assumes
    /// `Table::validate` already ran (duplicate ids, boundaries, settings).
    pub fn setup_spanners(
        &self,
        titles: &Titles,
        column_names: &[String],
    ) -> Result<Vec<Spanner>, String> {
        let spans = self
            .resolve_spanner_ids()
            .expect("duplicate ids validated by Table::validate");
        for span in &spans {
            span.validate_columns(column_names)?;
        }

        spans
            .into_iter()
            .map(|mut span| {
                span.settings = span
                    .resolve_settings()
                    .expect("settings validated by Table::validate");
                span.apply_titles(titles);
                Ok(span)
            })
            .collect()
    }
}

/// Which section of the table a column belongs to.
///
/// `FORMAT STUB` assigns a column to the table's stub and a `TABULATE
/// FACET` with `place => 'left'` assigns its variables to group stubs;
/// `FORMAT BODY`, or no target identifier at all, leaves columns in the
/// regular body — `Body` is this enum's default for that reason.
/// `GroupStub` is never reachable from a `FORMAT` target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColumnSection {
    #[default]
    Body,
    Stub,
    /// A `TABULATE FACET` variable's column with `place => 'left'`; the
    /// payload is the variable's nesting depth (0 is outermost).
    GroupStub(usize),
}

impl ColumnSection {
    /// Whether this is a stub section (`STUB` or a facet group stub).
    pub fn is_stub(self) -> bool {
        matches!(self, ColumnSection::Stub | ColumnSection::GroupStub(_))
    }

    /// Whether this is a facet group stub section.
    pub fn is_group_stub(self) -> bool {
        matches!(self, ColumnSection::GroupStub(_))
    }

    /// Section ordering for column placement: group stub columns first (by
    /// nesting depth), then STUB, then body.
    pub(crate) fn sort_order(self) -> (usize, usize) {
        match self {
            ColumnSection::GroupStub(depth) => (0, depth),
            ColumnSection::Stub => (1, 0),
            ColumnSection::Body => (2, 0),
        }
    }
}

/// One `FORMAT` clause: cell formatting for a group of columns.
///
/// `settings` is validated against `FORMAT_PARAMS` and resolved into each
/// covered column's `TableCell` properties.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Format {
    /// The columns this FORMAT applies to, in the order written. Empty when
    /// `wildcard` is set.
    pub columns: Vec<String>,
    /// Whether this FORMAT targets every column (`FORMAT *`). Expanded to
    /// concrete column names in `setup_formats`, where the data is known.
    #[serde(default)]
    pub wildcard: bool,
    /// Which section of the table these columns belong to (`BODY` or
    /// `STUB`). `None` — from `FORMAT ANY` or no target identifier — makes
    /// no section claim: it never overrides another target when FORMAT
    /// clauses merge, and resolves to `BODY` in `setup_formats`.
    #[serde(default)]
    pub target: Option<ColumnSection>,
    /// `SETTING` parameters for this FORMAT (e.g. `hjust => 'right'`).
    pub settings: Parameters,
    /// Cell display text from the `LABEL` subclause: value-keyed renames
    /// and suppressions plus the wildcard template, rendered per cell by
    /// [`crate::format::resolve_column_values`]. Same shape as
    /// `Scale::label_spec`.
    #[serde(default, with = "crate::format::label_spec_serde")]
    pub label_spec: zygos::LabelSpec,
}

/// `SETTING` parameters `FORMAT` accepts.
const FORMAT_PARAMS: &[ParamDefinition] = &[
    ParamDefinition {
        name: "hjust",
        // No default: an unset hjust resolves per column in
        // resolve_column_properties — right for a STUB or numeric column,
        // left otherwise.
        default: DefaultParamValue::Null,
        // Both spellings accepted here; resolve_column_properties standardises
        // "centre" to "center" when it builds a column's TableCell properties.
        constraint: ParamConstraint::string_option_or_number(
            &["left", "right", "centre", "center"],
            NumberConstraint::range(0.0, 1.0),
        ),
    },
    ParamDefinition {
        name: "width",
        // No default: an unset width leaves column sizing to the writer,
        // not to a value resolved here.
        default: DefaultParamValue::Null,
        constraint: ParamConstraint::number_with_unit(NumberConstraint::min(0.0), &["px", "%"]),
    },
];

impl Format {
    /// Merge `other` into `self`: `other`'s settings and renames override
    /// per-key, and its target and template replace `self`'s when set.
    pub fn merge(&mut self, other: &Format) {
        if other.target.is_some() {
            self.target = other.target;
        }
        self.settings.extend(other.settings.clone());
        for (key, rename) in other.label_spec.renames() {
            match rename {
                Some(label) => self.label_spec.rename(key.clone(), label),
                None => self.label_spec.suppress(key.clone()),
            };
        }
        if let Some(template) = other.label_spec.template() {
            self.label_spec.set_template(template.source());
        }
    }

    /// Validate everything checkable without the query result's schema:
    /// `settings` against `FORMAT_PARAMS`.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_settings()
    }

    /// Validate `settings` against `FORMAT_PARAMS`.
    pub fn validate_settings(&self) -> Result<(), String> {
        crate::params::validate_parameters(&self.settings, FORMAT_PARAMS, "FORMAT setting")
    }

    /// Each setting's effective value: the user's value if present,
    /// otherwise the `FORMAT_PARAMS` default. Assumes `settings` already
    /// passes validation.
    pub fn with_default_settings(&self) -> Parameters {
        crate::params::with_defaults(&self.settings, FORMAT_PARAMS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn format_with_settings(settings: Parameters) -> Format {
        Format {
            columns: vec!["a".to_string()],
            wildcard: false,
            target: None,
            settings,
            label_spec: zygos::LabelSpec::new(),
        }
    }

    fn labels_with_template(template: &str) -> zygos::LabelSpec {
        let mut spec = zygos::LabelSpec::new();
        spec.set_template(template);
        spec
    }

    #[test]
    fn format_merge_an_unset_template_leaves_the_existing_one() {
        let mut format = Format {
            label_spec: labels_with_template("{:num %.2f}"),
            ..format_with_settings(Parameters::new())
        };
        format.merge(&format_with_settings(Parameters::new()));

        assert_eq!(
            format.label_spec.template().map(|t| t.source()),
            Some("{:num %.2f}")
        );
    }

    #[test]
    fn format_merge_an_explicit_default_template_overrides() {
        let mut format = Format {
            label_spec: labels_with_template("{:num %.2f}"),
            ..format_with_settings(Parameters::new())
        };
        format.merge(&Format {
            label_spec: labels_with_template("{}"),
            ..format_with_settings(Parameters::new())
        });

        assert_eq!(format.label_spec.template().map(|t| t.source()), Some("{}"));
    }

    #[test]
    fn format_merge_an_unset_target_never_overrides() {
        let mut format = Format {
            target: Some(ColumnSection::Stub),
            ..format_with_settings(Parameters::new())
        };
        format.merge(&format_with_settings(Parameters::new()));

        assert_eq!(format.target, Some(ColumnSection::Stub));
    }

    #[test]
    fn format_merge_a_set_target_overrides() {
        let mut format = format_with_settings(Parameters::new());
        format.merge(&Format {
            target: Some(ColumnSection::Stub),
            ..format_with_settings(Parameters::new())
        });

        assert_eq!(format.target, Some(ColumnSection::Stub));
    }

    #[test]
    fn format_validate_settings_accepts_a_string_hjust() {
        let settings = crate::params! { "hjust" => "right" };

        assert!(format_with_settings(settings).validate_settings().is_ok());
    }

    #[test]
    fn format_validate_settings_accepts_a_numeric_hjust() {
        let settings = crate::params! { "hjust" => 0.25 };

        assert!(format_with_settings(settings).validate_settings().is_ok());
    }

    #[test]
    fn format_validate_settings_rejects_an_unrecognized_string() {
        let settings = crate::params! { "hjust" => "up" };

        assert!(format_with_settings(settings).validate_settings().is_err());
    }

    #[test]
    fn format_validate_settings_accepts_a_percent_or_pixel_width() {
        let settings = crate::params! { "width" => "20%" };
        assert!(format_with_settings(settings).validate_settings().is_ok());

        let settings = crate::params! { "width" => "240px" };
        assert!(format_with_settings(settings).validate_settings().is_ok());
    }

    #[test]
    fn validate_prefixes_clause_errors() {
        let mut facet = Facet::new(crate::plot::facet::FacetLayout::Wrap {
            variables: vec!["g".to_string()],
        });
        facet.properties = crate::params! { "bogus" => 1.0 };
        let table = Table {
            summaries: vec![Summary {
                operation: SummaryOperation::Stat("meen".to_string()),
                scope: SummaryScope::Group,
                columns: vec!["a".to_string()],
                settings: Parameters::new(),
            }],
            facet: Some(facet),
            ..Table::new()
        };

        let errors = table.validate();
        assert!(errors
            .iter()
            .any(|e| e.starts_with("SUMMARISE 1: Unknown operation 'meen'")));
        assert!(errors.iter().any(|e| e.starts_with("FACET: ")));
    }

    #[test]
    fn validate_boundaries_rejects_a_span_over_a_stub_column() {
        let table = Table {
            formats: vec![Format {
                columns: vec!["a".to_string()],
                wildcard: false,
                target: Some(ColumnSection::Stub),
                ..format_with_settings(Parameters::new())
            }],
            spans: vec![Spanner {
                id: "S".to_string(),
                label: Some("S".to_string()),
                columns: vec!["a".to_string(), "sales".to_string()],
                settings: Parameters::new(),
            }],
            ..Table::new()
        };

        let resolved = table.resolve_spanner_ids().unwrap();
        let error = table.validate_boundaries(&resolved).unwrap_err();
        assert!(error.contains("cannot include stub column 'a'"));
    }

    #[test]
    fn validate_boundaries_rejects_a_format_stub_naming_a_span_id() {
        // FORMAT STUB naming a SPAN id rather than its columns directly must
        // still be caught: `stub_columns` has to expand "G" into "a"/"b"
        // before comparing, or this collision goes undetected.
        let table = Table {
            formats: vec![Format {
                columns: vec!["G".to_string()],
                wildcard: false,
                target: Some(ColumnSection::Stub),
                ..format_with_settings(Parameters::new())
            }],
            spans: vec![Spanner {
                id: "G".to_string(),
                label: Some("G".to_string()),
                columns: vec!["a".to_string(), "b".to_string()],
                settings: Parameters::new(),
            }],
            ..Table::new()
        };

        let resolved = table.resolve_spanner_ids().unwrap();
        let error = table.validate_boundaries(&resolved).unwrap_err();
        assert!(error.contains("cannot include stub column"));
    }

    #[test]
    fn validate_boundaries_rejects_a_summary_of_a_stub_column() {
        let table = Table {
            formats: vec![Format {
                columns: vec!["a".to_string()],
                wildcard: false,
                target: Some(ColumnSection::Stub),
                ..format_with_settings(Parameters::new())
            }],
            summaries: vec![Summary {
                operation: SummaryOperation::Stat("mean".to_string()),
                columns: vec!["a".to_string()],
                scope: SummaryScope::Grand,
                settings: Parameters::new(),
            }],
            ..Table::new()
        };

        let resolved = table.resolve_spanner_ids().unwrap();
        let error = table.validate_boundaries(&resolved).unwrap_err();
        assert!(error.contains("SUMMARISE 1: cannot summarise stub column 'a'"));
    }

    #[test]
    fn validate_boundaries_rejects_a_summary_of_a_facet_column() {
        let table = Table {
            facet: Some(table_facet(&["a"])),
            summaries: vec![Summary {
                operation: SummaryOperation::Stat("mean".to_string()),
                columns: vec!["a".to_string()],
                scope: SummaryScope::Group,
                settings: Parameters::new(),
            }],
            ..Table::new()
        };

        let resolved = table.resolve_spanner_ids().unwrap();
        let error = table.validate_boundaries(&resolved).unwrap_err();
        assert!(error.contains("SUMMARISE 1: cannot summarise facet column 'a'"));
    }

    fn table_facet(variables: &[&str]) -> crate::plot::facet::Facet {
        crate::plot::facet::Facet {
            layout: crate::plot::facet::FacetLayout::Wrap {
                variables: variables.iter().map(|v| v.to_string()).collect(),
            },
            properties: Parameters::new(),
            resolved: false,
        }
    }

    #[test]
    fn validate_boundaries_rejects_a_span_over_a_facet_column() {
        let table = Table {
            facet: Some(table_facet(&["a"])),
            spans: vec![Spanner {
                id: "S".to_string(),
                label: Some("S".to_string()),
                columns: vec!["a".to_string(), "sales".to_string()],
                settings: Parameters::new(),
            }],
            ..Table::new()
        };

        let resolved = table.resolve_spanner_ids().unwrap();
        let error = table.validate_boundaries(&resolved).unwrap_err();
        assert!(error.contains("cannot include facet column 'a'"));
    }

    #[test]
    fn validate_boundaries_rejects_a_format_stub_targeting_a_facet_column() {
        let table = Table {
            facet: Some(table_facet(&["a"])),
            formats: vec![Format {
                columns: vec!["a".to_string()],
                target: Some(ColumnSection::Stub),
                ..format_with_settings(Parameters::new())
            }],
            ..Table::new()
        };

        let resolved = table.resolve_spanner_ids().unwrap();
        let error = table.validate_boundaries(&resolved).unwrap_err();
        assert!(error.contains("FORMAT STUB cannot target FACET group 'a'"));
    }
}
