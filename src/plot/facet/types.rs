//! Facet types for ggsql visualization specifications
//!
//! This module defines faceting configuration for small multiples.

use crate::plot::types::{DefaultParamValue, ParamConstraint, ParamDefinition, Parameters};
use crate::plot::{Layer, Mappings, ParameterValue};
use serde::{Deserialize, Serialize};

/// Check facet layout compatibility between the layer mappings and the FACET
/// clause: `column` (facet2) without `row` (facet1), or row/column mappings
/// under a wrap FACET clause.
/// Runs when no FACET clause exists too, since the first rule fires exactly then.
pub(crate) fn validate_layout(
    layers: &[Layer],
    global_mappings: &Mappings,
    aesthetic_ctx: &crate::plot::AestheticContext,
    facet: Option<&Facet>,
) -> Vec<String> {
    // Aesthetic names are internal by now: panel → facet1, row → facet1,
    // column → facet2. facet1 + facet2 together mean a grid (row AND column).
    // A wildcard expands to position/material aesthetics only, so facet1/facet2
    // keys are always explicit mappings, on wildcard layers included.
    let mut has_facet1 = false;
    let mut has_facet2 = false;
    for layer in layers.iter() {
        // Annotation layers carry no facet aesthetics: execution skips them
        // when merging global mappings, and their promoted SETTINGs are
        // position/required/array only.
        if layer.is_annotation() {
            continue;
        }
        let merged = layer.with_global_mappings(global_mappings, aesthetic_ctx);
        has_facet1 = has_facet1 || merged.mappings.aesthetics.contains_key("facet1");
        has_facet2 = has_facet2 || merged.mappings.aesthetics.contains_key("facet2");
    }

    let mut errors = Vec::new();
    if has_facet2 && !has_facet1 {
        errors.push(
            "Grid facet layout requires both 'row' and 'column' aesthetics. Missing: 'row'"
                .to_string(),
        );
    }
    if let Some(facet) = facet {
        if facet.is_wrap() && has_facet2 {
            errors.push(
                "FACET clause uses Wrap layout, but layer mappings use 'row'/'column' (Grid layout). \
                 Remove FACET clause to infer Grid layout, or use 'panel' aesthetic instead."
                    .to_string(),
            );
        }
        // A grid FACET clause with only facet1 is fine: the row mapping is used.
    }
    errors
}

/// Faceting specification (from FACET clause)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Facet {
    /// Layout type: wrap or grid
    pub layout: FacetLayout,
    /// Properties from SETTING clause (e.g., scales, ncol, missing)
    /// After resolution, includes validated and defaulted values
    #[serde(default)]
    pub properties: Parameters,
    /// Whether properties have been resolved (validated and defaults applied)
    #[serde(skip, default)]
    pub resolved: bool,
}

/// Facet variable layout specification
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FacetLayout {
    /// FACET variables (wrap layout)
    Wrap { variables: Vec<String> },
    /// FACET row BY column (grid layout)
    Grid {
        row: Vec<String>,
        column: Vec<String>,
    },
}

impl Facet {
    /// Create a new Facet with the given layout
    ///
    /// Properties start empty and unresolved. Call `resolve_properties` after
    /// data is available to validate and apply defaults.
    pub fn new(layout: FacetLayout) -> Self {
        Self {
            layout,
            properties: Parameters::new(),
            resolved: false,
        }
    }

    /// Get all variables used for faceting
    ///
    /// Returns all column names that will be used to split the data into facets.
    /// For Wrap facets, returns the variables list.
    /// For Grid facets, returns combined rows and columns variables.
    pub fn get_variables(&self) -> Vec<String> {
        self.layout.get_variables()
    }

    /// Check if this is a wrap layout facet
    pub fn is_wrap(&self) -> bool {
        self.layout.is_wrap()
    }

    /// Check if this is a grid layout facet
    pub fn is_grid(&self) -> bool {
        self.layout.is_grid()
    }

    /// Validate everything checkable without the data: property names and
    /// value shapes against this layout's defaults, the wrap-only restriction
    /// on ncol/nrow, and `free` against the coord's position names.
    /// Resolving ncol/nrow to a concrete value needs the data and is
    /// execution's job. Returns one message per problem found.
    pub fn validate(&self, position_names: &[&str]) -> Vec<String> {
        let mut errors = Vec::new();

        // ncol/nrow are wrap-only: on grid facets they get a targeted error
        // and are hidden from validate_parameters, which would also report
        // them as unknown.
        let defaults = self.layout.default_properties();
        let mut known = self.properties.clone();
        for key in ["ncol", "nrow"] {
            if self.properties.contains_key(key) && !defaults.iter().any(|p| p.name == key) {
                errors.push(format!(
                    "Setting '{key}' is only allowed for 1 dimensional facets, not 2 dimensional facets"
                ));
                known.remove(key);
            }
        }

        if let Err(e) = crate::params::validate_parameters(&known, defaults, "FACET setting") {
            errors.push(e);
        }

        if let Err(e) = super::resolve::validate_free_property(&self.properties, position_names) {
            errors.push(e);
        }

        // ncol and nrow are mutually exclusive; an explicit null counts as absent.
        if self.is_wrap() {
            let ncol = self.properties.get("ncol").and_then(|v| v.as_number());
            let nrow = self.properties.get("nrow").and_then(|v| v.as_number());
            if ncol.is_some() && nrow.is_some() {
                errors.push(
                    "'ncol' and 'nrow' cannot both be specified. Use one or the other.".to_string(),
                );
            }
        }

        errors
    }

    /// Whether the given position aesthetic has free (independent) scales.
    ///
    /// Accepts internal position names and their variants:
    /// `"pos1"`, `"pos1min"`, `"pos1end"`, `"pos2"`, `"pos2max"`, `"pos3"`, etc.
    pub fn is_free(&self, aesthetic: &str) -> bool {
        use crate::plot::ArrayElement;
        let Some(ParameterValue::Array(arr)) = self.properties.get("free") else {
            return false;
        };
        for (idx, prefix) in ["pos1", "pos2", "pos3"].iter().enumerate() {
            if aesthetic.starts_with(prefix) {
                return matches!(arr.get(idx), Some(ArrayElement::Boolean(true)));
            }
        }
        false
    }
}

impl FacetLayout {
    /// Get all variables used for faceting
    ///
    /// Returns all column names that will be used to split the data into facets.
    /// For Wrap facets, returns the variables list.
    /// For Grid facets, returns combined row and column variables.
    pub fn get_variables(&self) -> Vec<String> {
        match self {
            FacetLayout::Wrap { variables } => variables.clone(),
            FacetLayout::Grid { row, column } => {
                let mut vars = row.clone();
                vars.extend(column.iter().cloned());
                vars
            }
        }
    }

    /// Check if this is a wrap layout
    pub fn is_wrap(&self) -> bool {
        matches!(self, FacetLayout::Wrap { .. })
    }

    /// Check if this is a grid layout
    pub fn is_grid(&self) -> bool {
        matches!(self, FacetLayout::Grid { .. })
    }

    /// Get variable names mapped to their user-facing aesthetic names.
    ///
    /// Returns tuples of (column_name, aesthetic_name):
    /// - Wrap: [("region", "panel")]
    /// - Grid: [("region", "row"), ("year", "column")]
    ///
    /// Note: These are user-facing names. Use AestheticContext to transform
    /// to internal names (facet1, facet2) after context initialization.
    pub fn get_aesthetic_mappings(&self) -> Vec<(&str, &'static str)> {
        let user_names = self.user_facet_names();
        match self {
            FacetLayout::Wrap { variables } => variables
                .iter()
                .map(|v| (v.as_str(), user_names[0]))
                .collect(),
            FacetLayout::Grid { row, column } => {
                let mut result: Vec<(&str, &'static str)> =
                    row.iter().map(|v| (v.as_str(), user_names[0])).collect();
                result.extend(column.iter().map(|v| (v.as_str(), user_names[1])));
                result
            }
        }
    }

    /// Get the user-facing facet aesthetic names for this layout.
    ///
    /// Used by AestheticContext for user↔internal mapping:
    /// - Wrap: ["panel"] → maps to "facet1" internally
    /// - Grid: ["row", "column"] → maps to "facet1", "facet2" internally
    pub fn user_facet_names(&self) -> &'static [&'static str] {
        match self {
            FacetLayout::Wrap { .. } => &["panel"],
            FacetLayout::Grid { .. } => &["row", "column"],
        }
    }

    /// Get the internal facet aesthetic names for this layout.
    ///
    /// Returns: "facet1" for wrap, "facet1" and "facet2" for grid.
    /// Use this after aesthetic transformation has occurred.
    pub fn internal_facet_names(&self) -> Vec<String> {
        match self {
            FacetLayout::Wrap { .. } => vec!["facet1".to_string()],
            FacetLayout::Grid { .. } => vec!["facet1".to_string(), "facet2".to_string()],
        }
    }

    /// Get variable names mapped to their internal aesthetic names.
    ///
    /// Returns tuples of (column_name, internal_aesthetic_name):
    /// - Wrap: [("region", "facet1")]
    /// - Grid: [("region", "facet1"), ("year", "facet2")]
    ///
    /// Use this after aesthetic transformation has occurred.
    pub fn get_internal_aesthetic_mappings(&self) -> Vec<(&str, String)> {
        let internal_names = self.internal_facet_names();
        match self {
            FacetLayout::Wrap { variables } => variables
                .iter()
                .map(|v| (v.as_str(), internal_names[0].clone()))
                .collect(),
            FacetLayout::Grid { row, column } => {
                let mut result: Vec<(&str, String)> = row
                    .iter()
                    .map(|v| (v.as_str(), internal_names[0].clone()))
                    .collect();
                result.extend(
                    column
                        .iter()
                        .map(|v| (v.as_str(), internal_names[1].clone())),
                );
                result
            }
        }
    }

    /// Returns the default properties for this facet layout type.
    ///
    /// Wrap facets support: free, ncol, nrow, missing
    /// Grid facets support: free, missing
    pub fn default_properties(&self) -> &'static [ParamDefinition] {
        /// Valid values for the missing property
        const MISSING_VALUES: &[&str] = &["repeat", "null"];

        match self {
            FacetLayout::Wrap { .. } => {
                const WRAP_PARAMS: &[ParamDefinition] = &[
                    ParamDefinition {
                        name: "free",
                        default: DefaultParamValue::Null,
                        constraint: ParamConstraint::string_or_string_array_unconstrained(), // Membership checked separately: accepted values are coord-dependent
                    },
                    ParamDefinition {
                        name: "ncol",
                        default: DefaultParamValue::Null, // Computed from data
                        constraint: ParamConstraint::count(1.0),
                    },
                    ParamDefinition {
                        name: "nrow",
                        default: DefaultParamValue::Null,
                        constraint: ParamConstraint::count(1.0),
                    },
                    ParamDefinition {
                        name: "missing",
                        default: DefaultParamValue::String("repeat"),
                        constraint: ParamConstraint::string_option(MISSING_VALUES),
                    },
                ];
                WRAP_PARAMS
            }
            FacetLayout::Grid { .. } => {
                const GRID_PARAMS: &[ParamDefinition] = &[
                    ParamDefinition {
                        name: "free",
                        default: DefaultParamValue::Null,
                        constraint: ParamConstraint::string_or_string_array_unconstrained(), // Membership checked separately: accepted values are coord-dependent
                    },
                    ParamDefinition {
                        name: "missing",
                        default: DefaultParamValue::String("repeat"),
                        constraint: ParamConstraint::string_option(MISSING_VALUES),
                    },
                ];
                GRID_PARAMS
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plot::ArrayElement;

    fn facet_with_free(free: Vec<bool>) -> Facet {
        let mut f = Facet::new(FacetLayout::Wrap {
            variables: vec!["g".to_string()],
        });
        f.properties.insert(
            "free".to_string(),
            ParameterValue::Array(free.into_iter().map(ArrayElement::Boolean).collect()),
        );
        f
    }

    #[test]
    fn validate_reports_grid_ncol_once() {
        // The wrap-only check reports ncol on a grid facet; the unknown-setting
        // check must not repeat it under a generic message.
        let mut f = Facet::new(FacetLayout::Grid {
            row: vec!["r".to_string()],
            column: vec!["c".to_string()],
        });
        f.properties.insert("ncol".to_string(), 2.0.into());

        let errors = f.validate(&["x", "y"]);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("only allowed for 1 dimensional"));
    }

    #[test]
    fn is_free_checks_position_and_variants() {
        let f = facet_with_free(vec![true, false]);
        assert!(f.is_free("pos1"));
        assert!(f.is_free("pos1min"));
        assert!(f.is_free("pos1end"));
        assert!(!f.is_free("pos2"));
        assert!(!f.is_free("pos2max"));
    }

    #[test]
    fn is_free_returns_false_for_material_aesthetics() {
        let f = facet_with_free(vec![true, true]);
        assert!(!f.is_free("color"));
        assert!(!f.is_free("fill"));
    }

    #[test]
    fn is_free_returns_false_without_free_property() {
        let f = Facet::new(FacetLayout::Wrap {
            variables: vec!["g".to_string()],
        });
        assert!(!f.is_free("pos1"));
        assert!(!f.is_free("pos2"));
    }

    fn point_layer_with(aesthetics: &[&str]) -> Layer {
        let mut layer = Layer::new(crate::plot::Geom::point());
        for name in aesthetics {
            layer.mappings.insert(
                *name,
                crate::plot::AestheticValue::standard_column("c".to_string()),
            );
        }
        layer
    }

    #[test]
    fn validate_layout_rejects_column_without_row() {
        let ctx = crate::plot::AestheticContext::from_static(&["x", "y"], &["row", "column"]);
        let layer = point_layer_with(&["pos1", "pos2", "facet2"]);

        let errors = validate_layout(&[layer], &Mappings::new(), &ctx, None);
        assert!(errors
            .iter()
            .any(|e| e.contains("requires both 'row' and 'column'")));
    }

    #[test]
    fn validate_layout_rejects_column_without_row_on_a_wildcard_layer() {
        // The wildcard flag must not hide the layer's explicit facet mappings.
        let ctx = crate::plot::AestheticContext::from_static(&["x", "y"], &["row", "column"]);
        let mut layer = point_layer_with(&["facet2"]);
        layer.mappings.wildcard = true;

        let errors = validate_layout(&[layer], &Mappings::new(), &ctx, None);
        assert!(errors
            .iter()
            .any(|e| e.contains("requires both 'row' and 'column'")));
    }

    #[test]
    fn validate_layout_accepts_row_and_column_on_a_wildcard_layer() {
        let ctx = crate::plot::AestheticContext::from_static(&["x", "y"], &["row", "column"]);
        let mut layer = point_layer_with(&["facet1", "facet2"]);
        layer.mappings.wildcard = true;

        let errors = validate_layout(&[layer], &Mappings::new(), &ctx, None);
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn validate_layout_rejects_column_on_a_wildcard_layer_under_a_wrap_clause() {
        let ctx = crate::plot::AestheticContext::from_static(&["x", "y"], &["panel"]);
        let mut layer = point_layer_with(&["facet1", "facet2"]);
        layer.mappings.wildcard = true;
        let facet = Facet::new(FacetLayout::Wrap {
            variables: vec!["g".to_string()],
        });

        let errors = validate_layout(&[layer], &Mappings::new(), &ctx, Some(&facet));
        assert!(errors.iter().any(|e| e.contains("Wrap layout")));
    }

    #[test]
    fn validate_layout_ignores_annotation_layers() {
        // Execution never merges global mappings into annotation layers, so a
        // global facet mapping with only annotation layers to carry it infers
        // no grid.
        let ctx = crate::plot::AestheticContext::from_static(&["x", "y"], &["row", "column"]);
        let mut layer = point_layer_with(&[]);
        layer.source = Some(crate::plot::DataSource::Annotation);
        let mut globals = Mappings::new();
        globals.insert(
            "facet2",
            crate::plot::AestheticValue::standard_column("c".to_string()),
        );

        let errors = validate_layout(&[layer], &globals, &ctx, None);
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn validate_layout_rejects_row_column_mappings_under_a_wrap_clause() {
        let ctx = crate::plot::AestheticContext::from_static(&["x", "y"], &["panel"]);
        let layer = point_layer_with(&["pos1", "pos2", "facet1", "facet2"]);
        let facet = Facet::new(FacetLayout::Wrap {
            variables: vec!["g".to_string()],
        });

        let errors = validate_layout(&[layer], &Mappings::new(), &ctx, Some(&facet));
        assert!(errors.iter().any(|e| e.contains("Wrap layout")));
    }
}
