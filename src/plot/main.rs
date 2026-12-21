//! Plot types for ggsql specification
//!
//! This module defines the typed Plot structures that represent parsed ggsql queries.
//! The Plot is built from the tree-sitter CST (Concrete Syntax Tree) and provides
//! a more convenient, typed interface for working with ggsql specifications.
//!
//! # Plot Structure
//!
//! ```text
//! Plot
//! ├─ global_mappings: GlobalMapping  (from VISUALISE clause mappings)
//! ├─ source: Option<DataSource>     (optional, from VISUALISE FROM clause)
//! ├─ layers: Vec<Layer>             (1+ LayerNode, one per DRAW clause)
//! ├─ scales: Vec<Scale>             (0+ ScaleNode, one per SCALE clause)
//! ├─ facet: Option<Facet>           (optional, from FACET clause)
//! ├─ project: Option<Projection>    (optional, from PROJECT clause)
//! └─ titles: Titles                 (merged from TITLE clauses)
//! ```

pub use crate::titles::Titles;

use crate::naming;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use super::aesthetic::{is_facet_aesthetic, AestheticContext};

// Re-export input types
pub use super::types::{
    AestheticValue, ArrayElement, ColumnInfo, DataSource, DefaultAestheticValue, Mappings,
    ParameterValue, Schema, SqlExpression,
};

// Re-export Geom and related types from the layer::geom module
pub use super::layer::geom::{
    DefaultAesthetics, DefaultParamValue, Geom, GeomTrait, GeomType, ParamDefinition, StatResult,
};

// Re-export Layer from the layer module
pub use super::layer::Layer;

// Re-export Scale types from the scale module
pub use super::scale::{Scale, ScaleType};

// Re-export Projection types from the projection module
pub use super::projection::{Coord, Projection};

// Re-export Facet types from the facet module
pub use super::facet::{Facet, FacetLayout};

// =============================================================================
// Plot Type
// =============================================================================

/// Complete ggsql visualization specification
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plot {
    /// Global aesthetic mappings (from VISUALISE clause)
    pub global_mappings: Mappings,
    /// FROM source (CTE, table, or file) when using VISUALISE FROM syntax
    pub source: Option<DataSource>,
    /// Visual layers (one per DRAW clause)
    pub layers: Vec<Layer>,
    /// Scale configurations (one per SCALE clause)
    pub scales: Vec<Scale>,
    /// Faceting specification (from FACET clause)
    pub facet: Option<Facet>,
    /// Projection (from PROJECT clause)
    pub project: Option<Projection>,
    /// Text titles (merged from all TITLE clauses)
    #[serde(default)]
    pub titles: Titles,
    /// Aesthetic context for coordinate-specific aesthetic names
    /// Computed from the coord type and facet, used for transformations
    #[serde(skip)]
    pub aesthetic_context: Option<AestheticContext>,
}

// Manual PartialEq implementation (aesthetic_context is derived, not compared)
impl PartialEq for Plot {
    fn eq(&self, other: &Self) -> bool {
        self.global_mappings == other.global_mappings
            && self.source == other.source
            && self.layers == other.layers
            && self.scales == other.scales
            && self.facet == other.facet
            && self.project == other.project
            && self.titles == other.titles
    }
}

impl Plot {
    /// Create a new empty Plot
    pub fn new() -> Self {
        Self {
            global_mappings: Mappings::new(),
            source: None,
            layers: Vec::new(),
            scales: Vec::new(),
            facet: None,
            project: None,
            titles: Titles::default(),
            aesthetic_context: None,
        }
    }

    /// Create a new Plot with the given global mapping
    pub fn with_global_mappings(global_mappings: Mappings) -> Self {
        Self {
            global_mappings,
            source: None,
            layers: Vec::new(),
            scales: Vec::new(),
            facet: None,
            project: None,
            titles: Titles::default(),
            aesthetic_context: None,
        }
    }

    /// Build an aesthetic context from current project and facet settings
    fn build_aesthetic_context(&self) -> AestheticContext {
        let default_position: Vec<String> = vec!["x".to_string(), "y".to_string()];
        let position_names: &[String] = self
            .project
            .as_ref()
            .map(|p| p.aesthetics.as_slice())
            .unwrap_or(&default_position);
        let facet_names: &[&'static str] = self
            .facet
            .as_ref()
            .map(|f| f.layout.user_facet_names())
            .unwrap_or(&[]);
        AestheticContext::new(position_names, facet_names)
    }

    /// Get the aesthetic context, creating a default one if not set
    pub fn get_aesthetic_context(&self) -> AestheticContext {
        self.aesthetic_context
            .clone()
            .unwrap_or_else(|| self.build_aesthetic_context())
    }

    /// Set the aesthetic context based on the current coord and facet
    pub fn initialize_aesthetic_context(&mut self) {
        self.aesthetic_context = Some(self.build_aesthetic_context());
    }

    /// Validate everything checkable without the query result's schema:
    /// the plot has at least one layer, each layer's mappings, SETTING
    /// parameters, and `aggregate` setting, plus the facet's and the
    /// projection's properties.
    /// Column existence is execution's job.
    /// Returns one message per problem found, prefixed with the layer index
    /// or clause name.
    ///
    /// A scale with an explicit type is fully validated; an inferred
    /// type's checks stay at execution.
    pub fn validate(&self) -> Vec<String> {
        let mut errors: Vec<String> = Vec::new();
        if self.layers.is_empty() {
            errors.push("no layers: add a DRAW or PLACE clause".to_string());
        }

        let aesthetic_ctx = self.get_aesthetic_context();
        errors.extend(self.layers.iter().enumerate().flat_map(|(idx, layer)| {
            layer
                .validate(&self.global_mappings, &aesthetic_ctx)
                .into_iter()
                .map(move |e| format!("Layer {}: {}", idx + 1, e))
        }));

        if let Some(facet) = &self.facet {
            // `free` is validated against the coord's position names.
            let names: Vec<&str> = aesthetic_ctx
                .user_position()
                .iter()
                .map(String::as_str)
                .collect();
            errors.extend(
                facet
                    .validate(&names)
                    .into_iter()
                    .map(|e| format!("FACET: {e}")),
            );
        }

        // Facet layout compatibility between the layer mappings and the FACET
        // clause (column without row, row/column under a wrap clause)
        errors.extend(crate::plot::facet::validate_layout(
            &self.layers,
            &self.global_mappings,
            &aesthetic_ctx,
            self.facet.as_ref(),
        ));

        for scale in &self.scales {
            errors.extend(scale.validate(&aesthetic_ctx));
        }

        // Global mappings a layer's geom doesn't support are silently dropped
        // during inheritance, so an unknown name here would vanish without
        // any layer ever reporting it.
        errors.extend(
            self.global_mappings
                .aesthetics
                .keys()
                .filter_map(|name| aesthetic_ctx.check_aesthetic(name)),
        );

        if let Some(project) = &self.project {
            errors.extend(
                project
                    .validate()
                    .into_iter()
                    .map(|e| format!("PROJECT: {e}")),
            );
        }

        errors
    }

    /// Transform all aesthetic keys from user-facing to internal names.
    ///
    /// This should be called after the Plot is fully built and the aesthetic context
    /// is initialized. It transforms:
    /// - Global mappings
    /// - Layer aesthetics
    /// - Layer remappings
    /// - Layer parameters (SETTING aesthetics)
    /// - Scale aesthetics
    /// - Label keys
    pub fn transform_aesthetics_to_internal(&mut self) {
        let ctx = self.get_aesthetic_context();

        // Transform global mappings
        self.global_mappings.transform_to_internal(&ctx);

        // Transform layer aesthetics, remappings, and parameters
        for layer in &mut self.layers {
            layer.mappings.transform_to_internal(&ctx);
            layer.remappings.transform_to_internal(&ctx);

            // Transform parameter keys from user-facing to internal names
            // This ensures position aesthetics in SETTING (e.g., x => 5) become internal (pos1 => 5)
            let original_parameters = std::mem::take(&mut layer.parameters);
            for (param_name, value) in original_parameters {
                let internal_name = ctx
                    .map_user_to_internal(&param_name)
                    .map(|s| s.to_string())
                    .unwrap_or(param_name);

                // Facet aesthetics in SETTING (e.g., `SETTING panel => 'Adelie'`)
                // become literal mappings, just like `MAPPING 'Adelie' AS panel`.
                // This must happen here (before query execution) so the literal
                // is materialized as a constant column that panel computation
                // and scale training can use. MAPPING takes precedence.
                if is_facet_aesthetic(&internal_name)
                    && !layer.mappings.aesthetics.contains_key(&internal_name)
                {
                    layer
                        .mappings
                        .aesthetics
                        .insert(internal_name, AestheticValue::Literal(value));
                    continue;
                }

                layer.parameters.insert(internal_name, value);
            }
        }

        // Transform scale aesthetics
        for scale in &mut self.scales {
            if let Some(internal) = ctx.map_user_to_internal(&scale.aesthetic) {
                scale.aesthetic = internal.to_string();
            }
        }

        // Transform title keys
        let mut transformed = HashMap::new();
        for (key, value) in self.titles.titles.drain() {
            let internal_key = ctx
                .map_user_to_internal(&key)
                .map(|s| s.to_string())
                .unwrap_or(key);
            transformed.insert(internal_key, value);
        }
        self.titles.titles = transformed;
    }

    /// Check if the spec has any layers
    pub fn has_layers(&self) -> bool {
        !self.layers.is_empty()
    }

    /// Get the number of layers
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Find a scale for a specific aesthetic
    pub fn find_scale(&self, aesthetic: &str) -> Option<&Scale> {
        self.scales
            .iter()
            .find(|scale| scale.aesthetic == aesthetic)
    }

    /// Compute aesthetic labels for axes and legends.
    ///
    /// For each aesthetic used in any layer, determines the appropriate label:
    /// - If user specified a label via TITLE clause, use that
    /// - Otherwise, use the primary aesthetic's column name if mapped
    /// - Variant aesthetics (xmin, xmax, xend, ymin, ymax, yend) only set the label if
    ///   no primary aesthetic exists in the layer
    ///
    /// This ensures that:
    /// - Synthetic constant columns (like `__ggsql_const_color_0__`) don't appear as axis/legend titles
    /// - Primary aesthetics always take precedence over variants for labels
    /// - Variant aesthetics can still contribute labels when the primary doesn't exist
    pub fn compute_aesthetic_labels(&mut self) {
        // Get aesthetic context before borrowing titles mutably
        let aesthetic_ctx = self.get_aesthetic_context();

        let titles = &mut self.titles;

        // Two passes: first primaries, then variants
        // This ensures primaries always get priority regardless of HashMap iteration order
        for primaries_only in [true, false] {
            for layer in &self.layers {
                for (aesthetic, value) in &layer.mappings.aesthetics {
                    let primary = aesthetic_ctx
                        .primary_internal_position(aesthetic)
                        .unwrap_or(aesthetic);
                    let is_primary = aesthetic == primary;

                    // First pass: only primaries; second pass: only variants
                    if primaries_only != is_primary {
                        continue;
                    }

                    // Skip if label already set (user-specified or from earlier)
                    if titles.contains(primary) {
                        continue;
                    }

                    if let AestheticValue::Column { name, .. } = value {
                        // Skip synthetic constant columns
                        if naming::is_const_column(name) {
                            continue;
                        }

                        // Use label_name() to get the original column name for display
                        let label_source = value.label_name().unwrap_or(name);

                        // Strip synthetic prefixes from label
                        let column_name = if let Some(stat_name) =
                            naming::extract_stat_name(label_source)
                        {
                            stat_name.to_string()
                        } else if let Some(aes_name) = naming::extract_aesthetic_name(label_source)
                        {
                            aes_name.to_string()
                        } else {
                            label_source.to_string()
                        };

                        titles.titles.insert(primary.to_string(), Some(column_name));
                    }
                }
            }
        }
    }
}

impl Default for Plot {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plot::Parameters;

    #[test]
    fn test_plot_creation() {
        let spec = Plot::new();
        assert!(spec.global_mappings.is_empty());
        assert_eq!(spec.layers.len(), 0);
        assert!(!spec.has_layers());
        assert_eq!(spec.layer_count(), 0);
    }

    #[test]
    fn test_validate_requires_at_least_one_layer() {
        let errors = Plot::new().validate();
        assert!(errors.iter().any(|e| e.contains("no layers")));
    }

    #[test]
    fn test_validate_prefixes_facet_errors() {
        let mut plot = Plot::new();
        let mut facet = Facet::new(FacetLayout::Wrap {
            variables: vec!["g".to_string()],
        });
        facet.properties = crate::params! { "bogus" => 1.0 };
        plot.facet = Some(facet);

        let errors = plot.validate();
        assert!(errors.iter().any(|e| e.starts_with("FACET: ")));
    }

    #[cfg(feature = "spatial")]
    fn named_projection(name: &str, properties: Parameters) -> Projection {
        let coord = Coord::map(name, &properties).unwrap();
        let aesthetics = coord
            .position_aesthetic_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        Projection {
            coord,
            aesthetics,
            properties,
            computed: Parameters::new(),
        }
    }

    #[cfg(feature = "spatial")]
    fn spatial_layer(fill: AestheticValue) -> Layer {
        let mut layer = Layer::new(Geom::spatial());
        layer.mappings.insert("fill", fill);
        layer
    }

    #[cfg(feature = "spatial")]
    fn point_layer() -> Layer {
        let mut layer = Layer::new(Geom::point());
        for (aes, col) in [("pos1", "lon"), ("pos2", "lat"), ("size", "mag")] {
            layer
                .mappings
                .insert(aes, AestheticValue::standard_column(col.to_string()));
        }
        layer
    }

    #[test]
    #[cfg(feature = "spatial")]
    fn test_validate_accepts_the_canonical_map_patterns() {
        // The canonical map patterns: all rely on geometry auto-detection and
        // must pass schema-less validation.

        // Choropleth: user data joined to a world geometry, fill mapping only.
        let mut choropleth = Plot::new();
        choropleth
            .layers
            .push(spatial_layer(AestheticValue::standard_column(
                "revenue".to_string(),
            )));
        let errors = choropleth.validate();
        assert!(errors.is_empty(), "{errors:?}");

        // Point map: null-sentinel fill, named projection.
        let mut point_map = Plot::new();
        point_map.layers = vec![
            spatial_layer(AestheticValue::Literal(crate::plot::ParameterValue::Null)),
            point_layer(),
        ];
        point_map.project = Some(named_projection("natural", Parameters::new()));
        let errors = point_map.validate();
        assert!(errors.is_empty(), "{errors:?}");

        // Orthographic globe with an explicit origin.
        let mut globe = Plot::new();
        globe.layers = vec![
            spatial_layer(AestheticValue::Literal(crate::plot::ParameterValue::Null)),
            point_layer(),
        ];
        let mut properties = Parameters::new();
        properties.insert(
            "origin".to_string(),
            crate::plot::ParameterValue::Array(vec![
                crate::plot::ArrayElement::Number(-165.0),
                crate::plot::ArrayElement::Number(25.0),
            ]),
        );
        globe.project = Some(named_projection("orthographic", properties));
        let errors = globe.validate();
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn test_plot_with_global_mappings() {
        let mut mapping = Mappings::new();
        mapping.insert("x", AestheticValue::standard_column("date"));
        mapping.insert("y", AestheticValue::standard_column("y"));
        let spec = Plot::with_global_mappings(mapping.clone());
        assert_eq!(spec.global_mappings.aesthetics.len(), 2);
        assert!(spec.global_mappings.aesthetics.contains_key("x"));
    }

    #[test]
    fn test_global_mappings_wildcard() {
        let mapping = Mappings::with_wildcard();
        let spec = Plot::with_global_mappings(mapping);
        assert!(spec.global_mappings.wildcard);
    }

    #[test]
    fn test_layer_creation() {
        let layer = Layer::new(Geom::point())
            .with_aesthetic("x".to_string(), AestheticValue::standard_column("date"))
            .with_aesthetic("y".to_string(), AestheticValue::standard_column("revenue"))
            .with_aesthetic("color".to_string(), AestheticValue::Literal("blue".into()));

        assert_eq!(layer.geom, Geom::point());
        assert_eq!(layer.get_column("x"), Some("date"));
        assert_eq!(layer.get_column("y"), Some("revenue"));
        assert!(ParameterValue::is_str(layer.get_literal("color"), "blue"));
        assert!(layer.filter.is_none());
    }

    #[test]
    fn test_layer_with_filter() {
        let filter = SqlExpression::new("year > 2020");
        let layer = Layer::new(Geom::point()).with_filter(filter);
        assert!(layer.filter.is_some());
        assert_eq!(layer.filter.as_ref().unwrap().as_str(), "year > 2020");
    }

    #[test]
    fn test_plot_layer_operations() {
        let mut spec = Plot::new();

        let layer1 = Layer::new(Geom::point());
        let layer2 = Layer::new(Geom::line());

        spec.layers.push(layer1);
        spec.layers.push(layer2);

        assert!(spec.has_layers());
        assert_eq!(spec.layer_count(), 2);
        assert_eq!(spec.layers[0].geom, Geom::point());
        assert_eq!(spec.layers[1].geom, Geom::line());
    }

    #[test]
    fn test_aesthetic_value_display() {
        let column = AestheticValue::standard_column("sales");
        let string_lit = AestheticValue::Literal("blue".into());
        let number_lit = AestheticValue::Literal(3.53.into());
        let bool_lit = AestheticValue::Literal(true.into());

        assert_eq!(format!("{}", column), "sales");
        assert_eq!(format!("{}", string_lit), "'blue'");
        assert_eq!(format!("{}", number_lit), "3.53");
        assert_eq!(format!("{}", bool_lit), "true");
    }

    #[test]
    fn test_geom_display() {
        assert_eq!(format!("{}", Geom::point()), "point");
        assert_eq!(format!("{}", Geom::histogram()), "histogram");
        assert_eq!(format!("{}", Geom::range()), "range");
    }

    // ========================================
    // Mappings Struct Tests
    // ========================================

    #[test]
    fn test_mappings_new() {
        let mappings = Mappings::new();
        assert!(!mappings.wildcard);
        assert!(mappings.aesthetics.is_empty());
        assert!(mappings.is_empty());
    }

    #[test]
    fn test_mappings_with_wildcard() {
        let mappings = Mappings::with_wildcard();
        assert!(mappings.wildcard);
        assert!(mappings.aesthetics.is_empty());
        assert!(!mappings.is_empty()); // wildcard counts as non-empty
    }

    #[test]
    fn test_mappings_insert_and_get() {
        let mut mappings = Mappings::new();
        mappings.insert("x", AestheticValue::standard_column("date"));
        mappings.insert("y", AestheticValue::standard_column("value"));

        assert_eq!(mappings.len(), 2);
        assert!(mappings.contains_key("x"));
        assert!(mappings.contains_key("y"));
        assert!(!mappings.contains_key("color"));

        let x_val = mappings.get("x").unwrap();
        assert_eq!(x_val.column_name(), Some("date"));
    }

    #[test]
    fn test_aesthetic_value_column_constructors() {
        let col = AestheticValue::standard_column("date");
        assert!(!col.is_dummy());
        assert_eq!(col.column_name(), Some("date"));

        let dummy_col = AestheticValue::dummy_column("x");
        assert!(dummy_col.is_dummy());
        assert_eq!(dummy_col.column_name(), Some("x"));
    }

    #[test]
    fn test_aesthetic_value_literal() {
        let lit = AestheticValue::Literal("red".into());
        assert!(!lit.is_dummy());
        assert_eq!(lit.column_name(), None);
    }

    #[test]
    fn test_layer_with_wildcard() {
        let layer = Layer::new(Geom::point()).with_wildcard();
        assert!(layer.mappings.wildcard);
    }

    #[test]
    fn test_geom_aesthetics() {
        // Point geom
        let point = Geom::point().aesthetics();
        assert!(point.is_supported("pos1"));
        assert!(point.is_supported("size"));
        assert!(point.is_supported("shape"));
        assert!(!point.is_supported("linetype"));
        // Both axes are optional - omitted axes become dummy categorical
        // axes (strip plot, or single dot when both omitted + aggregate).
        assert!(point.required().is_empty());

        // Line geom
        let line = Geom::line().aesthetics();
        assert!(line.is_supported("linetype"));
        assert!(line.is_supported("linewidth"));
        assert!(!line.is_supported("size"));
        assert_eq!(line.required(), &["pos1", "pos2"]);

        // Bar geom - optional pos1 and pos2 (stat decides aggregation)
        let bar = Geom::bar().aesthetics();
        assert!(bar.is_supported("fill"));
        assert!(bar.is_supported("pos2")); // Bar accepts optional pos2
        assert!(bar.is_supported("pos1")); // Bar accepts optional pos1
        assert!(bar.is_supported("linewidth"));
        assert!(bar.is_supported("linetype"));
        assert_eq!(bar.required(), &[] as &[&str]); // No required aesthetics

        // Histogram geom
        let histogram = Geom::histogram().aesthetics();
        assert!(histogram.is_supported("linewidth"));
        assert!(histogram.is_supported("linetype"));

        // Text geom - requires label
        let text = Geom::text().aesthetics();
        assert!(text.is_supported("label"));
        assert!(text.is_supported("typeface"));
        assert_eq!(text.required(), &["pos1", "pos2", "label"]);

        // Statistical geoms only require pos1
        assert_eq!(Geom::histogram().aesthetics().required(), &["pos1"]);
        assert_eq!(Geom::density().aesthetics().required(), &["pos1"]);

        // Ribbon requires pos2min/pos2max
        assert_eq!(
            Geom::ribbon().aesthetics().required(),
            &["pos1", "pos2min", "pos2max"]
        );

        // Segment requires both endpoints
        assert_eq!(
            Geom::segment().aesthetics().required(),
            &["pos1", "pos2", "pos1end", "pos2end"]
        );

        // Range requires pos2min, pos2max; pos1 is optional (omit → dummy axis).
        assert_eq!(
            Geom::range().aesthetics().required(),
            &["pos2min", "pos2max"]
        );
    }

    #[test]
    fn test_aesthetic_family_primary_lookup() {
        // Test using AestheticContext for internal aesthetic family lookups
        use crate::plot::aesthetic::AestheticContext;
        let ctx = AestheticContext::from_static(&["x", "y"], &[]);

        // Test that internal variant aesthetics map to their primary
        assert_eq!(ctx.primary_internal_position("pos1"), Some("pos1"));
        assert_eq!(ctx.primary_internal_position("pos1min"), Some("pos1"));
        assert_eq!(ctx.primary_internal_position("pos1max"), Some("pos1"));
        assert_eq!(ctx.primary_internal_position("pos1end"), Some("pos1"));
        assert_eq!(ctx.primary_internal_position("pos2"), Some("pos2"));
        assert_eq!(ctx.primary_internal_position("pos2min"), Some("pos2"));
        assert_eq!(ctx.primary_internal_position("pos2max"), Some("pos2"));
        assert_eq!(ctx.primary_internal_position("pos2end"), Some("pos2"));

        // Material aesthetics return themselves
        assert_eq!(ctx.primary_internal_position("color"), Some("color"));
        assert_eq!(ctx.primary_internal_position("size"), Some("size"));
        assert_eq!(ctx.primary_internal_position("fill"), Some("fill"));

        // User-facing names are not recognized as internal aesthetics
        assert_eq!(ctx.primary_internal_position("x"), None);
        assert_eq!(ctx.primary_internal_position("xmin"), None);
    }

    #[test]
    fn test_compute_labels_from_variant_aesthetics() {
        // Test that variant aesthetics (pos1min, pos1max) can contribute to primary aesthetic labels
        let mut spec = Plot::new();
        let layer = Layer::new(Geom::ribbon())
            .with_aesthetic(
                "pos1min".to_string(),
                AestheticValue::standard_column("lower_bound"),
            )
            .with_aesthetic(
                "pos1max".to_string(),
                AestheticValue::standard_column("upper_bound"),
            )
            .with_aesthetic(
                "pos2min".to_string(),
                AestheticValue::standard_column("y_lower"),
            )
            .with_aesthetic(
                "pos2max".to_string(),
                AestheticValue::standard_column("y_upper"),
            );
        spec.layers.push(layer);

        spec.compute_aesthetic_labels();

        let titles = &spec.titles;
        // First variant encountered sets the label for the primary aesthetic
        // Note: HashMap iteration order may vary, so we just check both pos1 and pos2 have labels
        assert!(
            titles.titles.contains_key("pos1"),
            "pos1 label should be set from pos1min or pos1max"
        );
        assert!(
            titles.titles.contains_key("pos2"),
            "pos2 label should be set from pos2min or pos2max"
        );
    }

    #[test]
    fn test_user_label_overrides_computed() {
        // Test that user-specified labels take precedence over computed labels
        let mut spec = Plot::new();
        let layer = Layer::new(Geom::ribbon())
            .with_aesthetic(
                "pos1min".to_string(),
                AestheticValue::standard_column("lower_bound"),
            )
            .with_aesthetic(
                "pos1max".to_string(),
                AestheticValue::standard_column("upper_bound"),
            )
            .with_aesthetic(
                "pos2min".to_string(),
                AestheticValue::standard_column("y_lower"),
            )
            .with_aesthetic(
                "pos2max".to_string(),
                AestheticValue::standard_column("y_upper"),
            );
        spec.layers.push(layer);

        // Pre-set a user label for pos1
        spec.titles
            .titles
            .insert("pos1".to_string(), Some("Custom X Label".to_string()));

        spec.compute_aesthetic_labels();

        let titles = &spec.titles;
        // User-specified label should be preserved
        assert_eq!(
            titles.titles.get("pos1"),
            Some(&Some("Custom X Label".to_string()))
        );
        // pos2 should still be computed from variants
        assert!(titles.titles.contains_key("pos2"));
    }

    #[test]
    fn test_primary_aesthetic_sets_label_before_variants() {
        // Test that if both primary and variant are mapped, primary takes precedence
        let mut spec = Plot::new();
        let layer = Layer::new(Geom::point())
            .with_aesthetic("pos1".to_string(), AestheticValue::standard_column("date"))
            .with_aesthetic("pos2".to_string(), AestheticValue::standard_column("value"));
        spec.layers.push(layer);

        // Add a second layer with pos1min
        let layer2 = Layer::new(Geom::ribbon())
            .with_aesthetic("pos1".to_string(), AestheticValue::standard_column("date"))
            .with_aesthetic(
                "pos1min".to_string(),
                AestheticValue::standard_column("lower"),
            )
            .with_aesthetic(
                "pos1max".to_string(),
                AestheticValue::standard_column("upper"),
            )
            .with_aesthetic(
                "pos2min".to_string(),
                AestheticValue::standard_column("y_lower"),
            )
            .with_aesthetic(
                "pos2max".to_string(),
                AestheticValue::standard_column("y_upper"),
            );
        spec.layers.push(layer2);

        spec.compute_aesthetic_labels();

        let titles = &spec.titles;
        // First layer's pos1 mapping should win
        assert_eq!(titles.titles.get("pos1"), Some(&Some("date".to_string())));
    }

    #[test]
    fn test_aesthetic_column_prefix_stripped_in_labels() {
        // Test that __ggsql_aes_ prefix is stripped from labels
        // This happens when literals are converted to aesthetic columns
        let mut spec = Plot::new();

        // Simulate a layer where a literal was converted to an aesthetic column
        // e.g., 'red' AS stroke becomes __ggsql_aes_stroke__ column
        // The label should be "stroke" (the aesthetic name extracted from the prefix)
        let layer = Layer::new(Geom::line())
            .with_aesthetic("x".to_string(), AestheticValue::standard_column("date"))
            .with_aesthetic("y".to_string(), AestheticValue::standard_column("value"))
            .with_aesthetic(
                "stroke".to_string(),
                AestheticValue::standard_column(naming::aesthetic_column("stroke")),
            );
        spec.layers.push(layer);

        spec.compute_aesthetic_labels();

        let titles = &spec.titles;
        // The stroke label should be "stroke" (extracted from __ggsql_aes_stroke__)
        assert_eq!(
            titles.titles.get("stroke"),
            Some(&Some("stroke".to_string())),
            "Stroke aesthetic should use 'stroke' as label"
        );
    }

    #[test]
    fn test_non_color_aesthetic_column_keeps_name() {
        // Test that non-color aesthetic columns preserve their name
        let mut spec = Plot::new();

        let layer = Layer::new(Geom::point())
            .with_aesthetic("x".to_string(), AestheticValue::standard_column("date"))
            .with_aesthetic("y".to_string(), AestheticValue::standard_column("value"))
            .with_aesthetic(
                "size".to_string(),
                AestheticValue::standard_column(naming::aesthetic_column("size")),
            );
        spec.layers.push(layer);

        spec.compute_aesthetic_labels();

        let titles = &spec.titles;
        // The size label should be "size", not "color"
        assert_eq!(
            titles.titles.get("size"),
            Some(&Some("size".to_string())),
            "Non-color aesthetic should keep its name"
        );
    }

    // ========================================
    // Title Transformation Tests
    // ========================================

    #[test]
    fn test_title_transform_with_default_project() {
        // TITLE x/y with default cartesian should transform to pos1/pos2
        use crate::plot::projection::Projection;

        let mut spec = Plot::new();
        spec.project = Some(Projection::cartesian());
        spec.titles = Titles {
            titles: HashMap::from([
                ("x".to_string(), Some("X Axis".to_string())),
                ("y".to_string(), Some("Y Axis".to_string())),
            ]),
        };

        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        let titles = &spec.titles;
        assert_eq!(titles.titles.get("pos1"), Some(&Some("X Axis".to_string())));
        assert_eq!(titles.titles.get("pos2"), Some(&Some("Y Axis".to_string())));
        assert!(!titles.titles.contains_key("x"));
        assert!(!titles.titles.contains_key("y"));
    }

    #[test]
    fn test_title_transform_with_flipped_project() {
        // TITLE x/y with PROJECT y, x TO cartesian should swap the mappings
        use crate::plot::projection::{Coord, Projection};

        let mut spec = Plot::new();
        // PROJECT y, x TO cartesian means y maps to pos1, x maps to pos2
        spec.project = Some(Projection {
            coord: Coord::cartesian(),
            aesthetics: vec!["y".to_string(), "x".to_string()],
            properties: Parameters::new(),
            computed: Parameters::new(),
        });
        spec.titles = Titles {
            titles: HashMap::from([
                ("x".to_string(), Some("Category".to_string())),
                ("y".to_string(), Some("Value".to_string())),
            ]),
        };

        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        let titles = &spec.titles;
        // x maps to pos2 (second position), y maps to pos1 (first position)
        assert_eq!(titles.titles.get("pos1"), Some(&Some("Value".to_string())));
        assert_eq!(
            titles.titles.get("pos2"),
            Some(&Some("Category".to_string()))
        );
    }

    #[test]
    fn test_title_transform_with_polar_project() {
        // TITLE angle/radius with polar should transform to pos1/pos2
        use crate::plot::projection::{Coord, Projection};

        let mut spec = Plot::new();
        spec.project = Some(Projection {
            coord: Coord::polar(),
            aesthetics: vec!["angle".to_string(), "radius".to_string()],
            properties: Parameters::new(),
            computed: Parameters::new(),
        });
        spec.titles = Titles {
            titles: HashMap::from([
                ("angle".to_string(), Some("Angle".to_string())),
                ("radius".to_string(), Some("Distance".to_string())),
            ]),
        };

        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        let titles = &spec.titles;
        assert_eq!(titles.titles.get("pos1"), Some(&Some("Angle".to_string())));
        assert_eq!(
            titles.titles.get("pos2"),
            Some(&Some("Distance".to_string()))
        );
    }

    #[test]
    fn test_title_transform_preserves_material() {
        // TITLE main/color should be preserved unchanged
        use crate::plot::projection::Projection;

        let mut spec = Plot::new();
        spec.project = Some(Projection::cartesian());
        spec.titles = Titles {
            titles: HashMap::from([
                ("main".to_string(), Some("My Chart".to_string())),
                ("color".to_string(), Some("Category".to_string())),
                ("x".to_string(), Some("X Axis".to_string())),
            ]),
        };

        spec.initialize_aesthetic_context();
        spec.transform_aesthetics_to_internal();

        let titles = &spec.titles;
        // Material labels should remain unchanged
        assert_eq!(
            titles.titles.get("main"),
            Some(&Some("My Chart".to_string()))
        );
        assert_eq!(
            titles.titles.get("color"),
            Some(&Some("Category".to_string()))
        );
        // Position label should be transformed
        assert_eq!(titles.titles.get("pos1"), Some(&Some("X Axis".to_string())));
    }
}
