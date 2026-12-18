//! Layer type for ggsql visualization layers
//!
//! This module defines the Layer struct and related types for representing
//! a single visualization layer (from DRAW clause) in a ggsql specification.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

// Geom is a submodule of layer
pub mod geom;

// Orientation is a submodule of layer
pub mod orientation;

// Position is a submodule of layer
pub mod position;

// Re-export orientation functions and constants
pub use orientation::is_transposed;

// Re-export geom types for convenience
pub use geom::{
    DefaultAesthetics, DefaultParamValue, Geom, GeomTrait, GeomType, ParamDefinition, StatResult,
};

// Re-export position types for convenience
pub use position::{Position, PositionTrait, PositionType};

use crate::{
    plot::{
        is_facet_aesthetic, parse_position,
        types::{AestheticValue, DataSource, Mappings, ParameterValue, Parameters, SqlExpression},
    },
    AestheticContext,
};

/// A single visualization layer (from DRAW clause)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    /// Geometric object type
    pub geom: Geom,
    /// Position adjustment for overlapping elements
    pub position: Position,
    /// All aesthetic mappings combined from multiple sources:
    ///
    /// 1. **MAPPING clause** (from query, highest precedence):
    ///    - Column references: `date AS x` → `AestheticValue::Column`
    ///    - Literals: `'foo' AS color` → `AestheticValue::Literal` (converted to Column during execution)
    ///
    /// 2. **SETTING clause** (from query, second precedence):
    ///    - Added during execution via `resolve_aesthetics()`
    ///    - Stored as `AestheticValue::Literal`
    ///
    /// 3. **Geom defaults** (lowest precedence):
    ///    - Added during execution via `resolve_aesthetics()`
    ///    - Stored as `AestheticValue::Literal`
    ///
    /// **Important distinction for scale application**:
    /// - Query literals (`MAPPING 'foo' AS color`) are converted to columns during query execution
    ///   via `build_layer_select_list()`, becoming `AestheticValue::Column` before reaching writers.
    ///   These columns can have scales applied.
    /// - SETTING/defaults remain as `AestheticValue::Literal` and render as constant values
    ///   without scale transformations.
    pub mappings: Mappings,
    /// Stat remappings (from REMAPPING clause): stat_name → aesthetic
    /// Maps stat-computed columns (e.g., "count") to aesthetic channels (e.g., "y")
    pub remappings: Mappings,
    /// Geom parameters (not aesthetic mappings)
    pub parameters: Parameters,
    /// Optional data source for this layer (from MAPPING ... FROM)
    pub source: Option<DataSource>,
    /// Optional filter expression for this layer (from FILTER clause)
    pub filter: Option<SqlExpression>,
    /// Optional ORDER BY expression for this layer
    pub order_by: Option<SqlExpression>,
    /// Columns for grouping/partitioning (from PARTITION BY clause)
    pub partition_by: Vec<String>,
    /// Key for this layer's data in the datamap (set during execution).
    /// Defaults to `None`. Set to `__ggsql_layer_<idx>__` during execution,
    /// but may point to another layer's data when queries are deduplicated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_key: Option<String>,
    /// Adjusted width after position adjustment (e.g., for dodged bars).
    /// Set during execution by position::apply_position_adjustments().
    /// Writers can use this to know the actual element width after dodging.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adjusted_width: Option<f64>,
}

impl Layer {
    /// Create a new layer with the given geom
    pub fn new(geom: Geom) -> Self {
        Self {
            geom,
            position: Position::default(),
            mappings: Mappings::new(),
            remappings: Mappings::new(),
            parameters: Parameters::new(),
            source: None,
            filter: None,
            order_by: None,
            partition_by: Vec::new(),
            data_key: None,
            adjusted_width: None,
        }
    }

    /// Set the position adjustment
    pub fn with_position(mut self, position: Position) -> Self {
        self.position = position;
        self
    }

    /// Set the filter expression
    pub fn with_filter(mut self, filter: SqlExpression) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Set the ORDER BY expression
    pub fn with_order_by(mut self, order: SqlExpression) -> Self {
        self.order_by = Some(order);
        self
    }

    /// Set the data source for this layer
    pub fn with_source(mut self, source: DataSource) -> Self {
        self.source = Some(source);
        self
    }

    /// Add an aesthetic mapping
    pub fn with_aesthetic(mut self, aesthetic: impl Into<String>, value: AestheticValue) -> Self {
        self.mappings.insert(aesthetic, value);
        self
    }

    /// Set the wildcard flag
    pub fn with_wildcard(mut self) -> Self {
        self.mappings.wildcard = true;
        self
    }

    /// Add a parameter
    pub fn with_parameter(mut self, parameter: String, value: ParameterValue) -> Self {
        self.parameters.insert(parameter, value);
        self
    }

    /// Set the partition columns for grouping
    pub fn with_partition_by(mut self, columns: Vec<String>) -> Self {
        self.partition_by = columns;
        self
    }

    /// Get a column reference from an aesthetic, if it's mapped to a column
    pub fn get_column(&self, aesthetic: &str) -> Option<&str> {
        match self.mappings.get(aesthetic) {
            Some(AestheticValue::Column { name, .. }) => Some(name),
            _ => None,
        }
    }

    /// Get a literal value from an aesthetic, if it's mapped to a literal
    pub fn get_literal(&self, aesthetic: &str) -> Option<&ParameterValue> {
        match self.mappings.get(aesthetic) {
            Some(AestheticValue::Literal(lit)) => Some(lit),
            _ => None,
        }
    }

    /// Validate layer aesthetic mappings.
    ///
    /// Performs three checks:
    /// 1. All required aesthetics are present
    /// 2. Position requirements allow bidirectional satisfaction (handles orientation flipping)
    /// 3. No unsupported/exotic aesthetics are mapped
    ///
    /// # Parameters
    /// - `context`: Aesthetic context for translating internal → user-facing names
    /// - `include_delayed`: If true, allows delayed aesthetics (stat-produced). Use `true` for
    ///   writer validation, `false` for execution validation.
    ///
    /// # Returns
    /// `Ok(())` if validation passes, or `Err(message)` with a user-friendly error message.
    pub fn validate_mapping(
        &self,
        context: &AestheticContext,
        include_delayed: bool,
    ) -> std::result::Result<(), String> {
        let translate =
            |aes: &str| -> String { format!("`{}`", context.map_internal_to_user(aes)) };

        // Check if all required aesthetics exist. The Aggregate stat replaces
        // mapped values in place — it never synthesises new aesthetics — so
        // every required aesthetic must be mapped by the user regardless of
        // the `aggregate` setting.
        let mut missing = Vec::new();
        let mut position_reqs: Vec<(&str, u8, &str)> = Vec::new();

        for aesthetic in self.geom.aesthetics().required() {
            if let Some((slot, suffix)) = parse_position(aesthetic) {
                position_reqs.push((aesthetic, slot, suffix))
            } else if !self.mappings.contains_key(aesthetic) {
                missing.push(translate(aesthetic));
            }
        }

        if !missing.is_empty() {
            return Err(format!(
                "Layer '{}' mapping requires the {} aesthetic{s}.",
                self.geom,
                missing.join(", "),
                s = if missing.len() > 1 { "s" } else { "" }
            ));
        }

        // Validate position requirements bidirectionally
        // Try both slot assignments: (1→1, 2→2) and (1→2, 2→1)
        if !position_reqs.is_empty() {
            // Pre-compute flipped versions to avoid repeated calculation
            let pairs: Vec<_> = position_reqs
                .iter()
                .map(|(name, slot, suffix)| {
                    let flipped_slot = if *slot == 1 { 2 } else { 1 };
                    let flipped = format!("pos{}{}", flipped_slot, suffix);
                    (*name, flipped)
                })
                .collect();

            // Find first missing aesthetic in each orientation
            let identity_missing = pairs
                .iter()
                .find(|(name, _)| !self.mappings.contains_key(name));

            let flipped_missing = pairs
                .iter()
                .find(|(_, flipped)| !self.mappings.contains_key(flipped));

            if let Some((missing, flipped)) = identity_missing {
                if flipped_missing.is_some() {
                    // Check if flipped version is present (mixed orientation case)
                    if self.mappings.contains_key(flipped) {
                        return Err(format!(
                            "Layer '{}' has mixed position aesthetic orientations. \
                         Found {} but expected {} to match the orientation of other aesthetics.",
                            self.geom,
                            translate(flipped),
                            translate(missing)
                        ));
                    }
                    // Truly missing aesthetic
                    return Err(format!(
                        "Layer '{}' mapping requires the aesthetic {} (or {}).",
                        self.geom,
                        translate(missing),
                        translate(flipped)
                    ));
                }
            }
        }

        let mut supported: HashSet<String> = if include_delayed {
            self.geom.aesthetics().names()
        } else {
            self.geom.aesthetics().supported()
        }
        .into_iter()
        .map(|s| s.to_string())
        .collect();

        // At this point in execution we don't know orientation yet,
        // so we'll approve both flipped and unflipped aesthetics.
        let flipped: Vec<String> = supported
            .iter()
            .map(|aes| context.flip_position(aes))
            .collect();
        supported.extend(flipped);

        // Check if any unsupported mappings are present
        let mut extra = Vec::new();
        // Suggestions are computed in user space: `supported` is keyed
        // internally (pos1, pos2, …), which shares no characters with the
        // user-facing names a typo is close to.
        let supported_user_names: Vec<String> = supported
            .iter()
            .map(|s| context.map_internal_to_user(s))
            .collect();
        let supported_user_names: Vec<&str> =
            supported_user_names.iter().map(String::as_str).collect();

        for (aesthetic, value) in &self.mappings.aesthetics {
            if is_facet_aesthetic(aesthetic) {
                continue;
            }
            // A null literal is a removal sentinel (opts out of an inherited
            // global mapping), not a real mapping.
            if value.is_null_sentinel() {
                continue;
            }
            if !supported.contains(aesthetic) {
                let mut display = translate(aesthetic);
                if let Some(near) = crate::error::suggest(
                    &context.map_internal_to_user(aesthetic),
                    &supported_user_names,
                ) {
                    display.push_str(&format!(" (did you mean `{near}`?)"));
                }
                extra.push(display);
            }
        }
        if !extra.is_empty() {
            return Err(format!(
                "Layer '{}' does not support the {} mapping{s}.",
                self.geom,
                extra.join(", "),
                s = if extra.len() > 1 { "s" } else { "" }
            ));
        }

        // Call geom-specific validation (e.g., XOR constraints for Rule)
        self.geom
            .validate_aesthetics(&self.mappings, context, &self.parameters)?;

        Ok(())
    }

    /// Apply default parameter values for any params not specified by user.
    ///
    /// Call this during execution to ensure all geom and position params have values.
    /// Geom defaults are applied first, then position defaults, so geom defaults take
    /// precedence. For example, if a geom defines width => 0.8 and the position (dodge)
    /// defines width => 0.9, the geom's 0.8 is used.
    pub fn apply_default_params(&mut self) {
        // Geom defaults first: or_insert keeps them over position defaults
        for param in self
            .geom
            .default_params()
            .iter()
            .chain(self.position.default_params())
        {
            if let Some(value) = param.to_parameter_value() {
                self.parameters
                    .entry(param.name.to_string())
                    .or_insert(value);
            }
        }
    }

    /// Resolve aesthetics for all supported aesthetics not in MAPPING.
    ///
    /// For each supported aesthetic that's not already mapped in MAPPING:
    /// - Check SETTING parameters first (user-specified, highest priority) and consume from parameters
    /// - Fall back to geom defaults (lower priority)
    /// - Insert into mappings as `AestheticValue::Literal`
    ///
    /// Precedence: MAPPING > SETTING > geom defaults
    ///
    /// **Important**: Query literals from MAPPING (`'foo' AS color`) have already been converted
    /// to columns during query execution, so this only adds SETTING/default literals which
    /// remain as `AestheticValue::Literal` and render without scale transformations.
    ///
    /// Call this during execution to provide a single source of truth for writers.
    pub fn resolve_aesthetics(&mut self) {
        let supported_aesthetics = self.geom.aesthetics().supported();

        for aesthetic_name in supported_aesthetics {
            // Skip if already in MAPPING (highest precedence)
            if self.mappings.contains_key(aesthetic_name) {
                continue;
            }

            // Check SETTING first (user-specified) and consume from parameters
            if let Some(value) = self.parameters.remove(aesthetic_name) {
                self.mappings
                    .insert(aesthetic_name, AestheticValue::Literal(value));
                continue;
            }

            // Fall back to geom default (filter out Null = non-literal defaults)
            if let Some(default_value) = self.geom.aesthetics().get(aesthetic_name) {
                match default_value.to_parameter_value() {
                    ParameterValue::Null => continue,
                    value => {
                        self.mappings
                            .insert(aesthetic_name, AestheticValue::Literal(value));
                    }
                }
            }
        }
    }

    /// Validate that all SETTING parameters are valid for this layer's geom and position
    pub fn validate_settings(&self) -> std::result::Result<(), String> {
        // Valid settings are the geom's supported aesthetics plus the
        // geom's and position's parameter definitions. `aggregate`'s shape
        // is checked here but its vocabulary is checked in
        // `stat_aggregate::parse_aggregate_param`.
        let definitions: Vec<&ParamDefinition> = self
            .geom
            .default_params()
            .iter()
            .chain(self.position.default_params())
            .collect();
        let aesthetics = self.geom.aesthetics().supported();
        let mut valid: Vec<&'static str> = aesthetics.clone();
        valid.extend(definitions.iter().map(|p| p.name));
        let mut unknown: Vec<&str> = Vec::new();

        for (param_name, value) in self.parameters.iter() {
            // Aesthetic settings have no parameter definition to validate
            // against. Facet SETTING keys have already been moved to
            // mappings by `transform_aesthetics_to_internal`.
            if aesthetics.contains(&param_name.as_str()) {
                continue;
            }

            let Some(param) = definitions.iter().find(|p| p.name == param_name) else {
                unknown.push(param_name.as_str());
                continue;
            };
            param.validate(Some(value))?;
        }

        if unknown.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "{} layer setting should be {}, not {}",
                self.geom,
                crate::or_list_quoted(&valid, '\''),
                crate::and_list_quoted(&unknown, '\'')
            ))
        }
    }

    /// Whether this is an annotation layer (a `PLACE` clause).
    pub fn is_annotation(&self) -> bool {
        matches!(self.source, Some(DataSource::Annotation))
    }

    /// Parameters that execution promotes to mappings for an annotation
    /// layer (see `execute::layer::process_annotation_layer`): position or
    /// required aesthetics, and arrays of supported aesthetics. Nulls and
    /// already-mapped names are not promoted.
    pub(crate) fn annotation_promotions(&self) -> Vec<(String, ParameterValue)> {
        let required = self.geom.aesthetics().required();
        let supported = self.geom.aesthetics().supported();
        let mut promoted = Vec::new();

        for (name, value) in &self.parameters {
            // Skip if already in mappings
            if self.mappings.contains_key(name) {
                continue;
            }

            // Filter out NULL aesthetics - they mean "use geom default"
            if value.is_null() {
                continue;
            }

            // Only process position aesthetics, required aesthetics, and
            // arrays of supported aesthetics
            let is_position = crate::plot::aesthetic::is_position_aesthetic(name);
            let is_required = required.contains(&name.as_str());
            let is_array =
                matches!(value, ParameterValue::Array(_)) && supported.contains(&name.as_str());

            if is_position || is_required || is_array {
                promoted.push((name.clone(), value.clone()));
            }
        }

        // Deterministic order: the PLACE array-length check reports the first
        // mismatch it finds.
        promoted.sort_by(|a, b| a.0.cmp(&b.0));
        promoted
    }

    /// Split aesthetic aliases (see `AESTHETIC_ALIASES`) in this layer's
    /// mappings and SETTING parameters into their concrete targets, where
    /// the geom supports them. Removes the alias afterwards.
    pub fn resolve_aesthetic_aliases(&mut self) {
        use geom::types::AESTHETIC_ALIASES;
        for &(alias, targets) in AESTHETIC_ALIASES {
            if let Some(value) = self.mappings.aesthetics.get(alias).cloned() {
                for &target in targets {
                    if self.geom.aesthetics().is_supported(target) {
                        self.mappings
                            .aesthetics
                            .entry(target.to_string())
                            .or_insert(value.clone());
                    }
                }
                self.mappings.aesthetics.remove(alias);
            }
            if let Some(value) = self.parameters.get(alias).cloned() {
                for &target in targets {
                    if self.geom.aesthetics().is_supported(target) {
                        self.parameters
                            .entry(target.to_string())
                            .or_insert(value.clone());
                    }
                }
                self.parameters.remove(alias);
            }
        }
    }

    /// Merge the plot's global mappings into this layer (layer mappings take
    /// precedence). A layer only inherits a global aesthetic the geom
    /// supports (including flipped position counterparts and Delayed
    /// aesthetics) or a facet aesthetic. Null removal sentinels are kept:
    /// they block inheritance and wildcard expansion, and are stripped once
    /// the merge is complete.
    pub(crate) fn inherit_global_mappings(
        &mut self,
        global_mappings: &Mappings,
        aesthetic_ctx: &AestheticContext,
    ) {
        let all_names = self.geom.aesthetics().names();
        for (aesthetic, value) in &global_mappings.aesthetics {
            let flipped = aesthetic_ctx.flip_position(aesthetic);
            let inherits = all_names.contains(&aesthetic.as_str())
                || all_names.contains(&flipped.as_str())
                || crate::plot::scale::is_facet_aesthetic(aesthetic);
            if inherits {
                self.mappings
                    .aesthetics
                    .entry(aesthetic.clone())
                    .or_insert(value.clone());
            }
        }
    }

    /// A copy of the layer as execution sees it after
    /// `merge_global_mappings_into_layers`: global mappings merged in (layer
    /// mappings take precedence), null removal sentinels stripped.
    pub(crate) fn with_global_mappings(
        &self,
        global_mappings: &Mappings,
        aesthetic_ctx: &AestheticContext,
    ) -> Layer {
        let mut layer = self.clone();
        layer.inherit_global_mappings(global_mappings, aesthetic_ctx);
        layer.mappings.strip_null_sentinels();
        layer
    }

    /// Validate everything checkable without the query result's schema:
    /// mappings (merged with the plot's global mappings), SETTING
    /// parameters, and the `aggregate` setting. Column existence is
    /// execution's job. Returns one message per problem found.
    pub fn validate(
        &self,
        global_mappings: &Mappings,
        aesthetic_context: &AestheticContext,
    ) -> Vec<String> {
        let mut errors = Vec::new();

        let is_annotation = self.is_annotation();

        // Work on a copy that mirrors how execution sees the layer:
        // annotation layers get their position/required/array SETTING
        // parameters promoted to mappings, other layers get the plot's
        // global mappings merged in.
        let mut layer = if is_annotation {
            let promotions = self.annotation_promotions();
            // Arrays recycle to the longest; two different non-1 lengths
            // can't be reconciled.
            let mut max_length = 1;
            for (name, value) in &promotions {
                let ParameterValue::Array(arr) = value else {
                    continue;
                };
                let len = arr.len();
                if len <= 1 {
                    continue;
                }
                if max_length > 1 && len != max_length {
                    let display = aesthetic_context.map_internal_to_user(name);
                    errors.push(format!(
                        "PLACE annotation layer has mismatched array lengths: '{display}' has length {len}, but another has length {max_length}"
                    ));
                }
                if len > max_length {
                    max_length = len;
                }
            }
            let mut layer = self.clone();
            for (name, value) in promotions {
                layer.parameters.remove(&name);
                layer.mappings.insert(name, AestheticValue::Literal(value));
            }
            layer
        } else {
            self.with_global_mappings(global_mappings, aesthetic_context)
        };
        // Execution splits aliases into their concrete targets before these
        // checks run; mirror that here.
        layer.resolve_aesthetic_aliases();

        // Check required aesthetics: existence only, not column validity.
        // Skipped for wildcards (either layer or global).
        let has_wildcard = layer.mappings.wildcard || (!is_annotation && global_mappings.wildcard);
        if !has_wildcard {
            // Geoms with a `geometry` aesthetic (e.g. spatial) auto-detect
            // the column from the result schema at execution, so don't
            // require an explicit mapping here.
            if layer.geom.aesthetics().is_required("geometry") {
                layer
                    .mappings
                    .aesthetics
                    .entry("geometry".to_string())
                    .or_insert(AestheticValue::standard_column("geometry".to_string()));
            }
            if let Err(e) = layer.validate_mapping(aesthetic_context, false) {
                errors.push(e);
            }
        }

        // Validate SETTING parameters
        if let Err(e) = layer.validate_settings() {
            errors.push(e);
        }

        // Validate the aggregate setting (vocabulary, band syntax, target
        // resolution against the merged mappings). A wildcard layer's targets
        // need the schema, so skip target resolution there.
        let aggregate_ctx = if has_wildcard {
            None
        } else {
            Some(aesthetic_context)
        };
        if let Err(e) = layer.validate_aggregate_setting(aggregate_ctx) {
            errors.push(e);
        }

        if let Err(e) = layer.validate_remappings(aesthetic_context) {
            errors.push(e);
        }

        // weight feeds the geom's aggregation over a column; a literal is a
        // constant multiplier, always a mistake.
        if layer.geom.aesthetics().contains("weight") {
            if let Some(value) = layer.mappings.aesthetics.get("weight") {
                if value.is_literal() {
                    errors.push(format!(
                        "{} weight aesthetic must be a column, not a literal: \
                         a constant weight has no effect",
                        layer.geom
                    ));
                }
            }
        }

        errors
    }

    /// Validate the `aggregate` SETTING in isolation: per-entry vocabulary
    /// (function names exist in `AGG_NAMES`, band syntax, recycling rules)
    /// **and**, when `aesthetic_ctx` is supplied, target resolution (every
    /// `<aes>:<func>` target maps to a layer aesthetic; no two targets
    /// resolve to the same aesthetic). The structural shape (string / array
    /// of strings / null) is validated through the standard `default_params`
    /// path in [`validate_settings`]; this function adds the layers the
    /// static `ParamConstraint` can't express.
    pub fn validate_aggregate_setting(
        &self,
        aesthetic_ctx: Option<&AestheticContext>,
    ) -> std::result::Result<(), String> {
        if !self.geom.supports_aggregate() {
            return Ok(());
        }
        let value = match self.parameters.get("aggregate") {
            Some(v) => v,
            None => return Ok(()),
        };
        // Skip when the value is the wrong shape — `validate_settings` will
        // already have surfaced that error via the `default_params` path; we
        // shouldn't add a second, redundant message.
        if !matches!(
            value,
            ParameterValue::String(_) | ParameterValue::Array(_) | ParameterValue::Null
        ) {
            return Ok(());
        }
        let spec = match crate::plot::layer::geom::stat_aggregate::parse_aggregate_param(value)? {
            Some(s) => s,
            None => return Ok(()),
        };
        if let Some(ctx) = aesthetic_ctx {
            crate::plot::layer::geom::stat_aggregate::resolve_aggregate_targets(
                &spec,
                &self.mappings,
                ctx,
                // The validate path runs before orientation resolution, so
                // mappings are still in user orientation.
                false,
            )?;
        }
        Ok(())
    }

    /// Validate REMAPPING entries: targets must be aesthetics the geom
    /// supports, and sources must be stat columns the geom's stat produces.
    /// Geoms that opt into the Aggregate stat (`supports_aggregate`) also
    /// accept `aggregate`, `count`, and any position aesthetic name as a
    /// source.
    pub fn validate_remappings(
        &self,
        aesthetic_ctx: &AestheticContext,
    ) -> std::result::Result<(), String> {
        // Targets may name any aesthetic the geom knows, including Delayed
        // ones from stat transforms.
        let aesthetics_info = self.geom.aesthetics();
        for target_aesthetic in self.remappings.aesthetics.keys() {
            if !aesthetics_info.contains(target_aesthetic) {
                return Err(format!(
                    "REMAPPING targets unsupported aesthetic '{}' for geom '{}'",
                    aesthetic_ctx.map_internal_to_user(target_aesthetic),
                    self.geom
                ));
            }
        }

        let valid_stat_columns = self.geom.implicit_valid_stat_columns();
        let supports_aggregate = self.geom.supports_aggregate();
        for stat_value in self.remappings.aesthetics.values() {
            let Some(stat_col) = stat_value.column_name() else {
                continue;
            };
            let is_aggregate_stat_col = supports_aggregate
                && (stat_col == "aggregate"
                    || stat_col == "count"
                    || crate::plot::aesthetic::is_position_aesthetic(stat_col));
            if valid_stat_columns.contains(&stat_col) || is_aggregate_stat_col {
                continue;
            }
            if valid_stat_columns.is_empty() && !supports_aggregate {
                return Err(format!(
                    "REMAPPING not supported for geom '{}' (no stat transform)",
                    self.geom
                ));
            }
            let mut valid = valid_stat_columns;
            if supports_aggregate {
                valid.extend(["aggregate", "count"]);
            }
            return Err(format!(
                "REMAPPING references unknown stat column '{}'. Valid stat columns for geom '{}' are: {}",
                stat_col,
                self.geom,
                crate::and_list(&valid)
            ));
        }
        Ok(())
    }

    /// Update layer mappings to use prefixed aesthetic column names.
    ///
    /// After building a layer query that creates aesthetic columns with prefixed names,
    /// the layer's mappings need to be updated to point to these prefixed column names.
    ///
    /// This function converts:
    /// - `AestheticValue::Column { name: "Date", ... }` → `AestheticValue::Column { name: "__ggsql_aes_x__", ... }`
    /// - `AestheticValue::Literal(...)` → `AestheticValue::Column { name: "__ggsql_aes_color__", ... }`
    ///
    /// Note: The final rename from prefixed names to clean aesthetic names (e.g., "x")
    /// happens in Polars after query execution, before the data goes to the writer.
    pub fn update_mappings_for_aesthetic_columns(&mut self) {
        use crate::naming;

        for (aesthetic, value) in self.mappings.aesthetics.iter_mut() {
            let aes_col_name = naming::aesthetic_column(aesthetic);
            match value {
                AestheticValue::Column {
                    name,
                    original_name,
                    ..
                } => {
                    // Preserve the original column name for labels before overwriting
                    if original_name.is_none() {
                        *original_name = Some(name.clone());
                    }
                    // Column is now named with the prefixed aesthetic name
                    *name = aes_col_name;
                }
                AestheticValue::AnnotationColumn { name } => {
                    // AnnotationColumn already has identity scale behavior, just update name
                    *name = aes_col_name;
                }
                AestheticValue::Literal(_) => {
                    // Literals become standard columns with prefixed aesthetic name
                    // Note: literals don't have an original_name to preserve
                    *value = AestheticValue::standard_column(aes_col_name);
                }
            }
        }
    }

    /// Update layer mappings to use prefixed aesthetic names for remapped columns.
    ///
    /// After remappings are applied (stat columns renamed to prefixed aesthetic names),
    /// the layer mappings need to be updated so the writer uses the correct field names.
    ///
    /// For column remappings, the original name is set to the stat name (e.g., "density", "count")
    /// so axis labels show meaningful names instead of internal prefixed names.
    ///
    /// For literal remappings, the value becomes a column reference pointing to the
    /// constant column created by `apply_remappings_post_query`.
    pub fn update_mappings_for_remappings(&mut self) {
        use crate::naming;

        // For each remapping, add the target aesthetic to mappings pointing to the prefixed name
        for (target_aesthetic, value) in &self.remappings.aesthetics {
            let prefixed_name = naming::aesthetic_column(target_aesthetic);

            let new_value = match value {
                AestheticValue::Column {
                    original_name,
                    is_dummy,
                    ..
                } => {
                    // Use the stat name from remappings as the original_name for labels
                    // The stat_col_value contains the user-specified stat name (e.g., "density", "count")
                    AestheticValue::Column {
                        name: prefixed_name,
                        original_name: original_name.clone(),
                        is_dummy: *is_dummy,
                    }
                }
                AestheticValue::AnnotationColumn { .. } => {
                    // Annotation columns can be remapped (e.g., stat transforms on annotation data)
                    // They remain annotation columns (identity scale)
                    AestheticValue::AnnotationColumn {
                        name: prefixed_name,
                    }
                }
                AestheticValue::Literal(_) => {
                    // Literal becomes a column reference after post-query processing
                    // No original_name since it's a constant value
                    AestheticValue::Column {
                        name: prefixed_name,
                        original_name: None,
                        is_dummy: false,
                    }
                }
            };

            self.mappings
                .aesthetics
                .insert(target_aesthetic.clone(), new_value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_aesthetics_from_settings() {
        // Test that resolve_aesthetics() moves aesthetic values from parameters to mappings
        let mut layer = Layer::new(Geom::point());
        layer.parameters.insert("size".to_string(), 5.0.into());
        layer.parameters.insert("opacity".to_string(), 0.8.into());

        layer.resolve_aesthetics();

        // Values should be moved from parameters to mappings as Literal
        assert!(!layer.parameters.contains_key("size"));
        assert!(!layer.parameters.contains_key("opacity"));
        assert_eq!(
            layer.mappings.get("size"),
            Some(&AestheticValue::Literal(5.0.into()))
        );
        assert_eq!(
            layer.mappings.get("opacity"),
            Some(&AestheticValue::Literal(0.8.into()))
        );
    }

    #[test]
    fn test_resolve_aesthetics_from_defaults() {
        // Test that resolve_aesthetics() includes geom default values
        let mut layer = Layer::new(Geom::point());

        layer.resolve_aesthetics();

        // Point geom has default shape = 'circle'
        assert_eq!(
            layer.mappings.get("shape"),
            Some(&AestheticValue::Literal(ParameterValue::String(
                "circle".to_string()
            )))
        );
    }

    #[test]
    fn test_resolve_aesthetics_skips_mapped() {
        // Test that resolve_aesthetics() skips aesthetics that are already in MAPPING
        let mut layer = Layer::new(Geom::point());
        layer.mappings.insert(
            "size",
            AestheticValue::standard_column("my_size".to_string()),
        );
        layer.parameters.insert("size".to_string(), 5.0.into());

        layer.resolve_aesthetics();

        // size should stay in parameters (not moved to mappings) because it's already in MAPPING
        assert!(layer.parameters.contains_key("size"));
        // The mapping should still be the Column, not replaced with Literal
        assert!(matches!(
            layer.mappings.get("size"),
            Some(AestheticValue::Column { .. })
        ));
    }

    #[test]
    fn test_resolve_aesthetics_precedence() {
        // Test that SETTING takes precedence over geom defaults
        let mut layer = Layer::new(Geom::point());
        layer
            .parameters
            .insert("shape".to_string(), "square".into());

        layer.resolve_aesthetics();

        // Should use SETTING value, not default
        assert_eq!(
            layer.mappings.get("shape"),
            Some(&AestheticValue::Literal(ParameterValue::String(
                "square".to_string()
            )))
        );
    }

    #[test]
    fn test_validate_mapping_bidirectional_missing() {
        // Test error message when aesthetic is completely missing (neither identity nor flipped form)
        use crate::AestheticContext;

        let mut layer = Layer::new(Geom::ribbon());
        layer.mappings.insert(
            "pos1".to_string(),
            AestheticValue::standard_column("x".to_string()),
        );
        // Missing both pos2min and pos1min (required by ribbon)

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let result = layer.validate_mapping(&ctx, false);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.contains("ymin") && err.contains("xmin"),
            "Expected error to mention both alternatives (ymin/xmin), got: {}",
            err
        );
    }

    #[test]
    fn test_validate_mapping_bidirectional_mixed_orientation() {
        // Test error message when aesthetics are present but in mixed orientations
        use crate::AestheticContext;

        let mut layer = Layer::new(Geom::ribbon());
        layer.mappings.insert(
            "pos1".to_string(),
            AestheticValue::standard_column("x".to_string()),
        );
        layer.mappings.insert(
            "pos2min".to_string(),
            AestheticValue::standard_column("ymin".to_string()),
        );
        layer.mappings.insert(
            "pos1max".to_string(), // This should be pos2max to match pos2min's orientation
            AestheticValue::standard_column("xmax".to_string()),
        );

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let result = layer.validate_mapping(&ctx, false);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.contains("mixed") && err.contains("orientation"),
            "Expected error about mixed orientation, got: {}",
            err
        );
        assert!(
            err.contains("xmax") && err.contains("ymax"),
            "Expected error to mention the conflicting aesthetics (xmax/ymax), got: {}",
            err
        );
    }

    #[test]
    fn test_validate_mapping_bidirectional_identity_ok() {
        // Test that validation passes when all requirements are in identity form
        use crate::AestheticContext;

        let mut layer = Layer::new(Geom::ribbon());
        layer.mappings.insert(
            "pos1".to_string(),
            AestheticValue::standard_column("x".to_string()),
        );
        layer.mappings.insert(
            "pos2min".to_string(),
            AestheticValue::standard_column("ymin".to_string()),
        );
        layer.mappings.insert(
            "pos2max".to_string(),
            AestheticValue::standard_column("ymax".to_string()),
        );

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let result = layer.validate_mapping(&ctx, false);
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_mapping_bidirectional_flipped_ok() {
        // Test that validation passes when all requirements are in flipped form
        use crate::AestheticContext;

        let mut layer = Layer::new(Geom::ribbon());
        layer.mappings.insert(
            "pos2".to_string(),
            AestheticValue::standard_column("y".to_string()),
        );
        layer.mappings.insert(
            "pos1min".to_string(),
            AestheticValue::standard_column("xmin".to_string()),
        );
        layer.mappings.insert(
            "pos1max".to_string(),
            AestheticValue::standard_column("xmax".to_string()),
        );

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let result = layer.validate_mapping(&ctx, false);
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_settings_accepts_geom_and_position_params() {
        // "position" is a point geom param, "width" a jitter position param
        let mut layer = Layer::new(Geom::point());
        layer.position = Position::jitter();
        layer
            .parameters
            .insert("position".to_string(), "jitter".into());
        layer.parameters.insert("width".to_string(), 0.5.into());

        assert!(layer.validate_settings().is_ok());
    }

    #[test]
    fn test_validate_settings_rejects_an_invalid_value() {
        let mut layer = Layer::new(Geom::point());
        layer
            .parameters
            .insert("position".to_string(), "bogus".into());

        let err = layer.validate_settings().unwrap_err();
        assert!(err.contains("position"));
    }

    #[test]
    fn test_validate_settings_skips_aesthetics() {
        // Aesthetic settings have no definition to validate against: any
        // value passes, even one that would fail a parameter constraint
        let mut layer = Layer::new(Geom::point());
        layer.parameters.insert("size".to_string(), "huge".into());

        assert!(layer.validate_settings().is_ok());
    }

    #[test]
    fn test_validate_settings_reports_all_unknown_settings() {
        let mut layer = Layer::new(Geom::point());
        layer.parameters.insert("bogus1".to_string(), 1.0.into());
        layer.parameters.insert("bogus2".to_string(), 2.0.into());

        let err = layer.validate_settings().unwrap_err();
        assert!(err.contains("layer setting should be"));
        assert!(err.contains("'bogus1'"));
        assert!(err.contains("'bogus2'"));
    }

    fn layer_with_mappings(geom: Geom, aesthetics: &[&str]) -> Layer {
        let mut layer = Layer::new(geom);
        for name in aesthetics {
            layer
                .mappings
                .insert(*name, AestheticValue::standard_column("c".to_string()));
        }
        layer
    }

    #[test]
    fn test_validate_mapping_reports_missing_required_with_user_facing_names() {
        // Line requires both x and y; mapping only x is invalid. The message
        // names the user-facing aesthetic, not the internal pos2.
        let layer = layer_with_mappings(Geom::line(), &["pos1"]);

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let err = layer.validate_mapping(&ctx, false).unwrap_err();
        assert!(err.contains("y"), "got: {err}");
        assert!(!err.contains("pos2"), "got: {err}");
    }

    #[test]
    fn test_validate_mapping_missing_required_uses_user_facing_names() {
        // Internal names (pos1/pos2) must not leak into the message.
        let layer = Layer::new(Geom::smooth());

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let err = layer.validate_mapping(&ctx, false).unwrap_err();
        assert!(
            err.contains("requires the aesthetic")
                && err.contains("x")
                && !err.contains("pos1")
                && !err.contains("pos2"),
            "got: {err}"
        );
    }

    #[test]
    fn test_validate_mapping_reports_unsupported_with_user_facing_names() {
        // Point doesn't support xmin; the message names it, not pos1min.
        let layer = layer_with_mappings(Geom::point(), &["pos1", "pos2", "pos1min"]);

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let err = layer.validate_mapping(&ctx, false).unwrap_err();
        assert!(err.contains("`xmin`"), "got: {err}");
        assert!(!err.contains("pos1min"), "got: {err}");
    }

    #[test]
    fn test_validate_accepts_the_color_alias_on_line_and_point() {
        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        for geom in [Geom::line(), Geom::point()] {
            let layer = layer_with_mappings(geom, &["pos1", "pos2", "color"]);
            let errors = layer.validate(&Mappings::new(), &ctx);
            assert!(errors.is_empty(), "{errors:?}");
        }
    }

    #[test]
    fn test_validate_accepts_background_on_text() {
        // background is the text geom's box-background channel; it validates
        // both mapped and as a constant.
        let ctx = AestheticContext::from_static(&["x", "y"], &[]);

        let mapped = layer_with_mappings(Geom::text(), &["pos1", "pos2", "label", "background"]);
        let errors = mapped.validate(&Mappings::new(), &ctx);
        assert!(errors.is_empty(), "{errors:?}");

        let mut setting = layer_with_mappings(Geom::text(), &["pos1", "pos2", "label"]);
        setting
            .parameters
            .insert("background".to_string(), "white".into());
        let errors = setting.validate(&Mappings::new(), &ctx);
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn test_validate_remappings_rejects_an_unknown_stat_column() {
        let mut layer = Layer::new(Geom::histogram());
        layer
            .remappings
            .insert("pos2", AestheticValue::standard_column("bogus".to_string()));

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let err = layer.validate_remappings(&ctx).unwrap_err();
        assert!(err.contains("REMAPPING references unknown stat column 'bogus'"));
    }

    #[test]
    fn test_validate_remappings_rejects_an_unsupported_target() {
        let mut layer = Layer::new(Geom::histogram());
        layer.remappings.insert(
            "shape",
            AestheticValue::standard_column("count".to_string()),
        );

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let err = layer.validate_remappings(&ctx).unwrap_err();
        assert!(
            err.contains("REMAPPING targets unsupported aesthetic 'shape' for geom 'histogram'")
        );
    }

    #[test]
    fn test_validate_rejects_a_literal_weight() {
        let mut layer = layer_with_mappings(Geom::bar(), &["pos1", "pos2"]);
        layer
            .mappings
            .insert("weight", AestheticValue::Literal(5.0.into()));

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let errors = layer.validate(&Mappings::new(), &ctx);
        assert!(errors
            .iter()
            .any(|e| e.contains("bar weight aesthetic must be a column, not a literal")));
    }

    #[test]
    fn test_validate_place_rejects_mismatched_array_lengths() {
        use crate::plot::ArrayElement;

        let numbers = |vals: &[f64]| {
            ParameterValue::Array(vals.iter().map(|v| ArrayElement::Number(*v)).collect())
        };
        let mut layer = Layer::new(Geom::text());
        layer.source = Some(DataSource::Annotation);
        layer
            .parameters
            .insert("pos1".to_string(), numbers(&[1.0, 2.0, 3.0]));
        layer
            .parameters
            .insert("pos2".to_string(), numbers(&[10.0, 20.0]));
        layer.parameters.insert(
            "label".to_string(),
            ParameterValue::Array(vec![
                ArrayElement::String("a".to_string()),
                ArrayElement::String("b".to_string()),
                ArrayElement::String("c".to_string()),
            ]),
        );

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let errors = layer.validate(&Mappings::new(), &ctx);
        assert!(errors
            .iter()
            .any(|e| e.contains("mismatched array lengths: 'y' has length 2")));
    }

    fn mappings_with(aesthetics: &[&str]) -> Mappings {
        let mut mappings = Mappings::new();
        for name in aesthetics {
            mappings.insert(*name, AestheticValue::standard_column("c".to_string()));
        }
        mappings
    }

    #[test]
    fn test_validate_aggregate_target_resolves_through_an_alias() {
        // Validation splits the `color` alias into stroke/fill like
        // execution does, so a `color` aggregate target resolves.
        let mut layer =
            layer_with_mappings(Geom::range(), &["pos1", "pos2min", "pos2max", "color"]);
        layer
            .parameters
            .insert("aggregate".to_string(), "color:diff".into());

        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let errors = layer.validate(&Mappings::new(), &ctx);
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn test_validate_aggregate_target_resolution_is_skipped_for_a_wildcard() {
        // Wildcard mappings need the schema: target resolution is skipped,
        // the vocabulary half still runs.
        let ctx = AestheticContext::from_static(&["x", "y"], &[]);

        let mut layer = Layer::new(Geom::point());
        layer
            .parameters
            .insert("aggregate".to_string(), "y:mean".into());
        let errors = layer.validate(&Mappings::with_wildcard(), &ctx);
        assert!(errors.is_empty(), "{errors:?}");

        layer
            .parameters
            .insert("aggregate".to_string(), "y:notafunction".into());
        let errors = layer.validate(&Mappings::with_wildcard(), &ctx);
        assert!(!errors.is_empty());
    }

    #[test]
    fn test_validate_null_mapping_opts_out_of_an_inherited_global() {
        // `null AS fill` removes an inherited global mapping (execution's
        // null sentinel), so it is valid even on a geom without fill.
        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let global = mappings_with(&["pos1", "pos2", "fill"]);

        let point = Layer::new(Geom::point());
        let errors = point.validate(&global, &ctx);
        assert!(errors.is_empty(), "{errors:?}");

        let mut line = Layer::new(Geom::line());
        line.mappings
            .insert("fill", AestheticValue::Literal(ParameterValue::Null));
        let errors = line.validate(&global, &ctx);
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn test_validate_null_sentinel_counts_as_absent() {
        // `null AS y` removes the inherited global y, so the layer is missing
        // a required aesthetic — the sentinel is not counted as a mapping.
        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let global = mappings_with(&["pos1", "pos2"]);

        let mut layer = Layer::new(Geom::ribbon());
        layer
            .mappings
            .insert("pos2", AestheticValue::Literal(ParameterValue::Null));
        layer
            .mappings
            .insert("pos1min", AestheticValue::Literal(ParameterValue::Null));

        let errors = layer.validate(&global, &ctx);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("requires the aesthetic") && e.contains("ymin")),
            "{errors:?}"
        );
    }

    #[test]
    fn test_validate_does_not_inherit_globals_the_geom_does_not_support() {
        // `line` has no fill aesthetic, so it doesn't inherit the global
        // fill; an explicit unsupported mapping still errors.
        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let global = mappings_with(&["pos1", "pos2", "fill"]);

        let line = Layer::new(Geom::line());
        let errors = line.validate(&global, &ctx);
        assert!(errors.is_empty(), "{errors:?}");

        let line = layer_with_mappings(Geom::line(), &["pos1", "pos2", "fill"]);
        let errors = line.validate(&Mappings::new(), &ctx);
        assert!(errors.iter().any(|e| e.contains("does not support")));
    }

    #[test]
    fn test_validate_accepts_a_global_color_mapping() {
        let ctx = AestheticContext::from_static(&["x", "y"], &[]);
        let global = mappings_with(&["pos1", "pos2", "color"]);

        let line = Layer::new(Geom::line());
        let errors = line.validate(&global, &ctx);
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    #[cfg(feature = "spatial")]
    fn test_validate_spatial_geometry_mapping_is_optional() {
        // The spatial geom auto-detects its geometry column from the result
        // schema at execution time, so schema-less validation must not
        // require an explicit `geometry` mapping.
        let ctx = AestheticContext::from_static(&["x", "y"], &[]);

        let layer = layer_with_mappings(Geom::spatial(), &["fill"]);
        let errors = layer.validate(&Mappings::new(), &ctx);
        assert!(errors.is_empty(), "{errors:?}");

        let layer = layer_with_mappings(Geom::spatial(), &["geometry", "fill"]);
        let errors = layer.validate(&Mappings::new(), &ctx);
        assert!(errors.is_empty(), "{errors:?}");
    }
}
