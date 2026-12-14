//! Scale creation, resolution, type coercion, and OOB handling.
//!
//! This module handles creating default scales for aesthetics, resolving
//! scale properties from data, type coercion based on scale requirements,
//! and out-of-bounds (OOB) handling.

use crate::naming;
use crate::plot::aesthetic::AestheticContext;
use crate::plot::projection::CoordKind;
use crate::plot::scale::{
    default_oob, gets_default_scale, infer_scale_target_type, infer_scale_type_from_input_range,
    infer_transform_from_input_range, is_facet_aesthetic, transform::Transform, TransformKind,
};
use crate::plot::{
    AestheticValue, ArrayElement, ArrayElementType, ColumnInfo, Layer, ParameterValue, Plot, Scale,
    ScaleType, ScaleTypeKind, Schema,
};
use crate::{DataFrame, GgsqlError, Result};
use arrow::array::ArrayRef;
use std::collections::{HashMap, HashSet};

use super::schema::TypeInfo;

/// Create Scale objects for aesthetics that don't have explicit SCALE clauses.
///
/// For aesthetics with meaningful scale behavior, creates a minimal scale
/// (type will be inferred later by resolve_scales from column dtype).
/// For identity aesthetics (text, label, group, etc.), creates an Identity scale.
pub fn create_missing_scales(spec: &mut Plot) {
    let aesthetic_ctx = spec.get_aesthetic_context();
    let mut used_aesthetics: HashSet<String> = HashSet::new();

    // Collect from layer mappings and remappings
    // (global mappings have already been merged into layers at this point)
    for layer in &spec.layers {
        for aesthetic in layer.mappings.aesthetics.keys() {
            let primary = aesthetic_ctx
                .primary_internal_position(aesthetic)
                .unwrap_or(aesthetic);
            used_aesthetics.insert(primary.to_string());
        }
        for aesthetic in layer.remappings.aesthetics.keys() {
            let primary = aesthetic_ctx
                .primary_internal_position(aesthetic)
                .unwrap_or(aesthetic);
            used_aesthetics.insert(primary.to_string());
        }
    }

    // Find aesthetics that already have explicit scales
    let existing_scales: HashSet<String> =
        spec.scales.iter().map(|s| s.aesthetic.clone()).collect();

    // Create scales for missing aesthetics
    for aesthetic in used_aesthetics {
        if !existing_scales.contains(&aesthetic) {
            let mut scale = Scale::new(&aesthetic);
            // Set Identity scale type for aesthetics that don't get default scales
            if !gets_default_scale(&aesthetic) {
                scale.scale_type = Some(ScaleType::identity());
            }
            spec.scales.push(scale);
        }
    }
}

/// Create scales for aesthetics that appeared from stat transforms (remappings).
///
/// Called after build_layer_query() to handle aesthetics like:
/// - y → __ggsql_stat_count__ (histogram, bar)
/// - x2 → __ggsql_stat_bin_end__ (histogram)
///
/// This is necessary because stat transforms modify layer.mappings after
/// create_missing_scales() has already run, potentially adding new aesthetics
/// that don't have corresponding scales.
///
/// Also infers scale types from data for newly created scales. This must happen
/// before position adjustments so dodge/stack can correctly identify continuous
/// vs discrete axes (e.g., stat-generated count columns).
pub fn create_missing_scales_post_stat(
    spec: &mut Plot,
    data_map: &HashMap<String, DataFrame>,
) -> Result<()> {
    let aesthetic_ctx = spec.get_aesthetic_context();
    let mut current_aesthetics: HashSet<String> = HashSet::new();

    // Collect all aesthetics currently in layer mappings
    for layer in &spec.layers {
        for aesthetic in layer.mappings.aesthetics.keys() {
            let primary = aesthetic_ctx
                .primary_internal_position(aesthetic)
                .unwrap_or(aesthetic);
            current_aesthetics.insert(primary.to_string());
        }
    }

    // Find aesthetics that don't have scales yet and create them
    let existing_scales: HashSet<String> =
        spec.scales.iter().map(|s| s.aesthetic.clone()).collect();

    for aesthetic in current_aesthetics {
        if !existing_scales.contains(&aesthetic) {
            let mut scale = Scale::new(&aesthetic);
            if !gets_default_scale(&aesthetic) {
                scale.scale_type = Some(ScaleType::identity());
            }
            spec.scales.push(scale);
        }
    }

    // Infer types for all scales that don't have scale_type set
    // This handles both newly created scales and user-specified scales like
    // `SCALE y SETTING expand` where the type wasn't explicitly specified.
    // Position adjustments (stack, dodge) need scale types to determine axes.
    for scale in &mut spec.scales {
        if scale.scale_type.is_none() && gets_default_scale(&scale.aesthetic) {
            let column_refs = find_columns_for_aesthetic(
                &spec.layers,
                &scale.aesthetic,
                data_map,
                &aesthetic_ctx,
            );
            if !column_refs.is_empty() {
                scale.scale_type = Some(ScaleType::infer_for_aesthetic(
                    column_refs[0].data_type(),
                    &scale.aesthetic,
                ));
            }
        }
    }

    Ok(())
}

// =============================================================================
// Post-Stat Binning
// =============================================================================

/// Apply binning directly to DataFrame columns for post-stat aesthetics.
///
/// This handles cases where a user specifies `SCALE BINNED` on a remapped aesthetic
/// (e.g., binning histogram's count output if remapped to fill).
///
/// Called after resolve_scales() so that breaks have been calculated.
///
/// This handles binning for aesthetics that get their values from stat transforms
/// (e.g., SCALE BINNED fill when fill is remapped from count). Aesthetics that
/// are directly mapped from source columns are pre-stat binned via SQL transforms.
pub fn apply_post_stat_binning(
    spec: &Plot,
    data_map: &mut HashMap<String, DataFrame>,
) -> Result<()> {
    let aesthetic_ctx = spec.get_aesthetic_context();

    // Per-layer set of aesthetics that the aggregate stat *explicitly targets*.
    // Targeted aesthetics had their pre-stat binning deferred (see
    // `apply_pre_stat_transform`), so the materialised DataFrame still holds
    // raw aggregate output for them — we need to bin those columns here.
    // Untargeted aesthetics were binned pre-stat and the SQL `CASE WHEN` is
    // already baked into the column, so the existing `__ggsql_aes_*` skip
    // still applies for those.
    let targeted_per_layer: Vec<HashSet<String>> = spec
        .layers
        .iter()
        .map(|layer| {
            crate::plot::layer::geom::stat_aggregate::targeted_aesthetics(
                &layer.parameters,
                &layer.mappings,
                &aesthetic_ctx,
            )
        })
        .collect();

    for scale in &spec.scales {
        // Only process Binned scales
        match &scale.scale_type {
            Some(st) if st.scale_type_kind() == ScaleTypeKind::Binned => {}
            _ => continue,
        }

        // Get breaks from properties (skip if no breaks calculated)
        let breaks = match scale.properties.get("breaks") {
            Some(ParameterValue::Array(arr)) if arr.len() >= 2 => arr,
            _ => continue,
        };

        // Extract break values as f64
        let break_values: Vec<f64> = breaks.iter().filter_map(|e| e.to_f64()).collect();

        if break_values.len() < 2 {
            continue;
        }

        // Get closed property (default: left)
        let closed_left = !ParameterValue::is_str(scale.properties.get("closed"), "right");

        // Walk layers directly so we can decide per-layer whether an
        // aesthetic-named column was deferred (needs binning here) or
        // already binned upstream by the pre-stat SQL.
        let aesthetics_to_check = aesthetic_ctx
            .internal_position_family(&scale.aesthetic)
            .map(|f| f.to_vec())
            .unwrap_or_else(|| vec![scale.aesthetic.clone()]);

        for (idx, layer) in spec.layers.iter().enumerate() {
            let data_key = naming::layer_key(idx);
            if !data_map.contains_key(&data_key) {
                continue;
            }

            for aes_name in &aesthetics_to_check {
                let col_name = match layer.mappings.get(aes_name) {
                    Some(crate::AestheticValue::Column { name, .. }) => name.clone(),
                    _ => continue,
                };

                let df = match data_map.get(&data_key) {
                    Some(d) => d,
                    None => continue,
                };
                if df.column(&col_name).is_err() {
                    continue;
                }

                // Skip post-stat binning for aesthetic columns that were
                // already binned via pre_stat_transform's CASE WHEN. The
                // exception is when the layer's aggregate explicitly targets
                // this aesthetic — in that case binning was deferred and the
                // column holds the raw aggregate output that needs binning
                // now.
                if naming::is_aesthetic_column(&col_name)
                    && !targeted_per_layer[idx].contains(aes_name)
                {
                    continue;
                }

                let binned_df =
                    apply_binning_to_dataframe(df, &col_name, &break_values, closed_left)?;
                data_map.insert(data_key.clone(), binned_df);
            }
        }
    }

    Ok(())
}

/// Apply binning transformation to a DataFrame column.
///
/// Replaces each value with the center of its bin based on the break values.
pub fn apply_binning_to_dataframe(
    df: &DataFrame,
    col_name: &str,
    break_values: &[f64],
    closed_left: bool,
) -> Result<DataFrame> {
    use crate::array_util::{as_f64, cast_array, new_f64_array};
    use arrow::array::Array;
    use arrow::datatypes::DataType;

    let column = df.column(col_name)?;

    // Cast to f64 for binning
    let float_col = cast_array(column, &DataType::Float64).map_err(|e| {
        GgsqlError::InternalError(format!("Cannot bin column '{}': {}", col_name, e))
    })?;

    let f64_arr = as_f64(&float_col)?;

    // Apply binning: replace values with bin centers
    let num_bins = break_values.len() - 1;
    let binned: Vec<Option<f64>> = (0..f64_arr.len())
        .map(|idx| {
            if f64_arr.is_null(idx) {
                return None;
            }
            let val = f64_arr.value(idx);
            for i in 0..num_bins {
                let lower = break_values[i];
                let upper = break_values[i + 1];
                let is_last = i == num_bins - 1;

                let in_bin = if closed_left {
                    if is_last {
                        val >= lower && val <= upper
                    } else {
                        val >= lower && val < upper
                    }
                } else if i == 0 {
                    val >= lower && val <= upper
                } else {
                    val > lower && val <= upper
                };

                if in_bin {
                    return Some((lower + upper) / 2.0);
                }
            }
            Some(f64::NAN) // Outside all bins
        })
        .collect();

    let binned_array = new_f64_array(binned);

    // Replace column in DataFrame
    df.with_column(col_name, binned_array)
        .map_err(|e| GgsqlError::InternalError(format!("Failed to replace column: {}", e)))
}

// =============================================================================
// Scale Type and Transform Resolution
// =============================================================================

/// Resolve scale types and transforms early, based on column dtypes.
///
/// This function:
/// 1. Infers scale_type from column dtype if not explicitly set
/// 2. Applies type coercion across layers for same aesthetic
/// 3. Resolves transform from scale_type + dtype if not explicit
///
/// Called early in the pipeline so that type requirements can be determined
/// before min/max extraction.
pub fn resolve_scale_types_and_transforms(
    spec: &mut Plot,
    layer_type_info: &[Vec<TypeInfo>],
) -> Result<()> {
    use crate::plot::scale::coerce_dtypes;

    let aesthetic_ctx = spec.get_aesthetic_context();
    let is_map = spec
        .project
        .as_ref()
        .is_some_and(|p| p.coord.coord_kind() == CoordKind::Map);

    if is_map {
        for aes in ["pos1", "pos2"] {
            if !spec.scales.iter().any(|s| s.aesthetic == aes) {
                let mut scale = Scale::new(aes);
                scale.scale_type = Some(ScaleType::continuous());
                scale.transform = Some(Transform::geographic());
                spec.scales.push(scale);
            }
        }
    }

    for scale in &mut spec.scales {
        // Skip scales that already have explicit types (user specified)
        if let Some(scale_type) = &scale.scale_type {
            let display_aes = aesthetic_ctx.map_internal_to_user(&scale.aesthetic);
            // Validate facet aesthetics cannot use Continuous scales
            if is_facet_aesthetic(&scale.aesthetic)
                && scale_type.scale_type_kind() == ScaleTypeKind::Continuous
            {
                return Err(GgsqlError::ValidationError(format!(
                    "SCALE {}: facet variables require Discrete or Binned scales, got Continuous. \
                     Use SCALE BINNED {} to bin continuous data.",
                    display_aes, display_aes
                )));
            }

            // Collect all dtypes for validation and transform inference
            let all_dtypes = collect_dtypes_for_aesthetic(
                &spec.layers,
                &scale.aesthetic,
                layer_type_info,
                &aesthetic_ctx,
            );

            // Validate that explicit scale type is compatible with data type
            if !all_dtypes.is_empty() {
                if let Ok(common_dtype) = coerce_dtypes(&all_dtypes) {
                    // Validate dtype compatibility
                    scale_type.validate_dtype(&common_dtype).map_err(|e| {
                        GgsqlError::ValidationError(format!("Scale '{}': {}", display_aes, e))
                    })?;

                    // Resolve transform if not set
                    if scale.transform.is_none() && !scale.explicit_transform {
                        let transform_kind = infer_transform(scale, &common_dtype, is_map);
                        scale.transform = Some(Transform::from_kind(transform_kind));
                    }
                }
            }
            continue;
        }

        // Collect all dtypes for this aesthetic across layers
        let all_dtypes = collect_dtypes_for_aesthetic(
            &spec.layers,
            &scale.aesthetic,
            layer_type_info,
            &aesthetic_ctx,
        );

        if all_dtypes.is_empty() {
            // No data trains this scale (e.g. a diagonal rule keeps its own
            // position out of training). Lacking any other information, infer the
            // type from an explicit input range if the user gave one.
            if let Some(inferred) = scale
                .input_range
                .as_ref()
                .and_then(|r| infer_scale_type_from_input_range(r))
            {
                scale.scale_type = Some(inferred);
            }
            continue;
        }

        // Determine common dtype through coercion
        let common_dtype = match coerce_dtypes(&all_dtypes) {
            Ok(dt) => dt,
            Err(e) => {
                return Err(GgsqlError::ValidationError(format!(
                    "Scale '{}': {}",
                    scale.aesthetic, e
                )));
            }
        };

        // Infer scale type, considering explicit transform if set
        // If user specified VIA date/datetime/time/log/sqrt/etc., use Continuous scale
        let inferred_scale_type = if scale.explicit_transform {
            if let Some(ref transform) = scale.transform {
                match transform.transform_kind() {
                    // Temporal transforms require Continuous scale
                    TransformKind::Date
                    | TransformKind::DateTime
                    | TransformKind::Time
                    // Numeric continuous transforms require Continuous scale
                    | TransformKind::Log10
                    | TransformKind::Log2
                    | TransformKind::Log
                    | TransformKind::Sqrt
                    | TransformKind::Square
                    | TransformKind::Exp10
                    | TransformKind::Exp2
                    | TransformKind::Exp
                    | TransformKind::Asinh
                    | TransformKind::PseudoLog
                    // Integer transform uses Continuous scale
                    | TransformKind::Integer
                    // Geographic transform uses Continuous scale
                    | TransformKind::Geographic => ScaleType::continuous(),
                    // Discrete transforms (String, Bool) use Discrete scale
                    TransformKind::String | TransformKind::Bool => ScaleType::discrete(),
                    // Identity: fall back to dtype inference (considers aesthetic)
                    TransformKind::Identity => {
                        ScaleType::infer_for_aesthetic(&common_dtype, &scale.aesthetic)
                    }
                }
            } else {
                ScaleType::infer_for_aesthetic(&common_dtype, &scale.aesthetic)
            }
        } else {
            ScaleType::infer_for_aesthetic(&common_dtype, &scale.aesthetic)
        };
        scale.scale_type = Some(inferred_scale_type.clone());

        // Infer transform if not explicit
        if scale.transform.is_none() && !scale.explicit_transform {
            let transform_kind = infer_transform(scale, &common_dtype, is_map);
            scale.transform = Some(Transform::from_kind(transform_kind));
        }
    }

    Ok(())
}

fn infer_transform(
    scale: &Scale,
    common_dtype: &arrow::datatypes::DataType,
    is_map: bool,
) -> TransformKind {
    if is_map && (scale.aesthetic == "pos1" || scale.aesthetic == "pos2") {
        return TransformKind::Geographic;
    }
    let scale_type = scale.scale_type.as_ref().unwrap();
    if matches!(
        scale_type.scale_type_kind(),
        ScaleTypeKind::Discrete | ScaleTypeKind::Ordinal
    ) {
        if let Some(ref input_range) = scale.input_range {
            if let Some(kind) = infer_transform_from_input_range(input_range) {
                return kind;
            }
        }
    }
    scale_type.default_transform(&scale.aesthetic, Some(common_dtype))
}

/// Collect all dtypes for an aesthetic across layers.
pub fn collect_dtypes_for_aesthetic(
    layers: &[Layer],
    aesthetic: &str,
    layer_type_info: &[Vec<TypeInfo>],
    aesthetic_ctx: &AestheticContext,
) -> Vec<arrow::datatypes::DataType> {
    let mut dtypes = Vec::new();
    let aesthetics_to_check = aesthetic_ctx
        .internal_position_family(aesthetic)
        .map(|f| f.to_vec())
        .unwrap_or_else(|| vec![aesthetic.to_string()]);

    for (layer_idx, layer) in layers.iter().enumerate() {
        if layer_idx >= layer_type_info.len() {
            continue;
        }
        let type_info = &layer_type_info[layer_idx];

        for aes_name in &aesthetics_to_check {
            if let Some(value) = layer.mappings.get(aes_name) {
                if let Some(col_name) = value.column_name() {
                    if let Some((_, dtype, _)) = type_info.iter().find(|(n, _, _)| n == col_name) {
                        dtypes.push(dtype.clone());
                    }
                }
            }
        }
    }
    dtypes
}

// =============================================================================
// Pre-Stat Scale Resolution (Binned Scales)
// =============================================================================

/// Pre-resolve Binned scales using schema-derived context.
///
/// This function resolves Binned scales before layer queries are built,
/// so that `pre_stat_transform_sql` has access to resolved breaks for
/// generating binning SQL.
///
/// Only Binned scales are resolved here; other scales are resolved
/// post-stat by `resolve_scales`.
pub fn apply_pre_stat_resolve(spec: &mut Plot, layer_schemas: &[Schema]) -> Result<()> {
    use crate::plot::scale::ScaleDataContext;

    let aesthetic_ctx = spec.get_aesthetic_context();

    // Aesthetics that any layer's `aggregate` setting explicitly targets. Their
    // BINNED scales must be resolved post-stat — the relevant column range is
    // the aggregated output, not the raw input. Leaving them un-resolved here
    // means `resolved == false` and `resolve_scales` will pick them up after
    // the data is materialised.
    let mut targeted_in_any_layer: HashSet<String> = HashSet::new();
    for layer in &spec.layers {
        for aes in crate::plot::layer::geom::stat_aggregate::targeted_aesthetics(
            &layer.parameters,
            &layer.mappings,
            &aesthetic_ctx,
        ) {
            targeted_in_any_layer.insert(aes);
        }
    }

    for scale in &mut spec.scales {
        // Only pre-resolve Binned scales
        let scale_type = match &scale.scale_type {
            Some(st) if st.scale_type_kind() == ScaleTypeKind::Binned => st.clone(),
            _ => continue,
        };

        // Defer resolution for aesthetics targeted by aggregate so breaks
        // come from the post-stat range.
        if targeted_in_any_layer.contains(&scale.aesthetic) {
            continue;
        }

        // Find all ColumnInfos for this aesthetic from schemas
        let column_infos = find_schema_columns_for_aesthetic(
            &spec.layers,
            &scale.aesthetic,
            layer_schemas,
            &aesthetic_ctx,
        );

        if column_infos.is_empty() {
            continue;
        }

        // Build context from schema information
        let context = ScaleDataContext::from_schemas(&column_infos);

        // Use unified resolve method
        let display_aes = aesthetic_ctx.map_internal_to_user(&scale.aesthetic);
        scale_type
            .resolve(scale, &context, &scale.aesthetic.clone())
            .map_err(|e| GgsqlError::ValidationError(format!("Scale '{}': {}", display_aes, e)))?;
    }

    Ok(())
}

/// Find ColumnInfo for an aesthetic from layer schemas.
///
/// Similar to `find_columns_for_aesthetic` but works with schema information
/// (ColumnInfo) instead of actual data (Column).
///
/// Handles both column mappings (looked up in schema) and literal mappings
/// (synthetic ColumnInfo created from the literal value).
///
/// Note: Global mappings have already been merged into layer mappings at this point.
pub fn find_schema_columns_for_aesthetic(
    layers: &[Layer],
    aesthetic: &str,
    layer_schemas: &[Schema],
    aesthetic_ctx: &AestheticContext,
) -> Vec<ColumnInfo> {
    let mut infos = Vec::new();
    let aesthetics_to_check = aesthetic_ctx
        .internal_position_family(aesthetic)
        .map(|f| f.to_vec())
        .unwrap_or_else(|| vec![aesthetic.to_string()]);

    // Check each layer's mapping (global mappings already merged)
    for (layer_idx, layer) in layers.iter().enumerate() {
        if layer_idx >= layer_schemas.len() {
            continue;
        }
        let schema = &layer_schemas[layer_idx];

        for aes_name in &aesthetics_to_check {
            if let Some(value) = layer.mappings.get(aes_name) {
                match value {
                    AestheticValue::Column { name, .. }
                    | AestheticValue::AnnotationColumn { name } => {
                        if let Some(info) = schema.iter().find(|c| c.name == *name) {
                            infos.push(info.clone());
                        }
                    }
                    AestheticValue::Literal(lit) => {
                        // Create synthetic ColumnInfo from literal
                        if let Some(info) = column_info_from_literal(aes_name, lit) {
                            infos.push(info);
                        }
                    }
                }
            }
        }
    }

    infos
}

/// Create a synthetic ColumnInfo from a literal value.
///
/// Used to include literal mappings in scale resolution.
pub fn column_info_from_literal(aesthetic: &str, lit: &ParameterValue) -> Option<ColumnInfo> {
    use arrow::datatypes::DataType;

    match lit {
        ParameterValue::Number(n) => Some(ColumnInfo {
            name: naming::const_column(aesthetic),
            dtype: DataType::Float64,
            is_discrete: false,
            min: Some(ArrayElement::Number(*n)),
            max: Some(ArrayElement::Number(*n)),
        }),
        ParameterValue::String(s) => Some(ColumnInfo {
            name: naming::const_column(aesthetic),
            dtype: DataType::Utf8,
            is_discrete: true,
            min: Some(ArrayElement::String(s.clone())),
            max: Some(ArrayElement::String(s.clone())),
        }),
        ParameterValue::Boolean(_) => {
            // Boolean literals don't contribute to numeric ranges
            None
        }
        ParameterValue::Array(_) | ParameterValue::Null => {
            unreachable!("Grammar prevents arrays and null in literal aesthetic mappings")
        }
    }
}

// =============================================================================
// Scale Type Coercion
// =============================================================================

/// Coerce a Polars column to the target ArrayElementType.
///
/// Returns a new DataFrame with the coerced column, or an error if coercion fails.
pub fn coerce_column_to_type(
    df: &DataFrame,
    column_name: &str,
    target_type: ArrayElementType,
) -> Result<DataFrame> {
    use crate::array_util::*;
    use arrow::array::Array;
    use arrow::datatypes::{DataType, TimeUnit};

    let column = df.column(column_name)?;
    let dtype = column.data_type();

    // Check if already the target type
    let already_target_type = matches!(
        (dtype, target_type),
        (DataType::Boolean, ArrayElementType::Boolean)
            | (
                DataType::Float64 | DataType::Int64 | DataType::Int32 | DataType::Float32,
                ArrayElementType::Number,
            )
            | (DataType::Date32, ArrayElementType::Date)
            | (
                DataType::Timestamp(TimeUnit::Microsecond, _),
                ArrayElementType::DateTime,
            )
            | (
                DataType::Time64(TimeUnit::Nanosecond),
                ArrayElementType::Time,
            )
            | (DataType::Utf8, ArrayElementType::String)
    );

    if already_target_type {
        return Ok(df.clone());
    }

    // Coerce based on target type
    let new_array: arrow::array::ArrayRef = match target_type {
        ArrayElementType::Boolean => match dtype {
            DataType::Utf8 => {
                let str_arr = as_str(column)?;
                let bool_vec: Vec<Option<bool>> = (0..str_arr.len())
                    .enumerate()
                    .map(|(idx, i)| {
                        if str_arr.is_null(i) {
                            Ok(None)
                        } else {
                            match str_arr.value(i).to_lowercase().as_str() {
                                "true" | "yes" | "1" => Ok(Some(true)),
                                "false" | "no" | "0" => Ok(Some(false)),
                                s => Err(GgsqlError::ValidationError(format!(
                                    "Column '{}' row {}: Cannot coerce string '{}' to boolean",
                                    column_name, idx, s
                                ))),
                            }
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                new_bool_array(bool_vec)
            }
            DataType::Int64 | DataType::Int32 | DataType::Float64 | DataType::Float32 => {
                let f64_col = cast_array(column, &DataType::Float64)?;
                let f64_arr = as_f64(&f64_col)?;
                let bool_vec: Vec<Option<bool>> = (0..f64_arr.len())
                    .map(|i| {
                        if f64_arr.is_null(i) {
                            None
                        } else {
                            Some(f64_arr.value(i) != 0.0)
                        }
                    })
                    .collect();
                new_bool_array(bool_vec)
            }
            _ => {
                return Err(GgsqlError::ValidationError(format!(
                    "Cannot coerce column '{}' of type {:?} to boolean",
                    column_name, dtype
                )));
            }
        },

        ArrayElementType::Number => cast_array(column, &DataType::Float64).map_err(|e| {
            GgsqlError::ValidationError(format!(
                "Cannot coerce column '{}' to number: {}",
                column_name, e
            ))
        })?,

        ArrayElementType::Date => match DataKind::of(dtype) {
            // Temporal → date: truncate to the day. Tables handed over via
            // `Reader::register()` reach here without whatever normalization
            // the reader applies to its own catalog, so a Timestamp column
            // must coerce directly rather than only by upstream luck.
            DataKind::Date | DataKind::Timestamp => {
                cast_array(column, &DataType::Date32).map_err(|e| {
                    GgsqlError::ValidationError(format!(
                        "Cannot coerce column '{}' from {:?} to date: {}",
                        column_name, dtype, e
                    ))
                })?
            }
            DataKind::String => {
                // The parser below works on Utf8; widen other string
                // representations to it first.
                let utf8_col;
                let column = if matches!(dtype, DataType::Utf8) {
                    column
                } else {
                    utf8_col = cast_array(column, &DataType::Utf8).map_err(|e| {
                        GgsqlError::ValidationError(format!(
                            "Cannot coerce column '{}' from {:?} to date: {}",
                            column_name, dtype, e
                        ))
                    })?;
                    &utf8_col
                };
                let str_arr = as_str(column)?;
                let date_vec: Vec<Option<i32>> = (0..str_arr.len())
                        .enumerate()
                        .map(|(idx, i)| {
                            if str_arr.is_null(i) {
                                Ok(None)
                            } else {
                                let s = str_arr.value(i);
                                // Accept datetime strings too, truncating to
                                // the date: some drivers hand temporal columns
                                // back as strings, and a stat may have
                                // produced datetimes on a date axis.
                                let parsed = ArrayElement::from_date_string(s)
                                    .and_then(|e| match e {
                                        ArrayElement::Date(d) => Some(d),
                                        _ => None,
                                    })
                                    .or_else(|| {
                                        ArrayElement::from_datetime_string(s).and_then(|e| match e
                                        {
                                            ArrayElement::DateTime(dt) => {
                                                Some((dt.div_euclid(MICROS_PER_DAY as i64))
                                                    as i32)
                                            }
                                            _ => None,
                                        })
                                    });
                                parsed
                                    .ok_or_else(|| {
                                        GgsqlError::ValidationError(format!(
                                            "Column '{}' row {}: Cannot coerce string '{}' to date (expected YYYY-MM-DD)",
                                            column_name, idx, s
                                        ))
                                    })
                                    .map(Some)
                            }
                        })
                        .collect::<Result<Vec<_>>>()?;
                let i32_arr = new_i32_array(date_vec);
                cast_array(&i32_arr, &DataType::Date32)?
            }
            _ => {
                return Err(GgsqlError::ValidationError(format!(
                    "Cannot coerce column '{}' of type {:?} to date",
                    column_name, dtype
                )));
            }
        },

        ArrayElementType::DateTime => match dtype {
            // Timestamp with a non-microsecond unit (or Date64): normalize to
            // microseconds. Readers hand back whatever unit their backend
            // uses (e.g. SQLite parses datetime text to milliseconds), and
            // layers sharing an axis must agree on the unit.
            DataType::Timestamp(_, _) | DataType::Date64 => {
                cast_array(column, &DataType::Timestamp(TimeUnit::Microsecond, None)).map_err(
                    |e| {
                        GgsqlError::ValidationError(format!(
                            "Cannot coerce column '{}' from {:?} to datetime: {}",
                            column_name, dtype, e
                        ))
                    },
                )?
            }
            // Date → Datetime upcast (a date is midnight on that day). Stats
            // like smooth return timestamps even for date axes, so the other
            // layers' date columns arrive here unconverted.
            DataType::Date32 => {
                cast_array(column, &DataType::Timestamp(TimeUnit::Microsecond, None)).map_err(
                    |e| {
                        GgsqlError::ValidationError(format!(
                            "Cannot coerce column '{}' from date to datetime: {}",
                            column_name, e
                        ))
                    },
                )?
            }
            DataType::Utf8 => {
                let str_arr = as_str(column)?;
                let dt_vec: Vec<Option<i64>> = (0..str_arr.len())
                    .enumerate()
                    .map(|(idx, i)| {
                        if str_arr.is_null(i) {
                            Ok(None)
                        } else {
                            let s = str_arr.value(i);
                            ArrayElement::from_datetime_string(s)
                                .and_then(|e| match e {
                                    ArrayElement::DateTime(dt) => Some(dt),
                                    _ => None,
                                })
                                .ok_or_else(|| {
                                    GgsqlError::ValidationError(format!(
                                        "Column '{}' row {}: Cannot coerce string '{}' to datetime",
                                        column_name, idx, s
                                    ))
                                })
                                .map(Some)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let i64_arr = new_i64_array(dt_vec);
                cast_array(&i64_arr, &DataType::Timestamp(TimeUnit::Microsecond, None))?
            }
            _ => {
                return Err(GgsqlError::ValidationError(format!(
                    "Cannot coerce column '{}' of type {:?} to datetime",
                    column_name, dtype
                )));
            }
        },

        ArrayElementType::Time => match dtype {
            // Time with a different unit: normalize to nanoseconds. Readers
            // hand back whatever unit their backend uses (e.g. DuckDB's TIME
            // is microseconds), and layers sharing an axis must agree on the
            // unit.
            DataType::Time32(_) | DataType::Time64(_) => {
                cast_array(column, &DataType::Time64(TimeUnit::Nanosecond)).map_err(|e| {
                    GgsqlError::ValidationError(format!(
                        "Cannot coerce column '{}' from {:?} to time: {}",
                        column_name, dtype, e
                    ))
                })?
            }
            DataType::Utf8 => {
                let str_arr = as_str(column)?;
                let time_vec: Vec<Option<i64>> = (0..str_arr.len())
                        .enumerate()
                        .map(|(idx, i)| {
                            if str_arr.is_null(i) {
                                Ok(None)
                            } else {
                                let s = str_arr.value(i);
                                ArrayElement::from_time_string(s)
                                    .and_then(|e| match e {
                                        ArrayElement::Time(t) => Some(t),
                                        _ => None,
                                    })
                                    .ok_or_else(|| {
                                        GgsqlError::ValidationError(format!(
                                            "Column '{}' row {}: Cannot coerce string '{}' to time (expected HH:MM:SS)",
                                            column_name, idx, s
                                        ))
                                    })
                                    .map(Some)
                            }
                        })
                        .collect::<Result<Vec<_>>>()?;
                let i64_arr = new_i64_array(time_vec);
                cast_array(&i64_arr, &DataType::Time64(TimeUnit::Nanosecond))?
            }
            _ => {
                return Err(GgsqlError::ValidationError(format!(
                    "Cannot coerce column '{}' of type {:?} to time",
                    column_name, dtype
                )));
            }
        },

        ArrayElementType::String => cast_array(column, &DataType::Utf8).map_err(|e| {
            GgsqlError::ValidationError(format!(
                "Cannot coerce column '{}' to string: {}",
                column_name, e
            ))
        })?,
    };

    // Replace the column in the DataFrame
    df.with_column(column_name, new_array)
        .map_err(|e| GgsqlError::ValidationError(format!("Failed to replace column: {}", e)))
}

/// Coerce columns mapped to an aesthetic in all relevant DataFrames.
///
/// This function finds all columns mapped to the given aesthetic across all layers
/// and coerces them to the target type.
pub fn coerce_aesthetic_columns(
    layers: &[Layer],
    data_map: &mut HashMap<String, DataFrame>,
    aesthetic: &str,
    target_type: ArrayElementType,
    aesthetic_ctx: &AestheticContext,
) -> Result<()> {
    let aesthetics_to_check = aesthetic_ctx
        .internal_position_family(aesthetic)
        .map(|f| f.to_vec())
        .unwrap_or_else(|| vec![aesthetic.to_string()]);

    // Track which (data_key, column_name) pairs we've already coerced
    let mut coerced: HashSet<(String, String)> = HashSet::new();

    // Check each layer's mapping - every layer has its own data
    for (i, layer) in layers.iter().enumerate() {
        let layer_key = naming::layer_key(i);

        for aes_name in &aesthetics_to_check {
            if let Some(AestheticValue::Column { name, .. }) = layer.mappings.get(aes_name) {
                // Skip if layer doesn't have data
                if !data_map.contains_key(&layer_key) {
                    continue;
                }

                // Skip if already coerced
                let key = (layer_key.clone(), name.clone());
                if coerced.contains(&key) {
                    continue;
                }

                // Check if column exists in this DataFrame
                if let Some(df) = data_map.get(&layer_key) {
                    if df.column(name).is_ok() {
                        let coerced_df = coerce_column_to_type(df, name, target_type)?;
                        data_map.insert(layer_key.clone(), coerced_df);
                        coerced.insert(key);
                    }
                }
            }
        }
    }

    Ok(())
}

// =============================================================================
// Scale Resolution
// =============================================================================

/// Resolve scale properties from data after materialization.
///
/// For each scale, this function:
/// 1. Infers target type and coerces columns if needed
/// 2. Infers scale_type from column data types if not explicitly set
/// 3. Uses the unified `resolve` method to fill in input_range, transform, and breaks
/// 4. Resolves output_range if not already set
///
/// The function inspects columns mapped to the aesthetic (including family
/// members like xmin/xmax for "x") and computes appropriate ranges.
///
/// Scales that were already resolved pre-stat (Binned scales) are skipped.
pub fn resolve_scales(spec: &mut Plot, data_map: &mut HashMap<String, DataFrame>) -> Result<()> {
    use crate::plot::scale::ScaleDataContext;

    let aesthetic_ctx = spec.get_aesthetic_context();

    // Determine if polar is a full circle (for zero expansion on theta)
    // A polar coord is "full circle" when end is None or equals start
    let (is_polar, polar_is_full_circle) = spec
        .project
        .as_ref()
        .map(|p| {
            let is_polar = p.coord.coord_kind() == CoordKind::Polar;
            if !is_polar {
                return (false, false);
            }
            // Check if it's a full circle: end is None or equals start
            let start = match p.properties.get("start") {
                Some(ParameterValue::Number(n)) => *n,
                _ => 0.0,
            };
            let end = match p.properties.get("end") {
                Some(ParameterValue::Number(n)) => Some(*n),
                _ => None,
            };
            let is_full_circle = end.is_none() || end == Some(start);
            (true, is_full_circle)
        })
        .unwrap_or((false, false));

    let free_aesthetics: HashSet<String> = match &spec.facet {
        Some(facet) => spec
            .scales
            .iter()
            .filter(|s| facet.is_free(&s.aesthetic))
            .map(|s| s.aesthetic.clone())
            .collect(),
        None => HashSet::new(),
    };
    let mut panel_templates: HashMap<String, Scale> = HashMap::new();

    for idx in 0..spec.scales.len() {
        // Clone aesthetic to avoid borrow issues with find_columns_for_aesthetic
        let aesthetic = spec.scales[idx].aesthetic.clone();

        // Skip scales that were already resolved pre-stat (e.g., Binned scales)
        // (resolve_output_range is now handled inside the unified resolve() method)
        if spec.scales[idx].resolved {
            continue;
        }

        if free_aesthetics.contains(&aesthetic) {
            panel_templates.insert(aesthetic.clone(), spec.scales[idx].clone());
        }

        // Reconcile a temporal transform with the materialized data. The
        // transform was inferred from the source schema, but a stat may have
        // changed a column's temporal flavour since (e.g. smooth computes
        // over epoch numbers and returns timestamps even for a date axis).
        // Re-infer from the actual data so coercion and labelling use the
        // right flavour; user-explicit transforms (VIA ...) are kept.
        if !spec.scales[idx].explicit_transform {
            let temporal_transform = spec.scales[idx]
                .transform
                .as_ref()
                .map(|t| t.transform_kind())
                .is_some_and(|k| {
                    matches!(
                        k,
                        TransformKind::Date | TransformKind::DateTime | TransformKind::Time
                    )
                });
            if temporal_transform {
                let column_dtypes: Vec<arrow::datatypes::DataType> =
                    find_columns_for_aesthetic(&spec.layers, &aesthetic, data_map, &aesthetic_ctx)
                        .iter()
                        .map(|c| c.data_type().clone())
                        .filter(|dt| {
                            matches!(
                                dt,
                                arrow::datatypes::DataType::Date32
                                    | arrow::datatypes::DataType::Date64
                                    | arrow::datatypes::DataType::Timestamp(_, _)
                                    | arrow::datatypes::DataType::Time32(_)
                                    | arrow::datatypes::DataType::Time64(_)
                            )
                        })
                        .collect();
                if !column_dtypes.is_empty() {
                    if let Ok(common_dtype) = crate::plot::scale::coerce_dtypes(&column_dtypes) {
                        // A temporal transform is mutually exclusive with a
                        // map projection: projections stamp their position
                        // scales with TransformKind::Geographic, so a scale
                        // that reaches this branch is never a map scale.
                        let kind = infer_transform(&spec.scales[idx], &common_dtype, false);
                        if Some(kind)
                            != spec.scales[idx]
                                .transform
                                .as_ref()
                                .map(|t| t.transform_kind())
                        {
                            spec.scales[idx].transform = Some(Transform::from_kind(kind));
                        }
                    }
                }
            }
        }

        // Infer target type and coerce columns if needed
        // This enables e.g. SCALE DISCRETE color FROM [true, false] to coerce string "true"/"false" to boolean
        if let Some(target_type) = infer_scale_target_type(&spec.scales[idx]) {
            coerce_aesthetic_columns(
                &spec.layers,
                data_map,
                &aesthetic,
                target_type,
                &aesthetic_ctx,
            )?;
        }

        // Find column references for this aesthetic (including family members)
        // NOTE: Must be called AFTER coercion so column types are correct
        let column_refs =
            find_columns_for_aesthetic(&spec.layers, &aesthetic, data_map, &aesthetic_ctx);

        if column_refs.is_empty() {
            continue;
        }

        // Infer scale_type if not already set (fallback - usually already inferred
        // by create_missing_scales_post_stat() which runs before position adjustments)
        if spec.scales[idx].scale_type.is_none() {
            spec.scales[idx].scale_type = Some(ScaleType::infer_for_aesthetic(
                column_refs[0].data_type(),
                &aesthetic,
            ));
        }

        // Clone scale_type (cheap Arc clone) to avoid borrow conflict with mutations
        let scale_type = spec.scales[idx].scale_type.clone();
        if let Some(st) = scale_type {
            // Determine if this scale uses discrete input range (unique values vs min/max)
            let use_discrete_range = st.uses_discrete_input_range();

            // Build context from actual data columns
            let mut context = ScaleDataContext::from_columns(&column_refs, use_discrete_range);

            // A user-requested transform with a restricted domain (e.g. log
            // excludes non-positive values) can't map out-of-domain data, so
            // infer the range from in-domain values only.
            if let Some(transform) = &spec.scales[idx].transform {
                context.restrict_to_domain(&column_refs, transform.allowed_domain());
            }

            // For polar full-circle theta (pos2), use zero expansion
            if is_polar && polar_is_full_circle && aesthetic == "pos2" {
                context.default_expand = Some((0.0, 0.0));
            }

            // Use unified resolve method (includes resolve_output_range)
            let display_aes = aesthetic_ctx.map_internal_to_user(&aesthetic);
            st.resolve(&mut spec.scales[idx], &context, &aesthetic)
                .map_err(|e| {
                    GgsqlError::ValidationError(format!("Scale '{}': {}", display_aes, e))
                })?;
        }
    }

    // Per-panel resolution for positional scales on a free facet dimension.
    if !free_aesthetics.is_empty() {
        resolve_panel_scales(
            spec,
            data_map,
            &free_aesthetics,
            panel_templates,
            is_polar && polar_is_full_circle,
        )?;
    }

    Ok(())
}

/// Resolve per-panel domains, breaks, and labels for every positional scale on
/// a `free` facet dimension, storing them in [`Scale::panels`] (indexed by the
/// canonical panel order, see [`crate::plot::facet::panels`]).
///
/// Writers consume these verbatim: they must not derive per-panel positional
/// extents themselves. Each panel is resolved with the *same* machinery as the
/// global scale (`ScaleType::resolve`) run over the panel's own rows, so a free
/// panel gets exactly the domain, expansion, breaks, and labels a fixed axis
/// over the same data would get. Two exceptions:
///
/// - **Discrete/ordinal** domains are the global domain narrowed to the
///   categories present in the panel, kept in the global order (rather than the
///   panel's first-seen order), so panels agree on level placement.
/// - **Binned** scales keep the globally resolved bin edges — bins are
///   resolved pre-stat and must not be recomputed per panel — narrowed to the
///   window of bins the panel's data occupies.
///
/// A scale with an explicit user `FROM` domain resolves to that same domain in
/// every panel (explicit settings apply uniformly; only computed values are
/// per-panel). An empty panel gets a `None` entry; consumers fall back to the
/// shared scale there.
fn resolve_panel_scales(
    spec: &mut Plot,
    data_map: &HashMap<String, DataFrame>,
    free_aesthetics: &HashSet<String>,
    templates: HashMap<String, Scale>,
    polar_zero_expand: bool,
) -> Result<()> {
    use crate::plot::facet::panels;
    use crate::plot::scale::ScaleDataContext;

    let layer0 = data_map.get(&naming::layer_key(0)).ok_or_else(|| {
        GgsqlError::InternalError("Missing layer 0 data for panel scale resolution".to_string())
    })?;
    let panel_keys = panels::panel_keys(spec, layer0)?;
    if panel_keys.is_empty() {
        return Ok(());
    }
    let aesthetic_ctx = spec.get_aesthetic_context();

    for aesthetic in free_aesthetics {
        let Some(idx) = spec.scales.iter().position(|s| &s.aesthetic == aesthetic) else {
            continue;
        };
        let Some(st) = spec.scales[idx].scale_type.clone() else {
            continue;
        };
        let kind = st.scale_type_kind();
        // An identity scale passes values through; there is no domain to free.
        if kind == ScaleTypeKind::Identity {
            continue;
        }

        let locations =
            find_column_locations_for_aesthetic(&spec.layers, aesthetic, data_map, &aesthetic_ctx);
        if locations.is_empty() {
            continue;
        }

        let mut entries: Vec<Option<crate::plot::PanelScale>> =
            Vec::with_capacity(panel_keys.len());
        for pk in &panel_keys {
            // Slice every training column to this panel's rows. A layer with no
            // facet column belongs to every panel whole.
            let mut owned: Vec<ArrayRef> = Vec::with_capacity(locations.len());
            let mut total_rows = 0usize;
            for (layer_key, column) in &locations {
                let df = data_map.get(layer_key).ok_or_else(|| {
                    GgsqlError::InternalError(format!(
                        "Missing data for layer '{}' during panel scale resolution",
                        layer_key
                    ))
                })?;
                let array = df.column(column).map_err(|e| {
                    GgsqlError::InternalError(format!(
                        "Missing column '{}' during panel scale resolution: {}",
                        column, e
                    ))
                })?;
                match panels::rows_in_panel(df, pk)? {
                    Some(row_idx) => {
                        total_rows += row_idx.len();
                        owned.push(panels::take_rows(array, &row_idx)?);
                    }
                    None => {
                        total_rows += array.len();
                        owned.push(array.clone());
                    }
                }
            }
            if total_rows == 0 {
                entries.push(None);
                continue;
            }

            let entry = if kind == ScaleTypeKind::Binned {
                resolve_binned_panel(&spec.scales[idx], &owned)
            } else {
                let column_refs: Vec<&ArrayRef> = owned.iter().collect();
                let mut context =
                    ScaleDataContext::from_columns(&column_refs, st.uses_discrete_input_range());
                // Same in-domain restriction as the global resolution above.
                if let Some(transform) = &spec.scales[idx].transform {
                    context.restrict_to_domain(&column_refs, transform.allowed_domain());
                }
                if polar_zero_expand && aesthetic == "pos2" {
                    context.default_expand = Some((0.0, 0.0));
                }
                let mut panel_scale = templates.get(aesthetic).cloned().ok_or_else(|| {
                    GgsqlError::InternalError(format!(
                        "Missing pre-resolution template for free scale '{}'",
                        aesthetic
                    ))
                })?;
                let display_aes = aesthetic_ctx.map_internal_to_user(aesthetic);
                st.resolve(&mut panel_scale, &context, aesthetic)
                    .map_err(|e| {
                        GgsqlError::ValidationError(format!("Scale '{}': {}", display_aes, e))
                    })?;

                // Keep the panel's categories in the *global* domain order, so
                // every panel places a given level at the same position.
                if matches!(kind, ScaleTypeKind::Discrete | ScaleTypeKind::Ordinal) {
                    narrow_discrete_domain(&mut panel_scale, &spec.scales[idx]);
                }

                Some(crate::plot::PanelScale {
                    input_range: panel_scale.input_range.clone().unwrap_or_default(),
                    breaks: panel_scale.labelled_breaks(),
                    minor_breaks: panel_scale.numeric_minor_breaks(),
                })
            };
            entries.push(entry);
        }
        spec.scales[idx].panels = Some(entries);
    }

    Ok(())
}

/// Narrow a per-panel resolved discrete/ordinal domain to the categories that
/// also exist in the global domain, in the global domain's order.
fn narrow_discrete_domain(panel_scale: &mut Scale, global_scale: &Scale) {
    let (Some(global_range), Some(panel_range)) = (
        global_scale.input_range.as_ref(),
        panel_scale.input_range.as_ref(),
    ) else {
        return;
    };
    let present: HashSet<String> = panel_range.iter().map(|e| e.to_key_string()).collect();
    panel_scale.input_range = Some(
        global_range
            .iter()
            .filter(|e| present.contains(&e.to_key_string()))
            .cloned()
            .collect(),
    );
}

/// Per-panel resolution for a **binned** free dimension: the globally resolved
/// bin edges, narrowed to the window of bins the panel's data occupies. Core
/// never invents bin boundaries — it only selects from the edges the global
/// scale resolved. Edges and domain narrow together because a binned axis
/// derives band width from its edge count.
///
/// `None` when the scale has no usable bins or the panel has no finite extent.
fn resolve_binned_panel(scale: &Scale, columns: &[ArrayRef]) -> Option<crate::plot::PanelScale> {
    use crate::array_util::cast_array;

    let Some(ParameterValue::Array(edge_elements)) = scale.properties.get("breaks") else {
        return None;
    };
    if edge_elements.len() < 2 {
        return None;
    }
    let edges: Vec<f64> = edge_elements.iter().filter_map(|e| e.to_f64()).collect();
    if edges.len() != edge_elements.len() {
        return None;
    }

    // The panel's finite numeric extent across all training columns.
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for array in columns {
        let casted = cast_array(array, &arrow::datatypes::DataType::Float64).ok()?;
        let values = crate::array_util::as_f64(&casted).ok()?;
        for v in values.iter().flatten() {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    }
    if !(lo.is_finite() && hi.is_finite()) {
        return None;
    }

    // The inclusive window of bins covering the panel's extent: the bin whose
    // lower edge starts at or below `lo` through the bin whose upper edge
    // reaches `hi`.
    let n = edges.len();
    let first = (0..n - 1).rev().find(|&i| edges[i] <= lo).unwrap_or(0);
    let last = (1..n)
        .find(|&j| edges[j] >= hi)
        .unwrap_or(n - 1)
        .max(first + 1)
        .min(n - 1);

    let window_elements: Vec<ArrayElement> = edge_elements[first..=last].to_vec();
    let (lo_edge, hi_edge) = (edges[first], edges[last]);
    let breaks = scale
        .labelled_breaks()
        .into_iter()
        .filter(|(pos, _)| *pos >= lo_edge && *pos <= hi_edge)
        .collect();

    Some(crate::plot::PanelScale {
        input_range: vec![
            window_elements
                .first()
                .cloned()
                .unwrap_or(ArrayElement::Null),
            window_elements
                .last()
                .cloned()
                .unwrap_or(ArrayElement::Null),
        ],
        breaks,
        minor_breaks: None,
    })
}

/// Find all columns for an aesthetic (including family members like xmin/xmax for "x").
/// Each mapping is looked up in its corresponding data source.
/// Returns references to the Columns found.
///
/// Note: Global mappings have already been merged into layer mappings at this point.
pub fn find_columns_for_aesthetic<'a>(
    layers: &[Layer],
    aesthetic: &str,
    data_map: &'a HashMap<String, DataFrame>,
    aesthetic_ctx: &AestheticContext,
) -> Vec<&'a ArrayRef> {
    find_column_locations_for_aesthetic(layers, aesthetic, data_map, aesthetic_ctx)
        .into_iter()
        .filter_map(|(layer_key, name)| data_map.get(&layer_key)?.column(&name).ok())
        .collect()
}

/// Like [`find_columns_for_aesthetic`], but returns `(layer_key, column_name)`
/// locations instead of column references, so callers can slice the columns
/// (e.g., to a facet panel's rows) before reading them.
fn find_column_locations_for_aesthetic(
    layers: &[Layer],
    aesthetic: &str,
    data_map: &HashMap<String, DataFrame>,
    aesthetic_ctx: &AestheticContext,
) -> Vec<(String, String)> {
    let mut locations = Vec::new();
    let aesthetics_to_check = aesthetic_ctx
        .internal_position_family(aesthetic)
        .map(|f| f.to_vec())
        .unwrap_or_else(|| vec![aesthetic.to_string()]);

    // Check each layer's mapping - every layer has its own data
    for (i, layer) in layers.iter().enumerate() {
        let layer_key = naming::layer_key(i);
        if let Some(df) = data_map.get(&layer_key) {
            for aes_name in &aesthetics_to_check {
                if let Some(AestheticValue::Column { name, .. }) = layer.mappings.get(aes_name) {
                    // Regular columns (data and position annotations) participate in scale training
                    if df.column(name).is_ok() {
                        locations.push((layer_key.clone(), name.clone()));
                    }
                }
                // AnnotationColumn and Literal don't participate in scale training
            }
        }
    }

    locations
}

// =============================================================================
// Out-of-Bounds (OOB) Handling
// =============================================================================

/// Apply out-of-bounds handling to data based on scale oob properties.
///
/// For each scale with `oob != "keep"`, this function transforms the data:
/// - `censor`: Filter out rows where the aesthetic's column values fall outside the input range
/// - `squish`: Clamp column values to the input range limits (continuous only)
///
/// After all OOB transformations, filters out NULL rows for columns where:
/// - The scale has an explicit input range, AND
/// - NULL is not part of the explicit input range
pub fn apply_scale_oob(spec: &Plot, data_map: &mut HashMap<String, DataFrame>) -> Result<()> {
    let aesthetic_ctx = spec.get_aesthetic_context();

    // First pass: apply OOB transformations (censor sets to NULL, squish clamps)
    for scale in &spec.scales {
        // Get oob mode:
        // - If explicitly set, use that value (skip if "keep")
        // - If not set but has explicit input range, use default for aesthetic
        // - Otherwise skip
        let oob_mode = match scale.properties.get("oob") {
            Some(ParameterValue::String(s)) => s.as_str(),
            None if scale.explicit_input_range => default_oob(&scale.aesthetic),
            _ => continue,
        };
        // Validated upstream against OOB_VALUES_*; "keep" means no OOB pass.
        let oob_policy = match zygos::OobPolicy::from_name(oob_mode) {
            Some(p) if p != zygos::OobPolicy::Keep => p,
            _ => continue,
        };

        // Get input range, skip if none
        let input_range = match &scale.input_range {
            Some(r) if !r.is_empty() => r,
            _ => continue,
        };

        // Find all (data_key, column_name) pairs for this aesthetic
        let column_sources = find_columns_for_aesthetic_with_sources(
            &spec.layers,
            &scale.aesthetic,
            data_map,
            &aesthetic_ctx,
        );

        // Helper to check if element is numeric-like (Number, Date, DateTime, Time)
        fn is_numeric_element(elem: &ArrayElement) -> bool {
            matches!(
                elem,
                ArrayElement::Number(_)
                    | ArrayElement::Date(_)
                    | ArrayElement::DateTime(_)
                    | ArrayElement::Time(_)
            )
        }

        // Helper to extract numeric value from element (dates are days, datetime is µs, etc.)
        fn extract_numeric(elem: &ArrayElement) -> Option<f64> {
            match elem {
                ArrayElement::Number(n) => Some(*n),
                ArrayElement::Date(d) => Some(*d as f64),
                ArrayElement::DateTime(dt) => Some(*dt as f64),
                ArrayElement::Time(t) => Some(*t as f64),
                _ => None,
            }
        }

        // Determine if this is a numeric or discrete range
        let is_numeric_range = is_numeric_element(&input_range[0])
            && input_range.get(1).is_some_and(is_numeric_element);

        // Apply transformation to each (data_key, column_name) pair
        for (data_key, col_name) in column_sources {
            if let Some(df) = data_map.get(&data_key) {
                // Skip if column doesn't exist in this data source
                if df.column(&col_name).is_err() {
                    continue;
                }

                let transformed = if is_numeric_range {
                    // Numeric range - extract min/max (works for Number, Date, DateTime, Time)
                    let (range_min, range_max) = match (
                        extract_numeric(&input_range[0]),
                        input_range.get(1).and_then(extract_numeric),
                    ) {
                        (Some(lo), Some(hi)) => (lo, hi),
                        _ => continue,
                    };
                    apply_oob_to_column_numeric(df, &col_name, range_min, range_max, oob_policy)?
                } else {
                    // Discrete range - collect allowed values as strings using to_key_string
                    let allowed_values: HashSet<String> = input_range
                        .iter()
                        .filter(|elem| !matches!(elem, ArrayElement::Null))
                        .map(|elem| elem.to_key_string())
                        .collect();
                    apply_oob_to_column_discrete(df, &col_name, &allowed_values, oob_policy)?
                };
                data_map.insert(data_key, transformed);
            }
        }
    }

    // Second pass: filter out NULL rows for scales with explicit input ranges.
    // This handles NULLs created by both pre-stat SQL censoring and post-stat OOB censor.
    // Only filter on aesthetics that are required by the layer's geom — optional/delayed
    // aesthetics (e.g. boxplot's pos2end) can be legitimately NULL.
    for scale in &spec.scales {
        // Only filter if explicit input range AND NULL is not in the range
        let should_filter_nulls = scale.explicit_input_range
            && scale
                .input_range
                .as_ref()
                .is_some_and(|range| !range.iter().any(|elem| matches!(elem, ArrayElement::Null)));

        if !should_filter_nulls {
            continue;
        }

        let family = aesthetic_ctx
            .internal_position_family(&scale.aesthetic)
            .map(|f| f.to_vec())
            .unwrap_or_else(|| vec![scale.aesthetic.clone()]);

        for (i, layer) in spec.layers.iter().enumerate() {
            let layer_key = naming::layer_key(i);
            if !data_map.contains_key(&layer_key) {
                continue;
            }
            let geom_aesthetics = layer.geom.aesthetics();
            for aes_name in &family {
                if !geom_aesthetics.is_required(aes_name) {
                    continue;
                }
                if let Some(AestheticValue::Column { name, .. }) =
                    layer.mappings.get(aes_name.as_str())
                {
                    let col_name = name.clone();
                    if let Some(df) = data_map.get(&layer_key) {
                        if df.column(&col_name).is_ok() {
                            let filtered = filter_null_rows(df, &col_name)?;
                            data_map.insert(layer_key.clone(), filtered);
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Find all (data_key, column_name) pairs for an aesthetic (including family members).
/// Returns tuples of (data source key, column name) for use in transformations.
///
/// Note: Global mappings have already been merged into layer mappings at this point.
pub fn find_columns_for_aesthetic_with_sources(
    layers: &[Layer],
    aesthetic: &str,
    data_map: &HashMap<String, DataFrame>,
    aesthetic_ctx: &AestheticContext,
) -> Vec<(String, String)> {
    let mut results = Vec::new();
    let aesthetics_to_check = aesthetic_ctx
        .internal_position_family(aesthetic)
        .map(|f| f.to_vec())
        .unwrap_or_else(|| vec![aesthetic.to_string()]);

    // Check each layer's mapping - every layer has its own data
    for (i, layer) in layers.iter().enumerate() {
        let layer_key = naming::layer_key(i);

        // Skip if layer doesn't have data
        if !data_map.contains_key(&layer_key) {
            continue;
        }

        for aes_name in &aesthetics_to_check {
            if let Some(AestheticValue::Column { name, .. }) = layer.mappings.get(aes_name) {
                results.push((layer_key.clone(), name.clone()));
            }
        }
    }

    results
}

/// Apply oob transformation to a single numeric column in a DataFrame.
pub fn apply_oob_to_column_numeric(
    df: &DataFrame,
    col_name: &str,
    range_min: f64,
    range_max: f64,
    oob_policy: zygos::OobPolicy,
) -> Result<DataFrame> {
    use crate::array_util::*;
    use arrow::array::Array;
    use arrow::datatypes::DataType;

    let col = df.column(col_name)?;

    // Try to cast column to f64 for comparison
    let f64_col = cast_array(col, &DataType::Float64).map_err(|_| {
        GgsqlError::ValidationError(format!(
            "Cannot apply oob to non-numeric column '{}'",
            col_name
        ))
    })?;

    let f64_arr = as_f64(&f64_col)?;

    match oob_policy {
        zygos::OobPolicy::Censor => {
            // Filter out rows where values are outside [range_min, range_max].
            let mask_values: Vec<bool> = (0..f64_arr.len())
                .map(|i| {
                    if f64_arr.is_null(i) {
                        true // Keep nulls
                    } else {
                        oob_policy
                            .apply(f64_arr.value(i), range_min, range_max)
                            .is_some()
                    }
                })
                .collect();

            // Filter all columns using the mask
            let mask = arrow::array::BooleanArray::from(mask_values);
            let mut new_columns = Vec::new();
            let schema = df.schema();
            for (i, field) in schema.fields().iter().enumerate() {
                let col_arr = df.get_columns()[i].clone();
                let filtered = arrow::compute::filter(&col_arr, &mask)
                    .map_err(|e| GgsqlError::InternalError(format!("Failed to filter: {}", e)))?;
                new_columns.push((field.name().as_str(), filtered));
            }
            DataFrame::new(new_columns)
        }
        zygos::OobPolicy::Squish => {
            // Clamp values to [range_min, range_max]
            let clamped: Vec<Option<f64>> = (0..f64_arr.len())
                .map(|i| {
                    if f64_arr.is_null(i) {
                        None
                    } else {
                        oob_policy.apply(f64_arr.value(i), range_min, range_max)
                    }
                })
                .collect();

            let clamped_array = new_f64_array(clamped);

            // Restore temporal type if original column was temporal
            let original_dtype = col.data_type().clone();
            let restored_array = match &original_dtype {
                DataType::Date32 | DataType::Timestamp(_, _) | DataType::Time64(_) => {
                    cast_array(&clamped_array, &original_dtype).map_err(|e| {
                        GgsqlError::InternalError(format!(
                            "Failed to restore temporal type for '{}': {}",
                            col_name, e
                        ))
                    })?
                }
                _ => clamped_array,
            };

            df.with_column(col_name, restored_array)
                .map_err(|e| GgsqlError::InternalError(format!("Failed to replace column: {}", e)))
        }
        zygos::OobPolicy::Keep => Ok(df.clone()),
    }
}

/// Filter out rows where a column has NULL values.
///
/// Used after OOB transformations to remove rows that were censored to NULL.
pub fn filter_null_rows(df: &DataFrame, col_name: &str) -> Result<DataFrame> {
    use arrow::array::Array;

    let col = df.column(col_name)?;

    // Build boolean mask: true where NOT null
    let mask_values: Vec<bool> = (0..col.len()).map(|i| !col.is_null(i)).collect();
    let mask = arrow::array::BooleanArray::from(mask_values);

    let mut new_columns = Vec::new();
    let schema = df.schema();
    for (i, field) in schema.fields().iter().enumerate() {
        let col_arr = df.get_columns()[i].clone();
        let filtered = arrow::compute::filter(&col_arr, &mask)
            .map_err(|e| GgsqlError::InternalError(format!("Failed to filter NULL rows: {}", e)))?;
        new_columns.push((field.name().as_str(), filtered));
    }
    DataFrame::new(new_columns)
}

/// Apply oob transformation to a single discrete/categorical column in a DataFrame.
///
/// For discrete scales, censoring sets out-of-range values to null (preserving all rows)
/// rather than filtering out entire rows. This allows other aesthetics to still be visualized.
pub fn apply_oob_to_column_discrete(
    df: &DataFrame,
    col_name: &str,
    allowed_values: &HashSet<String>,
    oob_policy: zygos::OobPolicy,
) -> Result<DataFrame> {
    use crate::array_util::*;
    use arrow::array::Array;

    // For discrete columns, only censor makes sense (squish is validated out earlier)
    if oob_policy != zygos::OobPolicy::Censor {
        return Ok(df.clone());
    }

    let col = df.column(col_name)?;

    // Build new string array: keep allowed values, set others to null
    let new_values: Vec<Option<String>> = (0..col.len())
        .map(|i| {
            if col.is_null(i) {
                None
            } else {
                let s = value_to_string(col, i);
                if allowed_values.contains(&s) {
                    Some(s)
                } else {
                    None // CENSOR to null (not filter row!)
                }
            }
        })
        .collect();

    let refs: Vec<Option<&str>> = new_values.iter().map(|o| o.as_deref()).collect();
    let new_array = new_str_array(refs);

    df.with_column(col_name, new_array)
        .map_err(|e| GgsqlError::InternalError(format!("Failed to replace column: {}", e)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plot::{ArrayElement, Parameters};
    use crate::Geom;
    use arrow::datatypes::DataType;

    #[test]
    fn test_aesthetic_context_internal_family() {
        // Test using AestheticContext for internal family lookups
        let ctx = AestheticContext::from_static(&["x", "y"], &[]);

        // Test internal primary aesthetics include all family members
        let pos1_family = ctx.internal_position_family("pos1").unwrap();
        assert!(pos1_family.iter().any(|s| s == "pos1"));
        assert!(pos1_family.iter().any(|s| s == "pos1min"));
        assert!(pos1_family.iter().any(|s| s == "pos1max"));
        assert!(pos1_family.iter().any(|s| s == "pos1end"));
        assert_eq!(pos1_family.len(), 4); // pos1, pos1min, pos1max, pos1end

        let pos2_family = ctx.internal_position_family("pos2").unwrap();
        assert!(pos2_family.iter().any(|s| s == "pos2"));
        assert!(pos2_family.iter().any(|s| s == "pos2min"));
        assert!(pos2_family.iter().any(|s| s == "pos2max"));
        assert!(pos2_family.iter().any(|s| s == "pos2end"));
        assert_eq!(pos2_family.len(), 4); // pos2, pos2min, pos2max, pos2end

        // Test material aesthetics don't have internal family
        assert!(ctx.internal_position_family("color").is_none());

        // Test internal variant aesthetics don't have internal family
        assert!(ctx.internal_position_family("pos1min").is_none());
    }

    #[test]
    fn test_scale_type_infer() {
        // Test numeric types -> Continuous
        assert_eq!(ScaleType::infer(&DataType::Int32), ScaleType::continuous());
        assert_eq!(ScaleType::infer(&DataType::Int64), ScaleType::continuous());
        assert_eq!(
            ScaleType::infer(&DataType::Float64),
            ScaleType::continuous()
        );
        assert_eq!(ScaleType::infer(&DataType::UInt16), ScaleType::continuous());

        // Temporal types now use Continuous scale (with temporal transforms)
        assert_eq!(ScaleType::infer(&DataType::Date32), ScaleType::continuous());
        assert_eq!(
            ScaleType::infer(&DataType::Timestamp(
                arrow::datatypes::TimeUnit::Microsecond,
                None
            )),
            ScaleType::continuous()
        );
        assert_eq!(
            ScaleType::infer(&DataType::Time64(arrow::datatypes::TimeUnit::Nanosecond)),
            ScaleType::continuous()
        );

        // Test discrete types
        assert_eq!(ScaleType::infer(&DataType::Utf8), ScaleType::discrete());
        assert_eq!(ScaleType::infer(&DataType::Boolean), ScaleType::discrete());
    }

    #[test]
    fn test_resolve_scales_infers_input_range() {
        use crate::df;

        // Create a Plot with a scale that needs range inference
        let mut spec = Plot::new();

        // Disable expansion for predictable test values
        let mut scale = crate::plot::Scale::new("pos1");
        scale.properties = crate::params! { "expand" => -0.0 };
        spec.scales.push(scale);
        // Simulate post-merge state: mapping is in layer
        let layer = Layer::new(Geom::point())
            .with_aesthetic("pos1".to_string(), AestheticValue::standard_column("value"));
        spec.layers.push(layer);

        // Create data with numeric values
        let df = df! {
            "value" => vec![1.0f64, 5.0, 10.0]
        }
        .unwrap();

        let mut data_map = HashMap::new();
        data_map.insert(naming::layer_key(0), df);

        // Resolve scales
        resolve_scales(&mut spec, &mut data_map).unwrap();

        // Check that both scale_type and input_range were inferred
        let scale = &spec.scales[0];
        assert_eq!(scale.scale_type, Some(ScaleType::continuous()));
        assert!(scale.input_range.is_some());

        let range = scale.input_range.as_ref().unwrap();
        assert_eq!(range.len(), 2);
        match (&range[0], &range[1]) {
            (ArrayElement::Number(min), ArrayElement::Number(max)) => {
                assert_eq!(*min, 1.0);
                assert_eq!(*max, 10.0);
            }
            _ => panic!("Expected Number elements"),
        }
    }

    #[test]
    fn test_resolve_scales_preserves_explicit_input_range() {
        use crate::df;

        // Create a Plot with a scale that already has a range
        let mut spec = Plot::new();

        let mut scale = crate::plot::Scale::new("pos1");
        scale.input_range = Some(vec![ArrayElement::Number(0.0), ArrayElement::Number(100.0)]);
        // Disable expansion for predictable test values
        scale.properties = crate::params! { "expand" => -0.0 };
        spec.scales.push(scale);
        // Simulate post-merge state: mapping is in layer
        let layer = Layer::new(Geom::point())
            .with_aesthetic("pos1".to_string(), AestheticValue::standard_column("value"));
        spec.layers.push(layer);

        // Create data with different values
        let df = df! {
            "value" => vec![1.0f64, 5.0, 10.0]
        }
        .unwrap();

        let mut data_map = HashMap::new();
        data_map.insert(naming::layer_key(0), df);

        // Resolve scales
        resolve_scales(&mut spec, &mut data_map).unwrap();

        // Check that explicit range was preserved (not overwritten with [1, 10])
        let scale = &spec.scales[0];
        let range = scale.input_range.as_ref().unwrap();
        match (&range[0], &range[1]) {
            (ArrayElement::Number(min), ArrayElement::Number(max)) => {
                assert_eq!(*min, 0.0); // Original explicit value
                assert_eq!(*max, 100.0); // Original explicit value
            }
            _ => panic!("Expected Number elements"),
        }
    }

    #[test]
    fn test_resolve_scales_from_aesthetic_family_input_range() {
        use crate::df;

        // Create a Plot where "pos2" scale should get range from pos2min and pos2max columns
        let mut spec = Plot::new();

        let scale = crate::plot::Scale::new("pos2");
        spec.scales.push(scale);
        // Simulate post-transformation state: mappings use internal names
        let layer = Layer::new(Geom::range())
            .with_aesthetic(
                "pos2min".to_string(),
                AestheticValue::standard_column("low"),
            )
            .with_aesthetic(
                "pos2max".to_string(),
                AestheticValue::standard_column("high"),
            );
        spec.layers.push(layer);

        // Create data where pos2min/pos2max columns have different ranges
        let df = df! {
            "low" => vec![5.0f64, 10.0, 15.0],
            "high" => vec![20.0f64, 25.0, 30.0]
        }
        .unwrap();

        let mut data_map = HashMap::new();
        data_map.insert(naming::layer_key(0), df);

        // Resolve scales
        resolve_scales(&mut spec, &mut data_map).unwrap();

        // Check that range was inferred from both pos2min and pos2max columns
        let scale = &spec.scales[0];
        assert!(scale.input_range.is_some());

        let range = scale.input_range.as_ref().unwrap();
        match (&range[0], &range[1]) {
            (ArrayElement::Number(min), ArrayElement::Number(max)) => {
                // Range should cover at least 5.0 to 30.0 (from low and high columns)
                // With default expansion, the actual range may be slightly wider
                assert!(*min <= 5.0, "min should be at most 5.0, got {}", min);
                assert!(*max >= 30.0, "max should be at least 30.0, got {}", max);
            }
            _ => panic!("Expected Number elements"),
        }
    }

    #[test]
    fn test_resolve_scales_partial_input_range_explicit_min_null_max() {
        use crate::df;

        // Create a Plot with a scale that has [0, null] (explicit min, infer max)
        let mut spec = Plot::new();

        let mut scale = crate::plot::Scale::new("pos1");
        scale.input_range = Some(vec![ArrayElement::Number(0.0), ArrayElement::Null]);
        // Disable expansion for predictable test values
        scale.properties = crate::params! { "expand" => -0.0 };
        spec.scales.push(scale);
        // Simulate post-merge state: mapping is in layer
        let layer = Layer::new(Geom::point())
            .with_aesthetic("pos1".to_string(), AestheticValue::standard_column("value"));
        spec.layers.push(layer);

        // Create data with values 1-10
        let df = df! {
            "value" => vec![1.0f64, 5.0, 10.0]
        }
        .unwrap();

        let mut data_map = HashMap::new();
        data_map.insert(naming::layer_key(0), df);

        // Resolve scales
        resolve_scales(&mut spec, &mut data_map).unwrap();

        // Check that range is [0, 10] (explicit min, inferred max)
        let scale = &spec.scales[0];
        let range = scale.input_range.as_ref().unwrap();
        match (&range[0], &range[1]) {
            (ArrayElement::Number(min), ArrayElement::Number(max)) => {
                assert_eq!(*min, 0.0); // Explicit value
                assert_eq!(*max, 10.0); // Inferred from data
            }
            _ => panic!("Expected Number elements"),
        }
    }

    #[test]
    fn test_resolve_scales_partial_input_range_null_min_explicit_max() {
        use crate::df;

        // Create a Plot with a scale that has [null, 100] (infer min, explicit max)
        let mut spec = Plot::new();

        let mut scale = crate::plot::Scale::new("pos1");
        scale.input_range = Some(vec![ArrayElement::Null, ArrayElement::Number(100.0)]);
        // Disable expansion for predictable test values
        scale.properties = crate::params! { "expand" => -0.0 };
        spec.scales.push(scale);
        // Simulate post-merge state: mapping is in layer
        let layer = Layer::new(Geom::point())
            .with_aesthetic("pos1".to_string(), AestheticValue::standard_column("value"));
        spec.layers.push(layer);

        // Create data with values 1-10
        let df = df! {
            "value" => vec![1.0f64, 5.0, 10.0]
        }
        .unwrap();

        let mut data_map = HashMap::new();
        data_map.insert(naming::layer_key(0), df);

        // Resolve scales
        resolve_scales(&mut spec, &mut data_map).unwrap();

        // Check that range is [1, 100] (inferred min, explicit max)
        let scale = &spec.scales[0];
        let range = scale.input_range.as_ref().unwrap();
        match (&range[0], &range[1]) {
            (ArrayElement::Number(min), ArrayElement::Number(max)) => {
                assert_eq!(*min, 1.0); // Inferred from data
                assert_eq!(*max, 100.0); // Explicit value
            }
            _ => panic!("Expected Number elements"),
        }
    }

    #[test]
    fn test_resolve_scales_polar_theta_no_expansion() {
        use crate::df;
        use crate::plot::projection::{Coord, Projection};

        // Create a Plot with a polar projection
        let mut spec = Plot::new();
        let coord = Coord::polar();
        let aesthetics = coord
            .position_aesthetic_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        spec.project = Some(Projection {
            coord,
            aesthetics,
            properties: Parameters::new(),
            computed: Parameters::new(),
        });

        // Create scale for pos2 (theta in polar) without explicit expand
        let scale = crate::plot::Scale::new("pos2");
        spec.scales.push(scale);

        // Add a layer with pos2 mapping
        let layer = Layer::new(Geom::bar())
            .with_aesthetic("pos2".to_string(), AestheticValue::standard_column("value"));
        spec.layers.push(layer);

        // Create data with numeric values
        let df = df! {
            "value" => vec![10.0f64, 20.0, 30.0]
        }
        .unwrap();

        let mut data_map = HashMap::new();
        data_map.insert(naming::layer_key(0), df);

        // Verify projection is set correctly
        assert!(spec.project.is_some(), "project should be set");
        let coord_kind = spec.project.as_ref().map(|p| p.coord.coord_kind());
        assert_eq!(
            coord_kind,
            Some(crate::plot::CoordKind::Polar),
            "coord_kind should be Polar"
        );

        // Resolve scales
        resolve_scales(&mut spec, &mut data_map).unwrap();

        // Check that no expansion was applied for polar theta
        // Without expansion, range should be exactly [10.0, 30.0]
        let scale = &spec.scales[0];
        assert!(scale.input_range.is_some());

        let range = scale.input_range.as_ref().unwrap();
        assert_eq!(range.len(), 2);
        match (&range[0], &range[1]) {
            (ArrayElement::Number(min), ArrayElement::Number(max)) => {
                assert_eq!(*min, 10.0, "min should be 10.0 (no expansion)");
                assert_eq!(*max, 30.0, "max should be 30.0 (no expansion)");
            }
            _ => panic!("Expected Number elements"),
        }
    }

    #[test]
    fn test_apply_oob_censor_date32() {
        // Regression: Arrow can't cast Date32 directly to Float64.
        // apply_oob_to_column_numeric must route through Int32 first.
        use arrow::array::{ArrayRef, Date32Array};
        use std::sync::Arc;

        // Days since epoch: 2024-01-01 = 19723, 2024-06-01 = 19875, 2024-12-01 = 20058
        let dates: ArrayRef = Arc::new(Date32Array::from(vec![19723, 19875, 20058]));
        let df = DataFrame::new(vec![("date", dates)]).unwrap();

        // Censor to [2024-03-01, 2024-09-01] ≈ [19783, 19967] → keeps only row 1
        let result =
            apply_oob_to_column_numeric(&df, "date", 19783.0, 19967.0, zygos::OobPolicy::Censor)
                .expect("oob censor should handle Date32");
        assert_eq!(result.height(), 1);
    }

    #[test]
    fn test_coerce_timestamp_millis_to_datetime_normalizes_unit() {
        // Readers hand back timestamps in whatever unit their backend uses
        // (e.g. SQLite parses datetime text to milliseconds). Coercing to
        // DateTime must normalize to microseconds so layers sharing an axis
        // agree on the unit.
        use arrow::array::{ArrayRef, TimestampMillisecondArray};
        use arrow::datatypes::TimeUnit;
        use std::sync::Arc;

        let millis: ArrayRef = Arc::new(TimestampMillisecondArray::from(vec![
            1_000_000_000_000, // 2001-09-09
            1_100_000_000_000, // 2004-11-09
        ]));
        let df = DataFrame::new(vec![("ts", millis)]).unwrap();

        let result = coerce_column_to_type(&df, "ts", ArrayElementType::DateTime)
            .expect("millisecond timestamp should coerce to datetime");
        let col = result.column("ts").unwrap();
        assert_eq!(
            col.data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, None)
        );
        let micros = col
            .as_any()
            .downcast_ref::<arrow::array::TimestampMicrosecondArray>()
            .unwrap();
        assert_eq!(micros.value(0), 1_000_000_000_000_000);
        assert_eq!(micros.value(1), 1_100_000_000_000_000);
    }

    #[test]
    fn test_coerce_timestamp_to_date_truncates() {
        // Tables registered via `Reader::register()` reach coercion without
        // reader-side normalization, so a Timestamp column must coerce to
        // date directly (https://github.com/posit-dev/ggsql/issues/559).
        use arrow::array::{ArrayRef, TimestampMicrosecondArray};
        use std::sync::Arc;

        let micros: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![
            1_704_067_200_000_000, // 2024-01-01T00:00:00
            1_706_745_600_000_000, // 2024-02-01T00:00:00
        ]));
        let df = DataFrame::new(vec![("month", micros)]).unwrap();

        let result = coerce_column_to_type(&df, "month", ArrayElementType::Date)
            .expect("timestamp should coerce to date");
        let col = result.column("month").unwrap();
        assert_eq!(col.data_type(), &DataType::Date32);
        let days = col
            .as_any()
            .downcast_ref::<arrow::array::Date32Array>()
            .unwrap();
        assert_eq!(days.value(0), 19723); // 2024-01-01
        assert_eq!(days.value(1), 19754); // 2024-02-01
    }

    #[test]
    fn test_coerce_date64_to_date_normalizes() {
        use arrow::array::{ArrayRef, Date64Array};
        use std::sync::Arc;

        let millis: ArrayRef = Arc::new(Date64Array::from(vec![1_704_067_200_000]));
        let df = DataFrame::new(vec![("d", millis)]).unwrap();

        let result = coerce_column_to_type(&df, "d", ArrayElementType::Date)
            .expect("Date64 should coerce to date");
        let col = result.column("d").unwrap();
        assert_eq!(col.data_type(), &DataType::Date32);
    }

    #[test]
    fn test_coerce_time64_micros_to_time_normalizes_unit() {
        // Readers hand back times in whatever unit their backend uses (e.g.
        // DuckDB's TIME is microseconds). Coercing to Time must normalize to
        // nanoseconds so layers sharing an axis agree on the unit.
        use arrow::array::{ArrayRef, Time64MicrosecondArray};
        use arrow::datatypes::TimeUnit;
        use std::sync::Arc;

        let micros: ArrayRef = Arc::new(Time64MicrosecondArray::from(vec![
            3_600_000_000,  // 01:00:00
            86_399_000_000, // 23:59:59
        ]));
        let df = DataFrame::new(vec![("t", micros)]).unwrap();

        let result = coerce_column_to_type(&df, "t", ArrayElementType::Time)
            .expect("microsecond time should coerce to time");
        let col = result.column("t").unwrap();
        assert_eq!(col.data_type(), &DataType::Time64(TimeUnit::Nanosecond));
        let nanos = col
            .as_any()
            .downcast_ref::<arrow::array::Time64NanosecondArray>()
            .unwrap();
        assert_eq!(nanos.value(0), 3_600_000_000_000);
        assert_eq!(nanos.value(1), 86_399_000_000_000);
    }

    #[test]
    fn test_apply_oob_squish_date32_restores_temporal_type() {
        use arrow::array::{ArrayRef, Date32Array};
        use std::sync::Arc;

        let dates: ArrayRef = Arc::new(Date32Array::from(vec![19000, 19875, 21000]));
        let df = DataFrame::new(vec![("date", dates)]).unwrap();

        let result =
            apply_oob_to_column_numeric(&df, "date", 19723.0, 20089.0, zygos::OobPolicy::Squish)
                .expect("oob squish should handle Date32");
        assert_eq!(
            result.column("date").unwrap().data_type(),
            &DataType::Date32
        );
    }

    // =========================================================================
    // Internal aesthetic names must not leak into scale error messages
    // =========================================================================

    mod scale_error_translation_tests {
        #[cfg(feature = "duckdb")]
        use crate::reader::DuckDBReader;
        #[cfg(feature = "duckdb")]
        use crate::reader::Reader;
        #[cfg(feature = "duckdb")]
        use crate::GgsqlError;

        /// Site 4: facet variable + Continuous scale → user-facing facet name in message.
        #[cfg(feature = "duckdb")]
        #[test]
        fn facet_continuous_scale_uses_panel_name_not_facet1() {
            let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

            let query = r#"
                SELECT 1 AS x, 2 AS y, 'a' AS region
                VISUALISE x, y
                DRAW point
                FACET region
                SCALE CONTINUOUS panel
            "#;

            let msg = match reader.execute(query) {
                Err(GgsqlError::ValidationError(s)) => s,
                Err(other) => panic!("expected ValidationError, got: {}", other),
                Ok(_) => panic!("expected error, got success"),
            };
            assert_eq!(
                msg,
                "SCALE panel: facet variables require Discrete or Binned scales, got Continuous. \
                 Use SCALE BINNED panel to bin continuous data."
            );
        }

        /// Site 4 + grid layout: row aesthetic translates from facet1 in grid layout.
        #[cfg(feature = "duckdb")]
        #[test]
        fn facet_continuous_scale_uses_row_name_not_facet1_in_grid() {
            let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

            let query = r#"
                SELECT 1 AS x, 2 AS y, 'a' AS region, 'b' AS category
                VISUALISE x, y
                DRAW point
                FACET region BY category
                SCALE CONTINUOUS row
            "#;

            let msg = match reader.execute(query) {
                Err(GgsqlError::ValidationError(s)) => s,
                Err(other) => panic!("expected ValidationError, got: {}", other),
                Ok(_) => panic!("expected error, got success"),
            };
            assert_eq!(
                msg,
                "SCALE row: facet variables require Discrete or Binned scales, got Continuous. \
                 Use SCALE BINNED row to bin continuous data."
            );
        }

        /// Site 5: explicit scale type rejecting dtype shows user-facing aesthetic name.
        /// Continuous scale on string column → dtype validation fails with a user-facing name.
        #[cfg(feature = "duckdb")]
        #[test]
        fn explicit_scale_type_dtype_error_uses_x_name_not_pos1() {
            let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

            // pos1 is mapped to a String column, but the user explicitly asks
            // for SCALE CONTINUOUS x, which should fail dtype validation.
            let query = r#"
                SELECT 'a' AS x, 1 AS y
                VISUALISE x, y
                DRAW point
                SCALE CONTINUOUS x
            "#;

            let msg = match reader.execute(query) {
                Err(GgsqlError::ValidationError(s)) => s,
                Err(other) => panic!("expected ValidationError, got: {}", other),
                Ok(_) => panic!("expected error, got success"),
            };
            // Message must reference 'x' (user-facing), not 'pos1' (internal).
            assert!(
                msg.starts_with("Scale 'x':"),
                "expected message to start with \"Scale 'x':\", got: {}",
                msg
            );
            assert!(
                !msg.contains("pos1"),
                "message must not mention internal name 'pos1', got: {}",
                msg
            );
            assert!(
                !msg.contains("__ggsql_aes_"),
                "message must not mention raw column name, got: {}",
                msg
            );
        }

        /// Site 5 under polar: pos1 → angle in scale dtype error.
        #[cfg(feature = "duckdb")]
        #[test]
        fn explicit_scale_type_dtype_error_uses_angle_name_under_polar() {
            let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

            let query = r#"
                SELECT 'a' AS angle, 1 AS radius
                VISUALISE angle, radius
                DRAW point
                PROJECT TO polar
                SCALE CONTINUOUS angle
            "#;

            let msg = match reader.execute(query) {
                Err(GgsqlError::ValidationError(s)) => s,
                Err(other) => panic!("expected ValidationError, got: {}", other),
                Ok(_) => panic!("expected error, got success"),
            };
            assert!(
                msg.starts_with("Scale 'angle':"),
                "expected message to start with \"Scale 'angle':\", got: {}",
                msg
            );
            assert!(
                !msg.contains("pos1"),
                "message must not mention internal name 'pos1', got: {}",
                msg
            );
        }
    }

    // =========================================================================
    // Discrete scale over integer columns (#239)
    // =========================================================================

    mod discrete_integer_tests {
        #[cfg(feature = "duckdb")]
        use crate::reader::DuckDBReader;
        #[cfg(feature = "duckdb")]
        use crate::reader::Reader;

        /// An integer column mapped to fill survives the bar stat transform
        /// when declared discrete.
        #[cfg(feature = "duckdb")]
        #[test]
        fn discrete_scale_accepts_integer_fill_in_bar() {
            let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

            let query = r#"
                SELECT 'a' AS sex, 1 AS survived UNION ALL
                SELECT 'a' AS sex, 0 AS survived UNION ALL
                SELECT 'b' AS sex, 1 AS survived
                VISUALISE sex AS x, survived AS fill
                DRAW bar
                SCALE DISCRETE fill
            "#;

            let spec = reader
                .execute(query)
                .expect("integer fill with SCALE DISCRETE should execute")
                .into_plot()
                .expect("query should resolve to a plot");
            let layer_key = spec.plot().layers[0]
                .data_key
                .as_ref()
                .expect("layer should have a data key");
            let df = spec.data().get(layer_key).expect("layer data should exist");
            assert!(
                df.column("__ggsql_aes_fill__").is_ok(),
                "fill column must survive the stat transform, got: {:?}",
                df.schema()
            );
            // One row per observed x × fill combination
            assert_eq!(df.height(), 3);
            let fill = df.column("__ggsql_aes_fill__").unwrap();
            let fill = arrow::compute::cast(fill, &arrow::datatypes::DataType::Utf8).unwrap();
            let fill = fill
                .as_any()
                .downcast_ref::<arrow::array::StringArray>()
                .unwrap();
            let distinct: std::collections::HashSet<&str> = fill.iter().flatten().collect();
            assert_eq!(distinct.len(), 2);
        }

        /// Without a discrete declaration, an integer fill dropped by the bar
        /// stat fails with an actionable message instead of the writer's
        /// generic "column does not exist" error.
        #[cfg(feature = "duckdb")]
        #[test]
        fn dropped_integer_fill_reports_stat_drop_and_hint() {
            let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

            let query = r#"
                SELECT 'a' AS sex, 1 AS survived
                VISUALISE sex AS x, survived AS fill
                DRAW bar
            "#;

            let spec = reader
                .execute(query)
                .expect("execution succeeds; the drop is reported at write time");
            use crate::writer::Writer;
            let writer = crate::writer::vegalite::VegaLiteWriter::new();
            let msg = match writer.render(&spec) {
                Err(crate::GgsqlError::ValidationError(s)) => s,
                Err(other) => panic!("expected ValidationError, got: {}", other),
                Ok(_) => panic!("expected error, got success"),
            };
            assert!(
                msg.contains("aesthetic 'fill' mapped to column 'survived' was dropped by the stat transformation"),
                "expected stat-drop message, got: {}",
                msg
            );
            assert!(
                msg.contains("SCALE DISCRETE fill"),
                "expected discrete-scale hint, got: {}",
                msg
            );
        }

        /// Float columns are still rejected with a helpful message.
        #[cfg(feature = "duckdb")]
        #[test]
        fn discrete_scale_rejects_float_fill() {
            let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

            let query = r#"
                SELECT 'a' AS sex, 1.5 AS score
                VISUALISE sex AS x, score AS fill
                DRAW bar
                SCALE DISCRETE fill
            "#;

            let msg = match reader.execute(query) {
                Err(crate::GgsqlError::ValidationError(s)) => s,
                Err(other) => panic!("expected ValidationError, got: {}", other),
                Ok(_) => panic!("expected error, got success"),
            };
            assert!(
                msg.contains("floating-point"),
                "expected floating-point message, got: {}",
                msg
            );
        }
    }
}
