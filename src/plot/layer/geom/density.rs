//! Density geom implementation

use super::types::POSITION_VALUES;
use super::{DefaultAesthetics, GeomTrait, GeomType};
use crate::{
    naming,
    plot::{
        geom::types::{get_column_name, temporal_as_epoch_micros, temporal_kind_of},
        DefaultAestheticValue, DefaultParamValue, ParamConstraint, ParamDefinition, ParameterValue,
        Parameters, StatResult,
    },
    reader::SqlDialect,
    GgsqlError, Mappings, Result,
};
/// Gaussian kernel normalization constant: 1/sqrt(2*pi)
/// Precomputed at compile time to avoid repeated SQRT and PI() calls in SQL
const GAUSSIAN_NORM: f64 = 0.3989422804014327; // 1.0 / (2.0 * std::f64::consts::PI).sqrt()

/// Valid kernel types for density estimation
const KERNEL_VALUES: &[&str] = &[
    "gaussian",
    "epanechnikov",
    "triangular",
    "rectangular",
    "uniform",
    "biweight",
    "quartic",
    "cosine",
];

/// Density geom - kernel density estimation
#[derive(Debug, Clone, Copy)]
pub struct Density;

impl GeomTrait for Density {
    fn geom_type(&self) -> GeomType {
        GeomType::Density
    }

    fn aesthetics(&self) -> DefaultAesthetics {
        DefaultAesthetics {
            defaults: &[
                ("pos1", DefaultAestheticValue::Required),
                ("weight", DefaultAestheticValue::Null),
                ("fill", DefaultAestheticValue::String("black")),
                ("stroke", DefaultAestheticValue::String("black")),
                ("opacity", DefaultAestheticValue::Number(0.8)),
                ("linewidth", DefaultAestheticValue::Number(1.0)),
                ("linetype", DefaultAestheticValue::String("solid")),
                ("pos2", DefaultAestheticValue::Delayed), // Computed by stat
                ("pos2end", DefaultAestheticValue::Delayed),
            ],
        }
    }

    fn default_params(&self) -> &'static [ParamDefinition] {
        const PARAMS: &[ParamDefinition] = &[
            ParamDefinition {
                name: "position",
                default: DefaultParamValue::String("identity"),
                constraint: ParamConstraint::string_option(POSITION_VALUES),
            },
            ParamDefinition {
                name: "bandwidth",
                default: DefaultParamValue::Null,
                constraint: ParamConstraint::number_min_exclusive(0.0),
            },
            ParamDefinition {
                name: "adjust",
                default: DefaultParamValue::Number(1.0),
                constraint: ParamConstraint::number_min_exclusive(0.0),
            },
            ParamDefinition {
                name: "kernel",
                default: DefaultParamValue::String("gaussian"),
                constraint: ParamConstraint::string_option(KERNEL_VALUES),
            },
            super::types::LINECAP_PARAM,
            super::types::LINEJOIN_PARAM,
        ];
        PARAMS
    }

    fn default_remappings(&self) -> DefaultAesthetics {
        DefaultAesthetics {
            defaults: &[
                ("pos1", DefaultAestheticValue::Column("pos1")),
                ("pos2", DefaultAestheticValue::Column("density")),
                ("pos2end", DefaultAestheticValue::Number(0.0)),
            ],
        }
    }

    fn valid_stat_columns(&self) -> &'static [&'static str] {
        &["pos1", "density", "intensity"]
    }

    fn stat_consumed_aesthetics(&self) -> &'static [&'static str] {
        &["pos1", "weight"]
    }

    fn apply_stat_transform(
        &self,
        query: &str,
        schema: &crate::plot::Schema,
        aesthetics: &Mappings,
        group_by: &[String],
        parameters: &Parameters,
        _execute_query: &dyn Fn(&str) -> crate::Result<crate::DataFrame>,
        dialect: &dyn SqlDialect,
        aesthetic_ctx: &crate::plot::aesthetic::AestheticContext,
    ) -> crate::Result<super::StatResult> {
        // Density geom: no tails limit (don't set tails parameter, defaults to None)
        stat_density(
            query,
            aesthetics,
            "pos1",
            None,
            group_by,
            parameters,
            dialect,
            aesthetic_ctx,
            schema,
        )
    }
}

impl std::fmt::Display for Density {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "density")
    }
}

// Helper to add trailing comma to non-empty strings
fn with_trailing_comma(s: &str) -> String {
    if s.is_empty() {
        String::new()
    } else {
        format!("{}, ", s)
    }
}

// Helper to add leading comma to non-empty strings
fn with_leading_comma(s: &str) -> String {
    if s.is_empty() {
        String::new()
    } else {
        format!(", {}", s)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn stat_density(
    query: &str,
    aesthetics: &Mappings,
    value_aesthetic: &str,
    smooth_aesthetic: Option<&str>,
    group_by: &[String],
    parameters: &Parameters,
    dialect: &dyn SqlDialect,
    aesthetic_ctx: &crate::plot::aesthetic::AestheticContext,
    schema: &crate::plot::Schema,
) -> Result<StatResult> {
    let value = get_column_name(aesthetics, value_aesthetic).ok_or_else(|| {
        let name = aesthetic_ctx.map_internal_to_user(value_aesthetic);
        GgsqlError::ValidationError(format!("Density requires '{}' aesthetic mapping", name))
    })?;
    let smooth = smooth_aesthetic.and_then(|smth| get_column_name(aesthetics, smth));
    let weight = get_column_name(aesthetics, "weight");
    let value_temporal = temporal_kind_of(schema, &value);

    // Get tails parameter (None = unlimited)
    let tails = match parameters.get("tails") {
        Some(ParameterValue::Number(n)) => Some(*n),
        _ => None,
    };

    // For temporal value columns the computation runs on epoch-microsecond
    // numbers, materialized as a synthetic column in a wrapping subquery so
    // downstream SQL (quantiles, MIN/MAX) stays column-name based; the grid
    // converts back to a timestamp on output.
    let (from, value_col) = match value_temporal {
        Some(kind) => {
            let expr = temporal_as_epoch_micros(dialect, &dialect.quote_ident(&value), kind);
            let from = crate::sql::Select::new(dialect)
                .select_star_plus(
                    &[format!(
                        "{expr} AS {}",
                        dialect.quote_ident("__ggsql_value__")
                    )],
                    "__ggsql_src__",
                )
                .from_aliased(crate::sql::FromItem::Query(query), "__ggsql_src__")
                .build();
            (from, "__ggsql_value__".to_string())
        }
        None => (query.to_string(), value.clone()),
    };

    let bw_cte = density_sql_bandwidth(&from, group_by, &value_col, parameters, dialect);
    let data_cte = build_data_cte(
        &value_col,
        smooth.as_deref(),
        weight.as_deref(),
        &from,
        group_by,
        dialect,
    );
    let grid_cte = build_grid_cte(group_by, 512, tails, dialect);
    let kernel = choose_kde_kernel(parameters, smooth)?;

    let density_query = compute_density(
        value_aesthetic,
        group_by,
        kernel,
        &bw_cte,
        &data_cte,
        &grid_cte,
        dialect,
        value_temporal,
    );

    let mut consumed = vec![value_aesthetic.to_string()];
    // Stat columns produced: grid position (x), intensity (unnormalized), and density (normalized)
    let stats = vec![
        value_aesthetic.to_string(),
        "intensity".to_string(),
        "density".to_string(),
    ];
    if weight.is_some() {
        consumed.push("weight".to_string());
    }

    let result = StatResult::Transformed {
        query: density_query,
        stat_columns: stats,
        dummy_columns: vec![],
        consumed_aesthetics: consumed,
        layer_order: vec![],
    };
    // The density rows must come back sorted along the value axis or
    // renderers that draw in row order zigzag across the grid. Grouped
    // densities stay correct under a global sort: grid x values are unique
    // within a group, so each group's subsequence ends up x-ordered.
    Ok(result.with_order(query, value_aesthetic, dialect))
}

fn density_sql_bandwidth(
    from: &str,
    groups: &[String],
    value: &str,
    parameters: &Parameters,
    dialect: &dyn SqlDialect,
) -> String {
    let adjust = match parameters.get("adjust") {
        Some(ParameterValue::Number(adj)) => *adj,
        _ => 1.0,
    };

    // Preformat the bandwidth expression (either explicit or computed via Silverman's rule)
    let bw_expr = if let Some(ParameterValue::Number(num)) = parameters.get("bandwidth") {
        format!("{}", num * adjust)
    } else {
        silverman_rule(adjust, value, from, groups, dialect)
    };

    // Preformat groups and GROUP BY clause together
    let (groups_select, group_by) = if groups.is_empty() {
        (String::new(), String::new())
    } else {
        let quoted_groups: Vec<String> = groups.iter().map(|g| dialect.quote_ident(g)).collect();
        let groups_str = quoted_groups.join(", ");
        (
            format!("\n      {},", groups_str),
            format!("\n    GROUP BY {}", groups_str),
        )
    };

    let quoted_value = dialect.quote_ident(value);
    let qt_alias = dialect.sql_table_alias("__ggsql_qt__");
    format!(
        "{with_recursive}
          bandwidth AS (
            SELECT
              {bw_expr} AS bw,{groups_select}
              MIN({value}) AS x_min,
              MAX({value}) AS x_max
            FROM ({from}) {qt_alias}
            WHERE {value} IS NOT NULL{group_by}
          )",
        with_recursive = dialect.sql_with_recursive(),
        bw_expr = bw_expr,
        groups_select = groups_select,
        value = quoted_value,
        from = from,
        group_by = group_by
    )
}

/// `value_expr` is a ready-to-embed SQL expression (see
/// [`density_sql_bandwidth`]); quantile calls receive it verbatim, so
/// dialects that quote inside `sql_quantile` must not re-quote.
fn silverman_rule(
    adjust: f64,
    value_column: &str,
    from: &str,
    groups: &[String],
    dialect: &dyn SqlDialect,
) -> String {
    // The query computes Silverman's rule of thumb (R's `stats::bw.nrd0()`).
    // We absorb the adjustment in the 0.9 multiplier of the rule
    let adjust = 0.9 * adjust;
    let v = dialect.quote_ident(value_column);
    let stddev = format!("SQRT(AVG({v}*{v}) - AVG({v})*AVG({v}))", v = v);
    let q75 = dialect.sql_quantile(
        value_column,
        0.75,
        crate::sql::FromItem::Query(from),
        groups,
    );
    let q25 = dialect.sql_quantile(
        value_column,
        0.25,
        crate::sql::FromItem::Query(from),
        groups,
    );
    let iqr = format!("({q75} - {q25}) / 1.34");
    let min_expr = dialect.sql_least(&[&stddev, &iqr]);
    // POWER, not POW: T-SQL has no POW function. And the base must not be an
    // integer: T-SQL's POWER returns the base's type, so POWER(COUNT(*), -0.2)
    // truncates n^(-0.2) to int 0 and the bandwidth becomes zero (divide by
    // zero in the kernel). `1.0 *` coerces a fractional base on every dialect.
    format!("{adjust} * {min_expr} * POWER(1.0 * COUNT(*), -0.2)")
}

fn choose_kde_kernel(parameters: &Parameters, smooth: Option<String>) -> Result<String> {
    let kernel = match parameters.get("kernel") {
        Some(ParameterValue::String(krnl)) => krnl.as_str(),
        _ => {
            return Err(GgsqlError::ValidationError(
                "The density's `kernel` parameter must be a string.".to_string(),
            ));
        }
    };

    // Shorthand
    let u2 = "(grid.x - data.val) * (grid.x - data.val) / (bandwidth.bw * bandwidth.bw)";
    let u_abs = "ABS(grid.x - data.val) / bandwidth.bw";

    let kernel = match kernel {
        // Gaussian: K(u) = (1/sqrt(2π)) * exp(-0.5u²)
        "gaussian" => format!("(EXP(-0.5 * {u2})) * {norm}", u2 = u2, norm = GAUSSIAN_NORM),
        // Epanechnikov: K(u) = 0.75 * (1 - u²) for |u| ≤ 1
        "epanechnikov" => format!(
            "CASE WHEN {u_abs} <= 1 THEN 0.75 * (1 - {u2}) ELSE 0 END",
            u_abs = u_abs,
            u2 = u2
        ),
        //  Triangular: K(u) = (1 - |u|) for |u| ≤ 1
        "triangular" => format!(
            "CASE WHEN {u_abs} <= 1 THEN 1 - {u_abs} ELSE 0 END",
            u_abs = u_abs
        ),
        // Rectangular/Uniform: K(u) = 0.5 for |u| ≤ 1
        "rectangular" | "uniform" => {
            format!("CASE WHEN {u_abs} <= 1 THEN 0.5 ELSE 0 END", u_abs = u_abs)
        }
        // Biweight = K(u) = (15/16) * (1 - u²)² for |u| ≤ 1
        "biweight" | "quartic" => format!(
            "CASE WHEN {u_abs} <= 1 THEN (15.0/16.0) * POWER(1 - {u2}, 2) ELSE 0 END",
            u_abs = u_abs,
            u2 = u2
        ),
        // Cosine: K(u) = (π/4) * cos(πu/2) for |u| ≤ 1
        "cosine" => format!(
            "CASE WHEN {u_abs} <= 1 THEN 0.7853981633974483 * COS(1.5707963267948966 * {u_abs}) ELSE 0 END",
            u_abs = u_abs
        ),
        _ => {
            return Err(GgsqlError::ValidationError(format!(
            "The density's `kernel` parameter must be one of \"gaussian\", \"epanechnikov\", \"triangular\",
            \"rectangular\", \"uniform\", \"biweight\", \"quartic\", \"cosine\", not {kernel}.",
            kernel = kernel
        )));
        }
    };
    if let Some(smth) = smooth {
        // Nadaraya-Watson estimator: E[Y|X=x] = Σ(K((x-xi)/h) × yi) / Σ(K((x-xi)/h))
        // The bandwidth h cancels in the numerator and denominator ratio
        Ok(format!(
            "SUM(data.weight * ({kernel}) * ({smth})) / SUM(data.weight * ({kernel}))",
            kernel = kernel,
            smth = smth
        ))
    } else {
        // Use weighted sum for density computation
        // Weighted: density = (1/h) × Σ(wi × K((x-xi)/h)) / Σwi
        Ok(format!(
            "SUM(data.weight * ({kernel})) / MIN(bandwidth.bw)",
            kernel = kernel
        ))
    }
}

fn build_data_cte(
    value: &str,
    smooth: Option<&str>,
    weight: Option<&str>,
    from: &str,
    group_by: &[String],
    dialect: &dyn SqlDialect,
) -> String {
    // Include weight column if provided, otherwise default to 1.0
    let weight_col = if let Some(w) = weight {
        format!(", {} AS weight", dialect.quote_ident(w))
    } else {
        ", 1.0 AS weight".to_string()
    };
    let smooth_col = if let Some(s) = smooth {
        format!(", {}", dialect.quote_ident(s))
    } else {
        "".to_string()
    };

    let quoted_value = dialect.quote_ident(value);
    // Only filter out nulls in value column, keep NULLs in group columns
    let mut filter_valid = format!("{} IS NOT NULL", quoted_value);
    if let Some(s) = smooth {
        filter_valid = format!(
            "{filter} AND {} IS NOT NULL",
            dialect.quote_ident(s),
            filter = filter_valid,
        );
    }

    let quoted_groups: Vec<String> = group_by.iter().map(|g| dialect.quote_ident(g)).collect();
    let data_alias = dialect.sql_table_alias("__ggsql_data__");
    format!(
        "data AS (
          SELECT {groups}{value} AS val{weight_col}{smooth_col}
          FROM ({from}) {data_alias}
          WHERE {filter_valid}
        )",
        groups = with_trailing_comma(&quoted_groups.join(", ")),
        value = quoted_value,
        weight_col = weight_col,
        smooth_col = smooth_col,
        from = from,
        filter_valid = filter_valid
    )
}

fn build_grid_cte(
    groups: &[String],
    n_points: usize,
    tails: Option<f64>,
    dialect: &dyn SqlDialect,
) -> String {
    let has_groups = !groups.is_empty();
    let n_points_minus_1 = n_points - 1; // For formula: n-1 divisions between n points

    // Generate sequence CTE using dialect-specific SQL
    let seq_cte = dialect.sql_generate_series(n_points);

    // Shared: global_range CTE (computes range dynamically from bandwidth table)
    let global_range_cte = "global_range AS (
          SELECT
            MIN(x_min) AS min,
            MAX(x_max) AS max,
            3 * MAX(bw) AS expansion
          FROM bandwidth
        )";

    // Shared: x-coordinate formula. The `global_range` alias is a quoted
    // internal name: bare `global`/`groups` collide with reserved words
    // (GLOBAL in T-SQL, GROUPS in MySQL 8.0.2+). The `seq` reference is quoted
    // to match the quoted alias clause (quoted aliases are case-sensitive on
    // Oracle, so a bare `seq.n` would not resolve).
    let global_alias = dialect.quote_ident("__ggsql_global__");
    let global_alias_clause = dialect.sql_table_alias("__ggsql_global__");
    let seq_ref = dialect.quote_ident("seq");
    let seq_alias_clause = dialect.sql_table_alias("seq");
    let x_formula = format!(
        "({g}.min - {g}.expansion) + ({seq}.n * (({g}.max - {g}.min) + 2 * {g}.expansion) / {n_points})",
        g = global_alias,
        seq = seq_ref,
        n_points = n_points_minus_1
    );

    // Build base grid CTE
    let __ggsql_seq__ = dialect.quote_ident("__ggsql_seq__");
    let base_grid_cte = if !has_groups {
        // Simple grid without groups
        format!(
            "grid AS (
          SELECT {x_formula} AS x
          FROM global_range {global_alias_clause}
          CROSS JOIN {__ggsql_seq__} {seq_alias_clause}
        )",
            x_formula = x_formula
        )
    } else {
        let quoted_groups: Vec<String> = groups.iter().map(|g| dialect.quote_ident(g)).collect();
        let groups_str = quoted_groups.join(", ");
        let groups_alias_clause = dialect.sql_table_alias("__ggsql_groups__");
        let cte_name = if tails.is_some() { "full_grid" } else { "grid" };
        format!(
            "{cte_name} AS (
          SELECT
            {groups},
            {x_formula} AS x
          FROM global_range {global_alias_clause}
          CROSS JOIN {__ggsql_seq__} {seq_alias_clause}
          CROSS JOIN (SELECT DISTINCT {groups} FROM bandwidth) {groups_alias_clause}
        )",
            cte_name = cte_name,
            groups = groups_str,
            x_formula = x_formula
        )
    };

    // If tails is specified with groups, add the trimmed grid CTE
    if let Some(extent) = tails {
        if has_groups {
            let bandwidth_join_conds: Vec<String> = groups
                .iter()
                .map(|g| {
                    let q = dialect.quote_ident(g);
                    dialect.sql_null_safe_eq(&format!("full_grid.{q}"), &format!("bandwidth.{q}"))
                })
                .collect();
            // Aliased explicitly: some engines (ClickHouse) otherwise name an
            // unaliased `full_grid.col` projection `full_grid.col`.
            let grid_groups_select: Vec<String> = groups
                .iter()
                .map(|g| {
                    let q = dialect.quote_ident(g);
                    format!("full_grid.{q} AS {q}")
                })
                .collect();

            format!(
                "{seq_cte},
        {global_range_cte},
        {base_grid_cte},
        grid AS (
          SELECT {grid_groups}, full_grid.x
          FROM full_grid
          INNER JOIN bandwidth ON {bandwidth_join_conds}
          WHERE full_grid.x >= bandwidth.x_min - {extent} * bandwidth.bw
            AND full_grid.x <= bandwidth.x_max + {extent} * bandwidth.bw
        )",
                seq_cte = seq_cte,
                global_range_cte = global_range_cte,
                base_grid_cte = base_grid_cte,
                grid_groups = grid_groups_select.join(", "),
                bandwidth_join_conds = bandwidth_join_conds.join(" AND "),
                extent = extent
            )
        } else {
            // No groups but tail_extent specified - not meaningful, treat as no tail_extent
            format!(
                "{seq_cte},
        {global_range_cte},
        {base_grid_cte}",
                seq_cte = seq_cte,
                global_range_cte = global_range_cte,
                base_grid_cte = base_grid_cte
            )
        }
    } else {
        format!(
            "{seq_cte},
        {global_range_cte},
        {base_grid_cte}",
            seq_cte = seq_cte,
            global_range_cte = global_range_cte,
            base_grid_cte = base_grid_cte
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_density(
    value_aesthetic: &str,
    group_by: &[String],
    kernel: String,
    bandwidth_cte: &str,
    data_cte: &str,
    grid_cte: &str,
    dialect: &dyn SqlDialect,
    value_temporal: Option<crate::plot::types::CastTargetType>,
) -> String {
    // Build bandwidth join condition (NULL-safe). With no groups the join is
    // unconditional, so use CROSS JOIN: T-SQL has no boolean literal for
    // `ON true`, and a cross join is the same relation everywhere.
    let bandwidth_join = if group_by.is_empty() {
        "CROSS JOIN bandwidth".to_string()
    } else {
        let conditions = group_by
            .iter()
            .map(|g| {
                let q = dialect.quote_ident(g);
                dialect.sql_null_safe_eq(&format!("data.{q}"), &format!("bandwidth.{q}"))
            })
            .collect::<Vec<String>>()
            .join(" AND ");
        format!("INNER JOIN bandwidth ON {conditions}")
    };

    // NULL-safe match of grid rows to data groups. Emitted as JOIN ON rather
    // than CROSS JOIN + WHERE: ClickHouse only permits IS NOT DISTINCT FROM
    // in the JOIN ON section. Cross join filtered on null-safe equality is
    // the same relation as an inner join on it, so this is safe everywhere.
    let grid_join = if group_by.is_empty() {
        "CROSS JOIN grid".to_string()
    } else {
        let grid_data_conds: Vec<String> = group_by
            .iter()
            .map(|g| {
                let q = dialect.quote_ident(g);
                dialect.sql_null_safe_eq(&format!("grid.{q}"), &format!("data.{q}"))
            })
            .collect();
        format!("INNER JOIN grid ON {}", grid_data_conds.join(" AND "))
    };

    let join_logic = format!(
        "FROM data
        {bandwidth_join}
        {grid_join}",
        bandwidth_join = bandwidth_join,
        grid_join = grid_join
    );

    // Build group-related SQL fragments
    let grid_groups: Vec<String> = group_by
        .iter()
        .map(|g| format!("grid.{}", dialect.quote_ident(g)))
        .collect();
    let grid_groups_select: Vec<String> = group_by
        .iter()
        .map(|g| {
            let q = dialect.quote_ident(g);
            format!("grid.{q} AS {q}")
        })
        .collect();
    let grid_group_by = with_leading_comma(&grid_groups.join(", "));
    let aggregation = format!("GROUP BY grid.x{grid_group_by}");

    let groups = if group_by.is_empty() {
        String::new()
    } else {
        let quoted: Vec<String> = group_by.iter().map(|g| dialect.quote_ident(g)).collect();
        format!("{},", quoted.join(", "))
    };

    // Temporal value columns were computed in epoch microseconds; convert
    // the grid back to a timestamp so the axis stays temporal.
    let grid_x = match value_temporal {
        Some(_) => {
            dialect.sql_number_as_temporal("grid.x", crate::plot::types::CastTargetType::DateTime)
        }
        None => "grid.x".to_string(),
    };

    let x_column = dialect.quote_ident(&naming::stat_column(value_aesthetic));
    let intensity_column = dialect.quote_ident(&naming::stat_column("intensity"));
    let density_column = dialect.quote_ident(&naming::stat_column("density"));
    let __norm = dialect.quote_ident("__norm");
    let kde_alias = dialect.sql_table_alias("__ggsql_kde__");

    format!(
        "{bandwidth_cte},
        {data_cte},
        {grid_cte}
        SELECT
          {x_column},
          {groups}
          {intensity_column},
          {intensity_column} / {__norm} AS {density_column}
        FROM (
          SELECT
            {grid_x} AS {x_column},
            {grid_groups_select}
            {kernel} AS {intensity_column},
            SUM(data.weight) AS {__norm}
          {join_logic}
          {aggregation}
        ) {kde_alias}",
        bandwidth_cte = bandwidth_cte,
        data_cte = data_cte,
        grid_cte = grid_cte,
        x_column = x_column,
        grid_x = grid_x,
        groups = groups,
        intensity_column = intensity_column,
        density_column = density_column,
        aggregation = aggregation,
        grid_groups_select = with_trailing_comma(&grid_groups_select.join(", "))
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plot::Parameters;
    #[cfg(feature = "duckdb")]
    use crate::reader::duckdb::DuckDBReader;
    use crate::reader::AnsiDialect;
    #[cfg(feature = "duckdb")]
    use crate::reader::Reader;
    use arrow::array::Array;

    #[cfg(feature = "duckdb")]
    #[test]
    fn test_density_sql_no_groups() {
        let query = "SELECT x FROM (VALUES (1.0), (2.0), (3.0)) AS t(x)";
        let groups: Vec<String> = vec![];
        let parameters = crate::params! { "bandwidth" => 0.5, "kernel" => "gaussian" };

        let bw_cte = density_sql_bandwidth(query, &groups, "x", &parameters, &AnsiDialect);
        let data_cte = build_data_cte("x", None, None, query, &groups, &AnsiDialect);
        let grid_cte = build_grid_cte(&groups, 512, None, &AnsiDialect);
        let kernel = choose_kde_kernel(&parameters, None).expect("kernel should be valid");
        let sql = compute_density(
            "x",
            &groups,
            kernel,
            &bw_cte,
            &data_cte,
            &grid_cte,
            &AnsiDialect,
            None,
        );

        let expected = r#"WITH RECURSIVE
          bandwidth AS (
            SELECT
              0.5 AS bw,
              MIN("x") AS x_min,
              MAX("x") AS x_max
            FROM (SELECT x FROM (VALUES (1.0), (2.0), (3.0)) AS t(x)) AS "__ggsql_qt__"
            WHERE "x" IS NOT NULL
          ),
        data AS (
          SELECT "x" AS val, 1.0 AS weight
          FROM (SELECT x FROM (VALUES (1.0), (2.0), (3.0)) AS t(x)) AS "__ggsql_data__"
          WHERE "x" IS NOT NULL
        ),
        "__ggsql_base__"(n) AS (SELECT 0 UNION ALL SELECT n + 1 FROM "__ggsql_base__" WHERE n < 7),"__ggsql_seq__"(n) AS (SELECT CAST(a.n * 64 + b.n * 8 + c.n AS REAL) AS n FROM "__ggsql_base__" a, "__ggsql_base__" b, "__ggsql_base__" c WHERE a.n * 64 + b.n * 8 + c.n < 512),
        global_range AS (
          SELECT MIN(x_min) AS min, MAX(x_max) AS max, 3 * MAX(bw) AS expansion
          FROM bandwidth
        ),
        grid AS (
          SELECT ("__ggsql_global__".min - "__ggsql_global__".expansion) + ("seq".n * (("__ggsql_global__".max - "__ggsql_global__".min) + 2 * "__ggsql_global__".expansion) / 511) AS x
          FROM global_range AS "__ggsql_global__"
          CROSS JOIN "__ggsql_seq__" AS "seq"
        )
        SELECT
          "__ggsql_stat_x",
          "__ggsql_stat_intensity",
          "__ggsql_stat_intensity" / "__norm" AS "__ggsql_stat_density"
        FROM (
          SELECT
            grid.x AS "__ggsql_stat_x",
            SUM(data.weight * ((EXP(-0.5 * (grid.x - data.val) * (grid.x - data.val) / (bandwidth.bw * bandwidth.bw))) * 0.3989422804014327)) / MIN(bandwidth.bw) AS "__ggsql_stat_intensity",
            SUM(data.weight) AS "__norm"
          FROM data
          CROSS JOIN bandwidth
          CROSS JOIN grid
          GROUP BY grid.x
        ) AS "__ggsql_kde__""#;

        // Normalize whitespace for comparison
        let normalize = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(normalize(&sql), normalize(expected));

        // Verify SQL executes and produces correct output shape
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        let df = reader.execute_sql(&sql).expect("SQL should execute");

        assert_eq!(
            df.get_column_names(),
            vec![
                "__ggsql_stat_x",
                "__ggsql_stat_intensity",
                "__ggsql_stat_density"
            ]
        );
        assert_eq!(df.height(), 512); // 512 grid points
    }

    #[cfg(feature = "duckdb")]
    #[test]
    fn test_density_sql_with_two_groups() {
        let query = "SELECT x, region, category FROM (VALUES (1.0, 'A', 'X'), (2.0, 'B', 'Y')) AS t(x, region, category)";
        let groups = vec!["region".to_string(), "category".to_string()];
        let parameters = crate::params! { "bandwidth" => 0.5, "kernel" => "gaussian" };

        let bw_cte = density_sql_bandwidth(query, &groups, "x", &parameters, &AnsiDialect);
        let data_cte = build_data_cte("x", None, None, query, &groups, &AnsiDialect);
        let grid_cte = build_grid_cte(&groups, 512, None, &AnsiDialect);
        let kernel = choose_kde_kernel(&parameters, None).expect("kernel should be valid");
        let sql = compute_density(
            "x",
            &groups,
            kernel,
            &bw_cte,
            &data_cte,
            &grid_cte,
            &AnsiDialect,
            None,
        );

        let expected = r#"WITH RECURSIVE
          bandwidth AS (
            SELECT
              0.5 AS bw,
              "region", "category",
              MIN("x") AS x_min,
              MAX("x") AS x_max
            FROM (SELECT x, region, category FROM (VALUES (1.0, 'A', 'X'), (2.0, 'B', 'Y')) AS t(x, region, category)) AS "__ggsql_qt__"
            WHERE "x" IS NOT NULL
            GROUP BY "region", "category"
          ),
        data AS (
          SELECT "region", "category", "x" AS val, 1.0 AS weight
          FROM (SELECT x, region, category FROM (VALUES (1.0, 'A', 'X'), (2.0, 'B', 'Y')) AS t(x, region, category)) AS "__ggsql_data__"
          WHERE "x" IS NOT NULL
        ),
        "__ggsql_base__"(n) AS (SELECT 0 UNION ALL SELECT n + 1 FROM "__ggsql_base__" WHERE n < 7),"__ggsql_seq__"(n) AS (SELECT CAST(a.n * 64 + b.n * 8 + c.n AS REAL) AS n FROM "__ggsql_base__" a, "__ggsql_base__" b, "__ggsql_base__" c WHERE a.n * 64 + b.n * 8 + c.n < 512),
        global_range AS (
          SELECT MIN(x_min) AS min, MAX(x_max) AS max, 3 * MAX(bw) AS expansion
          FROM bandwidth
        ),
        grid AS (
          SELECT
            "region", "category",
            ("__ggsql_global__".min - "__ggsql_global__".expansion) + ("seq".n * (("__ggsql_global__".max - "__ggsql_global__".min) + 2 * "__ggsql_global__".expansion) / 511) AS x
          FROM global_range AS "__ggsql_global__"
          CROSS JOIN "__ggsql_seq__" AS "seq"
          CROSS JOIN (SELECT DISTINCT "region", "category" FROM bandwidth) AS "__ggsql_groups__"
        )
        SELECT
          "__ggsql_stat_x",
          "region", "category",
          "__ggsql_stat_intensity",
          "__ggsql_stat_intensity" / "__norm" AS "__ggsql_stat_density"
        FROM (
          SELECT
            grid.x AS "__ggsql_stat_x",
            grid."region" AS "region", grid."category" AS "category",
            SUM(data.weight * ((EXP(-0.5 * (grid.x - data.val) * (grid.x - data.val) / (bandwidth.bw * bandwidth.bw))) * 0.3989422804014327)) / MIN(bandwidth.bw) AS "__ggsql_stat_intensity",
            SUM(data.weight) AS "__norm"
          FROM data
          INNER JOIN bandwidth ON (data."region" IS NOT DISTINCT FROM bandwidth."region") AND (data."category" IS NOT DISTINCT FROM bandwidth."category")
          INNER JOIN grid ON (grid."region" IS NOT DISTINCT FROM data."region") AND (grid."category" IS NOT DISTINCT FROM data."category")
          GROUP BY grid.x, grid."region", grid."category"
        ) AS "__ggsql_kde__""#;

        let normalize = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(normalize(&sql), normalize(expected));

        // Verify SQL executes and produces correct output shape
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        let df = reader.execute_sql(&sql).expect("SQL should execute");

        assert_eq!(
            df.get_column_names(),
            vec![
                "__ggsql_stat_x",
                "region",
                "category",
                "__ggsql_stat_intensity",
                "__ggsql_stat_density"
            ]
        );
        assert_eq!(df.height(), 1024); // 512 grid points × 2 groups

        // Verify density integrates to ~2 (one per group)
        // Compute grid spacing dynamically from actual data
        use crate::array_util::{as_f64, cast_array};
        use arrow::datatypes::DataType;
        let x_col = df.column("__ggsql_stat_x").expect("x exists");
        // Cast to f64 if needed (AnsiDialect generates f32 from REAL)
        let x_col = cast_array(x_col, &DataType::Float64).expect("can cast to f64");
        let x_vals = as_f64(&x_col).expect("x is f64");
        let x_min = (0..x_vals.len())
            .filter(|&i| !x_vals.is_null(i))
            .map(|i| x_vals.value(i))
            .fold(f64::INFINITY, f64::min);
        let x_max = (0..x_vals.len())
            .filter(|&i| !x_vals.is_null(i))
            .map(|i| x_vals.value(i))
            .fold(f64::NEG_INFINITY, f64::max);
        let dx = (x_max - x_min) / 511.0; // (n - 1) for 512 points

        let density_col = df
            .column("__ggsql_stat_density")
            .expect("density column exists");
        let density_vals = as_f64(density_col).expect("density is f64");
        let total: f64 = (0..density_vals.len())
            .filter(|&i| !density_vals.is_null(i))
            .map(|i| density_vals.value(i))
            .sum();
        let integral = total * dx;

        // Should integrate to ~2 (one per group)
        assert!(
            (integral - 2.0).abs() < 0.01,
            "Density should integrate to ~2 (one per group), got {}",
            integral
        );
    }

    #[cfg(feature = "duckdb")]
    #[test]
    fn test_density_sql_computed_bandwidth() {
        // Test 1: No groups
        let query = "SELECT x FROM (VALUES (1.0), (2.0), (3.0), (4.0), (5.0)) AS t(x)";
        let groups: Vec<String> = vec![];
        let parameters = Parameters::new(); // No explicit bandwidth - will compute

        let bw_cte = density_sql_bandwidth(query, &groups, "x", &parameters, &AnsiDialect);

        // Verify SQL uses ROW_NUMBER-based percentile subqueries
        let normalize = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(bw_cte.contains("ROW_NUMBER()"));
        assert!(bw_cte.contains("bandwidth AS"));
        let expected_rule = silverman_rule(1.0, "x", query, &groups, &AnsiDialect);
        assert!(normalize(&bw_cte).contains(&normalize(&expected_rule)));

        // Verify bandwidth computation executes
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        let df = reader
            .execute_sql(&format!(
                "{}\nSELECT bw, x_min, x_max FROM bandwidth",
                bw_cte
            ))
            .expect("Bandwidth SQL should execute");

        assert_eq!(df.get_column_names(), vec!["bw", "x_min", "x_max"]);
        assert_eq!(df.height(), 1);

        // Test 2: With groups
        let query =
            "SELECT x, region FROM (VALUES (1.0, 'A'), (2.0, 'A'), (3.0, 'B')) AS t(x, region)";
        let groups = vec!["region".to_string()];

        let bw_cte = density_sql_bandwidth(query, &groups, "x", &parameters, &AnsiDialect);

        // Verify SQL uses ROW_NUMBER-based percentile subqueries with grouping
        assert!(bw_cte.contains("ROW_NUMBER()"));
        assert!(bw_cte.contains("GROUP BY \"region\""));
        let expected_rule = silverman_rule(1.0, "x", query, &groups, &AnsiDialect);
        assert!(normalize(&bw_cte).contains(&normalize(&expected_rule)));

        // Verify grouped bandwidth computation executes
        let df = reader
            .execute_sql(&format!(
                "{}\nSELECT bw, region, x_min, x_max FROM bandwidth",
                bw_cte
            ))
            .expect("Grouped bandwidth SQL should execute");

        assert_eq!(
            df.get_column_names(),
            vec!["bw", "region", "x_min", "x_max"]
        );
        assert_eq!(df.height(), 2); // Two groups: A and B
    }

    /// Helper function to test that a kernel integrates to 1
    #[cfg(feature = "duckdb")]
    fn test_kernel_integration(kernel_name: &str, tolerance: f64) {
        let query = "SELECT x FROM (VALUES (1.0), (2.0), (3.0), (4.0), (5.0)) AS t(x)";
        let groups: Vec<String> = vec![];
        let mut parameters = crate::params! { "bandwidth" => 1.0 };
        parameters.insert(
            "kernel".to_string(),
            ParameterValue::String(kernel_name.to_string()),
        );

        let bw_cte = density_sql_bandwidth(query, &groups, "x", &parameters, &AnsiDialect);
        let data_cte = build_data_cte("x", None, None, query, &groups, &AnsiDialect);
        // Use wide range to capture essentially all density mass
        let grid_cte = build_grid_cte(&groups, 512, None, &AnsiDialect);
        let kernel = choose_kde_kernel(&parameters, None).expect("kernel should be valid");
        let sql = compute_density(
            "x",
            &groups,
            kernel,
            &bw_cte,
            &data_cte,
            &grid_cte,
            &AnsiDialect,
            None,
        );

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        let df = reader.execute_sql(&sql).expect("SQL should execute");

        assert_eq!(
            df.get_column_names(),
            vec![
                "__ggsql_stat_x",
                "__ggsql_stat_intensity",
                "__ggsql_stat_density"
            ]
        );
        assert_eq!(df.height(), 512);

        // Compute integral using trapezoidal rule
        // Get actual grid spacing from the data (dynamically computed range)
        use crate::array_util::{as_f64, cast_array};
        use arrow::datatypes::DataType;
        let x_col = df.column("__ggsql_stat_x").expect("x exists");
        // Cast to f64 if needed (AnsiDialect generates f32 from REAL)
        let x_col = cast_array(x_col, &DataType::Float64).expect("can cast to f64");
        let x_vals = as_f64(&x_col).expect("x is f64");
        let x_min = (0..x_vals.len())
            .filter(|&i| !x_vals.is_null(i))
            .map(|i| x_vals.value(i))
            .fold(f64::INFINITY, f64::min);
        let x_max = (0..x_vals.len())
            .filter(|&i| !x_vals.is_null(i))
            .map(|i| x_vals.value(i))
            .fold(f64::NEG_INFINITY, f64::max);
        let dx = (x_max - x_min) / (df.height() as f64 - 1.0);

        let density_col = df.column("__ggsql_stat_density").expect("density exists");
        let density_vals = as_f64(density_col).expect("density is f64");
        let total: f64 = (0..density_vals.len())
            .filter(|&i| !density_vals.is_null(i))
            .map(|i| density_vals.value(i))
            .sum();
        let integral = total * dx;

        // Verify all density values are non-negative
        let all_non_negative = (0..density_vals.len())
            .all(|i| density_vals.is_null(i) || density_vals.value(i) >= 0.0);
        assert!(
            all_non_negative,
            "All density values should be non-negative for kernel '{}'",
            kernel_name
        );

        // Verify integral is approximately 1
        assert!(
            (integral - 1.0).abs() < tolerance,
            "Density for kernel '{}' should integrate to ~1, got {} (tolerance: {})",
            kernel_name,
            integral,
            tolerance
        );
    }

    #[cfg(feature = "duckdb")]
    #[test]
    fn test_all_kernels_integrate_to_one() {
        let kernels = vec![
            "gaussian",
            "epanechnikov",
            "triangular",
            "rectangular",
            "uniform",
            "biweight",
            "quartic",
            "cosine",
        ];

        // Use 2e-3 tolerance to account for numerical integration error
        // Compact support kernels (rectangular, triangular) have larger truncation errors
        // due to sharp cutoffs, especially with discrete grid approximation
        for kernel in kernels {
            test_kernel_integration(kernel, 2e-3);
        }
    }

    #[test]
    fn test_kernel_invalid() {
        let parameters = crate::params! { "kernel" => "invalid_kernel" };

        let result = choose_kde_kernel(&parameters, None);

        assert!(result.is_err());
        match result {
            Err(GgsqlError::ValidationError(msg)) => {
                assert!(msg.contains("kernel"));
                assert!(msg.contains("invalid_kernel"));
            }
            _ => panic!("Expected ValidationError"),
        }
    }

    #[cfg(feature = "duckdb")]
    #[test]
    fn test_weighted_vs_unweighted_density() {
        // Compare weighted and unweighted results
        let query = "SELECT x FROM (VALUES (1.0), (2.0), (3.0)) AS t(x)";
        let groups: Vec<String> = vec![];
        let parameters = crate::params! { "bandwidth" => 0.5, "kernel" => "gaussian" };

        let bw_cte = density_sql_bandwidth(query, &groups, "x", &parameters, &AnsiDialect);
        let grid_cte = build_grid_cte(&groups, 100, None, &AnsiDialect);
        let kernel = choose_kde_kernel(&parameters, None).expect("kernel should be valid");

        // Unweighted (default weights of 1.0)
        let data_cte_unweighted = build_data_cte("x", None, None, query, &groups, &AnsiDialect);
        let sql_unweighted = compute_density(
            "x",
            &groups,
            kernel.clone(),
            &bw_cte,
            &data_cte_unweighted,
            &grid_cte,
            &AnsiDialect,
            None,
        );

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        let df_unweighted = reader
            .execute_sql(&sql_unweighted)
            .expect("SQL should execute");

        // With explicit uniform weights (should be equivalent)
        let query_weighted = "SELECT x, 1.0 AS weight FROM (VALUES (1.0), (2.0), (3.0)) AS t(x)";
        let data_cte_weighted = build_data_cte(
            "x",
            None,
            Some("weight"),
            query_weighted,
            &groups,
            &AnsiDialect,
        );
        let sql_weighted = compute_density(
            "x",
            &groups,
            kernel,
            &bw_cte,
            &data_cte_weighted,
            &grid_cte,
            &AnsiDialect,
            None,
        );
        let df_weighted = reader
            .execute_sql(&sql_weighted)
            .expect("SQL should execute");

        // Results should be identical (or very close due to floating point)
        let density_unweighted = df_unweighted
            .column("__ggsql_stat_density")
            .expect("density exists");
        let density_weighted = df_weighted
            .column("__ggsql_stat_density")
            .expect("density exists");

        // Row order is unspecified (no ORDER BY in generated SQL), so compare
        // sorted values.
        let unweighted_arr = crate::array_util::as_f64(density_unweighted).expect("f64");
        let mut unweighted_values: Vec<f64> = (0..unweighted_arr.len())
            .filter(|&i| !unweighted_arr.is_null(i))
            .map(|i| unweighted_arr.value(i))
            .collect();
        unweighted_values.sort_by(f64::total_cmp);
        let weighted_arr = crate::array_util::as_f64(density_weighted).expect("f64");
        let mut weighted_values: Vec<f64> = (0..weighted_arr.len())
            .filter(|&i| !weighted_arr.is_null(i))
            .map(|i| weighted_arr.value(i))
            .collect();
        weighted_values.sort_by(f64::total_cmp);

        assert_eq!(unweighted_values.len(), weighted_values.len());

        for (i, (u, w)) in unweighted_values
            .iter()
            .zip(weighted_values.iter())
            .enumerate()
        {
            assert!(
                (u - w).abs() < 1e-10,
                "Values at index {} should be equal: unweighted={}, weighted={}",
                i,
                u,
                w
            );
        }
    }

    #[cfg(feature = "duckdb")]
    #[test]
    fn test_density_with_intensity_remapping() {
        use crate::reader::duckdb::DuckDBReader;
        use crate::reader::Reader;

        // Create test data
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();

        // Query that uses REMAPPING to map y to intensity instead of density
        let query = "
            SELECT x FROM (VALUES (1.0), (2.0), (3.0), (4.0), (5.0)) AS t(x)
            VISUALISE
            DRAW density
                MAPPING x AS x
                REMAPPING intensity AS y
                SETTING bandwidth => 1.0
        ";

        let spec = reader.execute(query).expect("Query should execute");

        // Get the stat-transformed data for layer 0
        let df = spec
            .as_plot()
            .unwrap()
            .stat_data(0)
            .expect("Layer 0 should have stat data");
        println!("\nActual columns in stat_data: {:?}", df.get_column_names());
        println!("Number of rows: {}", df.height());

        // After remapping, stat columns are renamed to aesthetic columns
        // The stat transform produces: pos1, intensity, density
        // With REMAPPING intensity AS y, we get: __ggsql_aes_pos1__, __ggsql_aes_pos2__
        // (pos2 is mapped from intensity, not the default density)

        let col_names = df.get_column_names();

        // Should have pos1 and pos2 aesthetics after remapping (internal names)
        assert!(
            col_names.iter().any(|s| s == "__ggsql_aes_pos1__"),
            "Should have pos1 aesthetic, got: {:?}",
            col_names
        );
        assert!(
            col_names.iter().any(|s| s == "__ggsql_aes_pos2__"),
            "Should have pos2 aesthetic, got: {:?}",
            col_names
        );

        // Verify we have data
        assert!(df.height() > 0);

        // Verify pos2 values (from intensity) are non-negative
        let y_col = df
            .column("__ggsql_aes_pos2__")
            .expect("pos2 aesthetic exists");
        let y_arr = crate::array_util::as_f64(y_col).expect("y is f64");
        let all_non_negative = (0..y_arr.len()).all(|i| y_arr.is_null(i) || y_arr.value(i) >= 0.0);
        assert!(
            all_non_negative,
            "All y values (from intensity) should be non-negative"
        );

        println!("✓ Successfully used REMAPPING to map y to intensity instead of density");
    }

    #[cfg(feature = "duckdb")]
    #[test]
    #[ignore] // Run with: cargo test bench_density_performance -- --ignored --nocapture
    fn bench_density_performance() {
        use std::time::Instant;

        // Create test data with 1000 points
        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        reader
            .execute_sql(
                "CREATE TABLE bench_data AS
                 SELECT (random() * 100)::DOUBLE as x
                 FROM generate_series(1, 1000)",
            )
            .expect("Failed to create test data");

        let query = "SELECT x FROM bench_data";
        let groups: Vec<String> = vec![];
        let parameters = crate::params! { "bandwidth" => 5.0, "kernel" => "gaussian" };

        let bw_cte = density_sql_bandwidth(query, &groups, "x", &parameters, &AnsiDialect);
        let data_cte = build_data_cte("x", None, None, query, &groups, &AnsiDialect);
        let grid_cte = build_grid_cte(&groups, 512, None, &AnsiDialect);
        let kernel = choose_kde_kernel(&parameters, None).expect("kernel should be valid");
        let sql = compute_density(
            "x",
            &groups,
            kernel,
            &bw_cte,
            &data_cte,
            &grid_cte,
            &AnsiDialect,
            None,
        );

        reader.execute_sql(&sql).expect("Warm-up failed");

        // Benchmark runs
        const RUNS: usize = 10;
        let mut times = Vec::with_capacity(RUNS);

        for i in 0..RUNS {
            let start = Instant::now();
            reader.execute_sql(&sql).expect("Benchmark run failed");
            let duration = start.elapsed();
            times.push(duration);
            println!("Run {}: {:?}", i + 1, duration);
        }

        let avg = times.iter().sum::<std::time::Duration>() / RUNS as u32;
        let min = times.iter().min().unwrap();
        let max = times.iter().max().unwrap();

        println!("\n=== Benchmark Results (1000 data points, 512 grid points) ===");
        println!("Average: {:?}", avg);
        println!("Min:     {:?}", min);
        println!("Max:     {:?}", max);
        println!(
            "Ops:     0 SQRT/PI()/POW() calls, {} multiplications/divisions per run (optimized)",
            512_000
        );
    }

    #[cfg(feature = "duckdb")]
    #[test]
    fn test_stat_density_temporal_value_returns_timestamps() {
        use crate::plot::types::ColumnInfo;
        use crate::plot::AestheticValue;
        use crate::reader::duckdb::DuckDbDialect;

        let reader = DuckDBReader::from_connection_string("duckdb://memory").unwrap();
        let query = "SELECT d, y FROM (VALUES
            (DATE '2024-01-01', 1.0), (DATE '2024-06-01', 2.0), (DATE '2024-12-31', 3.0)
        ) AS t(d, y)";
        let groups: Vec<String> = vec![];
        let mut parameters = Parameters::new();
        parameters.insert(
            "kernel".to_string(),
            ParameterValue::String("gaussian".to_string()),
        );

        let mut mapping = crate::Mappings::new();
        mapping.aesthetics.insert(
            "pos1".to_string(),
            AestheticValue::Column {
                name: "d".to_string(),
                original_name: None,
                is_dummy: false,
            },
        );
        mapping.aesthetics.insert(
            "pos2".to_string(),
            AestheticValue::Column {
                name: "y".to_string(),
                original_name: None,
                is_dummy: false,
            },
        );

        let ctx = crate::plot::aesthetic::AestheticContext::from_static(&["d", "y"], &[]);
        let schema = vec![
            ColumnInfo {
                name: "d".to_string(),
                dtype: arrow::datatypes::DataType::Date32,
                is_discrete: false,
                min: None,
                max: None,
            },
            ColumnInfo {
                name: "y".to_string(),
                dtype: arrow::datatypes::DataType::Float64,
                is_discrete: false,
                min: None,
                max: None,
            },
        ];
        let result = stat_density(
            query,
            &mapping,
            "pos1",
            Some("pos2"),
            &groups,
            &parameters,
            &DuckDbDialect,
            &ctx,
            &schema,
        )
        .expect("stat_density should succeed");

        if let StatResult::Transformed { query: sql, .. } = result {
            // The default (Silverman) bandwidth path exercises quantiles over
            // the converted value column.
            let df = reader.execute_sql(&sql).expect("SQL should execute");
            assert_eq!(df.height(), 512);
            // The grid converts back to timestamps so the axis stays temporal.
            assert_eq!(
                df.column_dtype("__ggsql_stat_pos1").unwrap(),
                arrow::datatypes::DataType::Timestamp(
                    arrow::datatypes::TimeUnit::Microsecond,
                    None
                )
            );
        } else {
            panic!("Expected Transformed result");
        }
    }

    #[test]
    fn stat_density_orders_along_value_axis() {
        use crate::plot::AestheticValue;

        let query = "SELECT x FROM (VALUES (1.0), (2.0), (3.0)) AS t(x)";
        let groups: Vec<String> = vec![];
        let parameters = crate::params! { "kernel" => "gaussian" };
        let mut mapping = crate::Mappings::new();
        mapping.aesthetics.insert(
            "pos1".to_string(),
            AestheticValue::Column {
                name: "x".to_string(),
                original_name: None,
                is_dummy: false,
            },
        );
        let ctx = crate::plot::aesthetic::AestheticContext::from_static(&["x"], &[]);
        let schema = vec![crate::plot::types::ColumnInfo {
            name: "x".to_string(),
            dtype: arrow::datatypes::DataType::Float64,
            is_discrete: false,
            min: None,
            max: None,
        }];
        let result = stat_density(
            query,
            &mapping,
            "pos1",
            None,
            &groups,
            &parameters,
            &AnsiDialect,
            &ctx,
            &schema,
        )
        .expect("stat_density should succeed");

        // Renderers that draw in row order need the density rows sorted
        // along the value axis; the pipeline applies the ordering on the
        // final query.
        let StatResult::Transformed { layer_order, .. } = result else {
            panic!("Expected Transformed result");
        };
        assert_eq!(
            layer_order,
            vec![AnsiDialect.quote_ident(&naming::aesthetic_column("pos1"))]
        );
    }

    // =========================================================================
    // Internal aesthetic names must not appear in stat error messages
    // =========================================================================

    #[test]
    fn stat_density_missing_value_aesthetic_emits_user_facing_name() {
        let mappings = crate::Mappings::new();
        let parameters = Parameters::new();
        let dialect = AnsiDialect;
        let ctx = crate::plot::aesthetic::AestheticContext::from_static(&["x", "y"], &[]);

        let err = stat_density(
            "SELECT 1",
            &mappings,
            "pos1",
            None,
            &[],
            &parameters,
            &dialect,
            &ctx,
            &Vec::new(),
        )
        .unwrap_err()
        .to_string();
        assert_eq!(
            err,
            "Validation error: Density requires 'x' aesthetic mapping"
        );
    }
}
