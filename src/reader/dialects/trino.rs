//! Trino dialect.
//!
//! Main deviations from ANSI: `TRY_CAST`, `UNNEST(SEQUENCE(...))` series,
//! `approx_percentile`, quoted interval literals, and per-row-envelope
//! bounding boxes (Trino has no `ST_Extent`).
//!
//! Temp tables: most Trino connectors don't support `CREATE TEMP TABLE`,
//! so connections through Trino are always wrapped in a caching reader
//! (`requires_cache`) and internal tables land in the cache.

use crate::reader::SqlDialect;

/// Trino dialect.
#[derive(Debug, Default, Clone, Copy)]
pub struct TrinoDialect;

impl SqlDialect for TrinoDialect {
    // Unanchored.
    fn sql_regex_match(&self, expr: &str, pattern: &str, case_sensitive: bool) -> Option<String> {
        let pattern = super::inline_regex_flag(self, pattern, case_sensitive);
        Some(format!("regexp_like({expr}, {pattern})"))
    }

    fn supports_spatial(&self) -> bool {
        true
    }

    fn sql_is_finite(&self, expr: &str) -> String {
        format!("is_finite({expr})")
    }

    fn sql_cast(&self, expr: &str, type_name: &str) -> String {
        format!("TRY_CAST({} AS {})", expr, type_name)
    }

    fn sql_generate_series(&self, n: usize) -> String {
        let __ggsql_seq__ = self.quote_ident("__ggsql_seq__");
        format!(
            "{__ggsql_seq__}(n) AS (\
               SELECT CAST(t AS DOUBLE) AS n \
               FROM UNNEST(SEQUENCE(0, {n} - 1)) AS u(t)\
             )"
        )
    }

    fn sql_quantile(
        &self,
        column: &str,
        fraction: f64,
        _from: crate::sql::FromItem<'_>,
        _groups: &[String],
    ) -> String {
        format!(
            "approx_percentile({column}, {fraction})",
            column = self.quote_ident(column)
        )
    }

    fn sql_date_literal(&self, days_since_epoch: i32) -> String {
        // Trino interval literals require a quoted value.
        format!("DATE '1970-01-01' + INTERVAL '{days_since_epoch}' DAY")
    }

    fn sql_datetime_literal(&self, microseconds_since_epoch: i64) -> String {
        // from_unixtime accepts fractional seconds.
        let secs = microseconds_since_epoch as f64 / 1_000_000.0;
        format!("FROM_UNIXTIME({secs})")
    }

    fn sql_number_as_temporal(
        &self,
        expr: &str,
        kind: crate::plot::types::CastTargetType,
    ) -> String {
        use crate::plot::types::CastTargetType as C;
        match kind {
            // from_unixtime accepts fractional seconds.
            C::DateTime => format!("FROM_UNIXTIME({expr} / 1000000.0)"),
            C::Date => {
                format!("DATE_ADD('day', CAST({expr} AS BIGINT), DATE '1970-01-01')")
            }
            _ => {
                let ty = self.type_names().datetime.unwrap_or("TIMESTAMP");
                self.sql_cast(expr, ty)
            }
        }
    }

    /// Most Trino connectors don't support `CREATE TEMP TABLE`; connections
    /// are always wrapped in a caching reader rather than probed.
    fn requires_cache(&self) -> bool {
        true
    }

    fn sql_geometry_bbox(&self, column: &str, from: &str) -> String {
        let inner = crate::sql::Select::new(self)
            .select(format!("ST_Envelope({column}) AS g"))
            .from(crate::sql::FromItem::Fragment(from))
            .build();
        crate::sql::Select::new(self)
            .select(
                "MIN(ST_XMin(g)) AS xmin, MIN(ST_YMin(g)) AS ymin, \
                 MAX(ST_XMax(g)) AS xmax, MAX(ST_YMax(g)) AS ymax",
            )
            .from_aliased(crate::sql::FromItem::Query(&inner), "__ggsql_env__")
            .build()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_uses_unnest_sequence() {
        let sql = TrinoDialect.sql_generate_series(12);
        assert!(sql.contains("UNNEST(SEQUENCE(0, 12 - 1))"), "got: {sql}");
    }

    #[test]
    fn interval_is_quoted() {
        assert_eq!(
            TrinoDialect.sql_date_literal(2),
            "DATE '1970-01-01' + INTERVAL '2' DAY"
        );
    }

    #[test]
    fn bbox_uses_per_row_envelope() {
        let sql = TrinoDialect.sql_geometry_bbox("geom", "t");
        assert!(sql.contains("ST_Envelope"), "got: {sql}");
        assert!(!sql.contains("ST_Extent"), "got: {sql}");
    }
}
