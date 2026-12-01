//! DataFusion dialect.
//!
//! Used with the ADBC Driver Foundry's in-process datafusion driver.
//! DataFusion has no TIME type and no recursive CTEs (series come from the
//! `generate_series` table function). It rejects the TEMP keyword but
//! supports in-memory CTAS on its per-connection catalog, which provides
//! the session scoping ggsql's staged tables need — so no cache wrap.

use crate::reader::SqlDialect;

/// DataFusion dialect.
#[derive(Debug, Default, Clone, Copy)]
pub struct DataFusionDialect;

impl SqlDialect for DataFusionDialect {
    // Postgres-style operators.
    fn sql_regex_match(&self, expr: &str, pattern: &str, case_sensitive: bool) -> Option<String> {
        let op = if case_sensitive { "~" } else { "~*" };
        Some(format!("{expr} {op} {pattern}"))
    }

    fn type_names(&self) -> crate::reader::TypeNames {
        crate::reader::TypeNames {
            number: Some("DOUBLE"),
            time: None,
            ..crate::reader::TypeNames::ANSI
        }
    }

    /// DataFusion rejects the TEMP keyword ("Temporary tables not
    /// supported") but supports in-memory CTAS, and its per-connection
    /// catalog already provides the session scoping TEMP would give — so
    /// stage internal tables as plain CREATE TABLE. The connect-time probe
    /// re-checks this and falls back to the cache wrap if a future driver
    /// build regresses it.
    fn temp_table_style(&self) -> crate::reader::TempTableStyle {
        crate::reader::TempTableStyle::DropThenCreate
    }

    fn internal_tables_need_cleanup(&self) -> bool {
        // DataFusion runs in-process; its tables vanish with the reader.
        false
    }

    fn sql_generate_series(&self, n: usize) -> String {
        // DataFusion's generate_series is a table function whose single
        // output column is named `value`.
        let __ggsql_seq__ = self.quote_ident("__ggsql_seq__");
        format!(
            "{__ggsql_seq__}(n) AS (\
               SELECT CAST(value AS DOUBLE) AS n \
               FROM generate_series(0, {n} - 1)\
             )"
        )
    }

    /// DataFusion's physical planner rejects a correlated scalar subquery in
    /// projection ("Physical plan does not support logical expression
    /// ScalarSubquery"). Every caller embeds this in a `GROUP BY {groups}`
    /// query over `from`, where the native approximate aggregate is
    /// equivalent.
    fn sql_quantile(
        &self,
        column: &str,
        fraction: f64,
        _from: crate::sql::FromItem<'_>,
        _groups: &[String],
    ) -> String {
        format!(
            "approx_percentile_cont({}, {fraction})",
            self.quote_ident(column)
        )
    }

    fn sql_temporal_as_number(
        &self,
        expr: &str,
        kind: crate::plot::types::CastTargetType,
    ) -> String {
        // DataFusion rejects temporal -> numeric casts ("Unsupported CAST
        // from Date32 to Float64").
        super::epoch_via_extract_seconds(self, expr, kind)
    }

    fn sql_number_as_temporal(
        &self,
        expr: &str,
        kind: crate::plot::types::CastTargetType,
    ) -> String {
        use crate::plot::types::CastTargetType as C;
        match kind {
            C::DateTime => format!("to_timestamp_micros(CAST({expr} AS BIGINT))"),
            _ => {
                let ty = self.type_names().datetime.unwrap_or("TIMESTAMP");
                self.sql_cast(expr, ty)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_uses_table_function() {
        let sql = DataFusionDialect.sql_generate_series(5);
        assert!(sql.contains("FROM generate_series(0, 5 - 1)"), "got: {sql}");
    }
}
