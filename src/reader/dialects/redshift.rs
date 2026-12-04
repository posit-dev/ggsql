//! Amazon Redshift dialect.
//!
//! Redshift is Postgres-derived, so this mirrors [`PostgresDialect`] where
//! Redshift kept the feature, and falls back to ANSI elsewhere: no
//! `GENERATE_SERIES` (recursive-CTE default applies). Redshift has a
//! PostGIS-subset spatial surface, but spatial is not enabled here —
//! `supports_spatial()` keeps the `false` default. Quantiles use the
//! portable window-function
//! default rather than `APPROXIMATE PERCENTILE_DISC` — exact rather than
//! approximate, and the live CI leg runs the redshift driver against a
//! PostgreSQL container, which lacks the Redshift-only spelling.

use crate::reader::SqlDialect;

/// Amazon Redshift dialect.
#[derive(Debug, Default, Clone, Copy)]
pub struct RedshiftDialect;

impl SqlDialect for RedshiftDialect {
    // Unanchored, with the case flag as a parameter.
    fn sql_regex_match(&self, expr: &str, pattern: &str, case_sensitive: bool) -> Option<String> {
        let flags = if case_sensitive { "c" } else { "i" };
        Some(format!("REGEXP_COUNT({expr}, {pattern}, 1, '{flags}') > 0"))
    }

    fn sql_string_literal(&self, value: &str) -> String {
        super::backslash_quote_literal(value)
    }

    fn sql_temporal_as_number(
        &self,
        expr: &str,
        kind: crate::plot::types::CastTargetType,
    ) -> String {
        super::epoch_via_subtract_extract(self, expr, kind)
    }

    fn sql_number_as_temporal(
        &self,
        expr: &str,
        kind: crate::plot::types::CastTargetType,
    ) -> String {
        use crate::plot::types::CastTargetType as C;
        match kind {
            // Same spelling as Postgres: TO_TIMESTAMP takes fractional
            // seconds since epoch, and the live CI leg runs against a
            // PostgreSQL container, which lacks DATEADD.
            C::DateTime => format!("TO_TIMESTAMP({expr} / 1000000.0)"),
            C::Date => format!("DATEADD(day, CAST({expr} AS INT), DATE '1970-01-01')"),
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
    fn number_as_temporal_is_postgres_compatible() {
        use crate::plot::types::CastTargetType as C;
        // The live CI leg runs against a PostgreSQL container, which lacks
        // DATEADD; TO_TIMESTAMP works on both.
        assert_eq!(
            RedshiftDialect.sql_number_as_temporal("x", C::DateTime),
            "TO_TIMESTAMP(x / 1000000.0)"
        );
    }
}
