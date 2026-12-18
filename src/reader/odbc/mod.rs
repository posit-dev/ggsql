//! Generic ODBC data source implementation
//!
//! Provides a reader for any ODBC-compatible database using runtime-loaded
//! ODBC bindings via `libloading`. The ODBC driver manager (`libodbc`) is
//! loaded on first use.

pub(crate) mod databricks;
#[allow(dead_code)]
pub(crate) mod ffi;
pub(crate) mod snowflake;
mod wrapper;

/// Whether an ODBC connection string sets `key` at all, even to an empty
/// value. Credential hooks use presence, not value, to decide whether the
/// caller already chose how to authenticate.
pub(super) fn has_odbc_key(conn_str: &str, key: &str) -> bool {
    !super::connection::odbc_values(conn_str, key).is_empty()
}

/// A host without its scheme, port or trailing slash, lowercased, for
/// comparing where a connection goes with where a credential is for.
pub(super) fn normalize_host(host: &str) -> String {
    let lower = host.trim().to_lowercase();
    let bare = lower
        .strip_prefix("https://")
        .or_else(|| lower.strip_prefix("http://"))
        .unwrap_or(&lower);
    let bare = bare.split('/').next().unwrap_or(bare);
    match bare.rsplit_once(':') {
        Some((name, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => {
            name.to_string()
        }
        _ => bare.to_string(),
    }
}

use crate::reader::Reader;
use crate::{DataFrame, GgsqlError, Result};
use arrow::array::*;
#[cfg(test)]
use arrow::datatypes::DataType;
use ffi::*;
use std::cell::RefCell;
use std::sync::Arc;
use wrapper::{Connection, Statement};

/// Pull ggsql-owned keys (`Dialect=<name>`) out of an ODBC connection
/// string before connecting. `Dialect=` is ggsql's escape hatch for unknown
/// backends, not a driver option — drivers reject unknown keys.
fn take_dialect_override(conn_str: &str) -> (String, Option<String>) {
    let (conn_str, ggsql) = super::connection::take_odbc_ggsql_params(conn_str);
    (conn_str, ggsql.dialect)
}

/// Whether a driver error means the credential the registry hook supplied
/// has expired, by the entry's `odbc_expired_credential_errors`.
fn is_expired_credential(entry: &super::registry::DatabaseEntry, error: &str) -> bool {
    let error = error.to_lowercase();
    entry
        .odbc_expired_credential_errors
        .iter()
        .any(|needle| error.contains(needle))
}

/// Run `attempt`; if it fails with an expired credential for `entry`, run
/// `reconnect` and then `attempt` once more. A second failure, or a failure
/// to reconnect, is returned as is.
fn retry_after_expired_credential<T>(
    entry: Option<&super::registry::DatabaseEntry>,
    attempt: impl Fn() -> Result<T>,
    reconnect: impl FnOnce() -> Result<()>,
) -> Result<T> {
    match attempt() {
        Err(e) if entry.is_some_and(|entry| is_expired_credential(entry, &e.to_string())) => {
            reconnect()?;
            attempt()
        }
        result => result,
    }
}

/// Run `drop` for registered table `name` and forget it. A table that is no
/// longer registered, because a reconnect dropped it, needs no `drop`.
fn drop_registered_table(
    tables: &crate::reader::RegisteredTables,
    name: &str,
    drop: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if !tables.is_registered(name) {
        return Ok(());
    }
    drop()?;
    tables.note_unregistered(name);
    Ok(())
}

/// Generic ODBC reader implementing the `Reader` trait.
pub struct OdbcReader {
    /// Replaced by `reconnect` after a credential expires.
    connection: RefCell<Connection>,
    /// The connection string before the credential hook ran, so a reconnect
    /// can run the hook again and pick up a refreshed credential.
    unresolved_conn_str: String,
    /// The registry entry for the connected backend, when one matched.
    entry: Option<&'static super::registry::DatabaseEntry>,
    dialect: super::DialectRef,
    registered_tables: crate::reader::RegisteredTables,
    batch_size: usize,
    numeric_as_double: bool,
}

// Safety: ODBC connections are safe to use from one thread at a time.
// The Reader trait requires &self (immutable) for execute_sql.
unsafe impl Send for OdbcReader {}

impl OdbcReader {
    /// Create a new ODBC reader from a `odbc://` connection URI.
    pub fn from_connection_string(uri: &str) -> Result<Self> {
        let conn_str = uri
            .strip_prefix("odbc://")
            .ok_or_else(|| GgsqlError::ReaderError("ODBC URI must start with odbc://".into()))?;
        Self::from_odbc_conn_str(conn_str, None)
    }

    /// Create a new ODBC reader from a bare ODBC connection string.
    ///
    /// When `dialect` is `None`, it is detected from the DBMS name reported
    /// by the connection, falling back to the `Driver=` value in the
    /// connection string, then ANSI. Pass `Some(...)` to pin the dialect
    /// (e.g. from a backend-specific ggsql URI scheme).
    pub fn from_odbc_conn_str(conn_str: &str, dialect: Option<super::DialectRef>) -> Result<Self> {
        ffi::try_load()
            .map_err(|e| GgsqlError::ReaderError(format!("ODBC is not available: {}", e)))?;

        let mut conn_str = conn_str.to_string();

        // ggsql's `Dialect=` escape hatch: resolved here, stripped from the
        // connection string before the driver ever sees it.
        let (stripped, dialect_override) = take_dialect_override(&conn_str);
        conn_str = stripped;
        let dialect = match (dialect, dialect_override) {
            (d @ Some(_), _) => d,
            (None, Some(name)) => Some(
                crate::reader::registry::dialect_override(&name)
                    .ok_or_else(|| crate::reader::registry::unknown_dialect_error(&name))?,
            ),
            (None, None) => None,
        };

        let unresolved_conn_str = conn_str;
        let (connection, conn_str) = Self::connect(&unresolved_conn_str)?;

        let dbms_name = connection.dbms_name();
        let driver = super::connection::extract_odbc_value(&conn_str, "driver");

        // One registry resolution per connection: dialect and fetch behavior
        // both derive from the same entry. With a pinned dialect the entry
        // is best-effort (fetch quirks only); without one the entry must
        // resolve so the dialect can come from it.
        let (entry, dialect) = match dialect {
            Some(d) => (
                super::registry::detect(dbms_name.as_deref(), driver.as_deref()).ok(),
                d,
            ),
            None => {
                let entry = super::registry::detect(dbms_name.as_deref(), driver.as_deref())?;
                (Some(entry), entry.dialect())
            }
        };

        // Fetch behavior is a per-backend capability: Oracle ODBC rejects
        // block cursors (`odbc_row_array_size`; HY090 at SQLFetch time, and
        // the failed fetch leaves the cursor unusable) and cannot convert
        // DECIMAL to integer C types (`odbc_numeric_as_double`).
        let batch_size = entry
            .and_then(|e| e.odbc_row_array_size)
            .unwrap_or(BATCH_SIZE);
        let numeric_as_double = entry.is_some_and(|e| e.odbc_numeric_as_double);

        Ok(Self {
            connection: RefCell::new(connection),
            unresolved_conn_str,
            entry,
            dialect,
            registered_tables: crate::reader::RegisteredTables::new(),
            batch_size,
            numeric_as_double,
        })
    }

    /// Run the backend's credential hook on `unresolved_conn_str` and
    /// connect. Returns the connection and the connection string it used.
    fn connect(unresolved_conn_str: &str) -> Result<(Connection, String)> {
        let mut conn_str = unresolved_conn_str.to_string();

        // Backend-specific credential resolution (Snowflake and Databricks
        // Workbench OAuth tokens, Snowflake `ConnectionName=` lookup),
        // dispatched through the registry
        // on the `Driver=` value — the DBMS name isn't known until after
        // connecting, which is too late to supply credentials.
        let driver = super::connection::extract_odbc_value(&conn_str, "driver");
        if let Some(apply) = super::registry::detect(None, driver.as_deref())
            .ok()
            .and_then(|e| e.odbc_credential_provider)
        {
            apply(&mut conn_str);
        }

        let connection = match Connection::connect(wrapper::odbc_env()?, &conn_str) {
            Ok(c) => c,
            Err(e) => {
                // unixODBC IM005 ("Driver's SQLAllocHandle on
                // SQL_HANDLE_DBC failed"): some drivers (MonetDB) refuse
                // DBC allocation under an ODBC 3.80 environment. Retry once
                // under 3.0 semantics before giving up.
                if e.to_string().contains("IM005") {
                    Connection::connect(wrapper::odbc_env_legacy()?, &conn_str)?
                } else {
                    return Err(e);
                }
            }
        };
        Ok((connection, conn_str))
    }

    /// Replace the connection with a new one, re-running the credential
    /// hook. Temp tables registered on the old connection are gone, so the
    /// reader forgets their names.
    fn reconnect(&self) -> Result<()> {
        let (connection, _) = Self::connect(&self.unresolved_conn_str)?;
        *self.connection.borrow_mut() = connection;
        self.registered_tables.clear();
        Ok(())
    }

    /// Run `attempt`; if the credential the hook supplied has expired,
    /// reconnect and run it once more.
    fn with_credential_retry<T>(&self, attempt: impl Fn() -> Result<T>) -> Result<T> {
        retry_after_expired_credential(self.entry, attempt, || self.reconnect())
    }

    fn execute_sql_once(&self, sql: &str) -> Result<DataFrame> {
        let cursor = self.connection.borrow().execute(sql)?;

        let Some(cursor) = cursor else {
            return Ok(DataFrame::empty());
        };

        cursor_to_dataframe(cursor, self.batch_size, self.numeric_as_double).map_err(|e| {
            let snippet: String = sql.chars().take(200).collect();
            GgsqlError::ReaderError(format!("{e} [statement: {snippet}]"))
        })
    }

    /// Create temp table `name` from `df` on the current connection.
    fn register_once(&self, name: &str, df: &DataFrame, replace: bool) -> Result<()> {
        if replace {
            let drop_sql = self.dialect.drop_table_sql(name);
            let _ = self.connection.borrow().execute(&drop_sql);
        }

        let schema = df.schema();
        let col_defs: Vec<String> = schema
            .fields()
            .iter()
            .map(|field| {
                let ty = super::register_column_type(self.dialect, field.data_type())
                    .unwrap_or_else(|_| "TEXT".to_string());
                format!("{} {}", self.dialect.quote_ident(field.name()), ty)
            })
            .collect();
        for create_sql in self.dialect.sql_create_empty_temp_table(name, &col_defs) {
            self.connection.borrow().execute(&create_sql).map_err(|e| {
                GgsqlError::ReaderError(format!("Failed to create temp table '{}': {}", name, e))
            })?;
        }

        let num_rows = df.height();
        if num_rows > 0 {
            let num_cols = df.width();
            let placeholders: Vec<&str> = vec!["?"; num_cols];
            let insert_sql = format!(
                "INSERT INTO {} VALUES ({})",
                self.dialect.quote_ident(name),
                placeholders.join(", ")
            );

            let columns = df.get_columns();
            let string_columns: Vec<Vec<Option<String>>> = columns
                .iter()
                .map(|col| {
                    (0..num_rows)
                        .map(|row| {
                            if col.is_null(row) {
                                None
                            } else {
                                Some(crate::array_util::value_to_string(col, row))
                            }
                        })
                        .collect()
                })
                .collect();

            let prepared = self.connection.borrow().prepare(&insert_sql).map_err(|e| {
                GgsqlError::ReaderError(format!("Failed to prepare INSERT for '{}': {}", name, e))
            })?;

            for row_idx in 0..num_rows {
                let row_values: Vec<Option<Vec<u16>>> = string_columns
                    .iter()
                    .map(|col| col[row_idx].as_ref().map(|s| s.encode_utf16().collect()))
                    .collect();

                // StrLen_or_Ind is in bytes for character data.
                let mut indicators: Vec<SqlLen> = row_values
                    .iter()
                    .map(|v| match v {
                        Some(units) => (units.len() * 2) as SqlLen,
                        None => SQL_NULL_DATA,
                    })
                    .collect();

                for (col_idx, value) in row_values.iter().enumerate() {
                    let (ptr, len) = match value {
                        Some(units) => (units.as_ptr(), units.len() as SqlLen),
                        None => (std::ptr::null(), 0),
                    };
                    unsafe {
                        prepared.bind_text_parameter(
                            (col_idx + 1) as u16,
                            ptr,
                            len,
                            &mut indicators[col_idx],
                        )?;
                    }
                }

                prepared.execute().map_err(|e| {
                    GgsqlError::ReaderError(format!(
                        "Failed to insert row {} into '{}': {}",
                        row_idx, name, e
                    ))
                })?;

                prepared.reset_params()?;
            }
        }

        self.registered_tables.note_registered(name);
        Ok(())
    }
}

impl Reader for OdbcReader {
    fn execute_sql(&self, sql: &str) -> Result<DataFrame> {
        self.with_credential_retry(|| self.execute_sql_once(sql))
    }

    fn register(&self, name: &str, df: DataFrame, replace: bool) -> Result<()> {
        super::validate_table_name(name)?;
        self.with_credential_retry(|| self.register_once(name, &df, replace))
    }

    fn unregister(&self, name: &str) -> Result<()> {
        if !self.registered_tables.is_registered(name) {
            return Err(GgsqlError::ReaderError(format!(
                "Table '{}' was not registered via this reader",
                name
            )));
        }

        let sql = self.dialect.drop_table_sql(name);
        self.with_credential_retry(|| {
            drop_registered_table(&self.registered_tables, name, || {
                self.connection
                    .borrow()
                    .execute(&sql)
                    .map(|_| ())
                    .map_err(|e| {
                        GgsqlError::ReaderError(format!(
                            "Failed to unregister table '{}': {}",
                            name, e
                        ))
                    })
            })
        })
    }

    fn execute(&self, query: &str) -> Result<super::ResolvedSpec> {
        super::execute_with_reader(self, query)
    }

    fn dialect(&self) -> &dyn super::SqlDialect {
        self.dialect
    }

    fn list_catalogs(&self) -> Result<Vec<String>> {
        self.with_credential_retry(|| {
            // ODBC spec: CatalogName="%", SchemaName="", TableName=""
            let stmt = wrapper::sql_tables(
                &self.connection.borrow(),
                Some("%"),
                Some(""),
                Some(""),
                None,
            )?;
            let df = cursor_to_dataframe(stmt, self.batch_size, self.numeric_as_double)?;
            let mut catalogs = extract_string_column_ci(&df, "TABLE_CAT")?;
            catalogs.sort();
            catalogs.dedup();
            Ok(catalogs)
        })
    }

    fn list_schemas(&self, _catalog: &str) -> Result<Vec<String>> {
        self.with_credential_retry(|| {
            // ODBC spec: CatalogName="", SchemaName="%", TableName=""
            let stmt = wrapper::sql_tables(
                &self.connection.borrow(),
                Some(""),
                Some("%"),
                Some(""),
                None,
            )?;
            let df = cursor_to_dataframe(stmt, self.batch_size, self.numeric_as_double)?;
            let mut schemas = extract_string_column_ci(&df, "TABLE_SCHEM")?;
            schemas.sort();
            schemas.dedup();
            Ok(schemas)
        })
    }

    fn list_tables(&self, catalog: &str, schema: &str) -> Result<Vec<super::TableInfo>> {
        let cat = if catalog.is_empty() {
            None
        } else {
            Some(catalog)
        };
        let sch = if schema.is_empty() {
            None
        } else {
            Some(schema)
        };
        self.with_credential_retry(|| {
            let stmt = wrapper::sql_tables(
                &self.connection.borrow(),
                cat,
                sch,
                Some("%"),
                Some("TABLE,VIEW"),
            )?;
            let df = cursor_to_dataframe(stmt, self.batch_size, self.numeric_as_double)?;
            extract_table_infos_ci(&df)
        })
    }

    fn list_columns(
        &self,
        catalog: &str,
        schema: &str,
        table: &str,
    ) -> Result<Vec<super::ColumnInfo>> {
        let cat = if catalog.is_empty() {
            None
        } else {
            Some(catalog)
        };
        let sch = if schema.is_empty() {
            None
        } else {
            Some(schema)
        };
        self.with_credential_retry(|| {
            let stmt =
                wrapper::sql_columns(&self.connection.borrow(), cat, sch, Some(table), None)?;
            let df = cursor_to_dataframe(stmt, self.batch_size, self.numeric_as_double)?;
            extract_column_infos_ci(&df)
        })
    }
}

/// Find a column in a DataFrame by name (case-insensitive).
fn find_column_ci<'a>(df: &'a DataFrame, name: &str) -> Option<&'a ArrayRef> {
    let lower = name.to_lowercase();
    let schema = df.schema();
    for (i, field) in schema.fields().iter().enumerate() {
        if field.name().to_lowercase() == lower {
            return Some(&df.get_columns()[i]);
        }
    }
    None
}

fn extract_string_column_ci(df: &DataFrame, col_name: &str) -> Result<Vec<String>> {
    let col = find_column_ci(df, col_name).ok_or_else(|| {
        GgsqlError::ReaderError(format!("Column '{}' not found in ODBC result", col_name))
    })?;
    let mut results = Vec::with_capacity(df.height());
    for i in 0..df.height() {
        if !col.is_null(i) {
            results.push(crate::array_util::value_to_string(col, i));
        }
    }
    Ok(results)
}

fn extract_table_infos_ci(df: &DataFrame) -> Result<Vec<super::TableInfo>> {
    let name_col = find_column_ci(df, "TABLE_NAME").ok_or_else(|| {
        GgsqlError::ReaderError("Column 'TABLE_NAME' not found in ODBC result".into())
    })?;
    let type_col = find_column_ci(df, "TABLE_TYPE").ok_or_else(|| {
        GgsqlError::ReaderError("Column 'TABLE_TYPE' not found in ODBC result".into())
    })?;
    let mut results = Vec::with_capacity(df.height());
    for i in 0..df.height() {
        if !name_col.is_null(i) {
            results.push(super::TableInfo {
                name: crate::array_util::value_to_string(name_col, i),
                table_type: crate::array_util::value_to_string(type_col, i),
            });
        }
    }
    Ok(results)
}

fn extract_column_infos_ci(df: &DataFrame) -> Result<Vec<super::ColumnInfo>> {
    let name_col = find_column_ci(df, "COLUMN_NAME").ok_or_else(|| {
        GgsqlError::ReaderError("Column 'COLUMN_NAME' not found in ODBC result".into())
    })?;
    let type_col = find_column_ci(df, "TYPE_NAME").ok_or_else(|| {
        GgsqlError::ReaderError("Column 'TYPE_NAME' not found in ODBC result".into())
    })?;
    let mut results = Vec::with_capacity(df.height());
    for i in 0..df.height() {
        if !name_col.is_null(i) {
            results.push(super::ColumnInfo {
                name: crate::array_util::value_to_string(name_col, i),
                data_type: crate::array_util::value_to_string(type_col, i),
            });
        }
    }
    Ok(results)
}

// ============================================================================
// Column builder (accumulates typed values across batches)
// ============================================================================

enum ColumnBuilder {
    Int8(Vec<Option<i8>>),
    Int16(Vec<Option<i16>>),
    Int32(Vec<Option<i32>>),
    Int64(Vec<Option<i64>>),
    Float32(Vec<Option<f32>>),
    Float64(Vec<Option<f64>>),
    Boolean(Vec<Option<bool>>),
    Date(Vec<Option<i32>>),
    Time(Vec<Option<i64>>),
    Timestamp(Vec<Option<i64>>),
    Text(Vec<Option<String>>),
}

impl ColumnBuilder {
    fn from_sql_type(
        sql_type: SqlSmallInt,
        col_size: SqlULen,
        decimal_digits: SqlSmallInt,
        numeric_as_double: bool,
    ) -> Self {
        match sql_type {
            SQL_TINYINT => Self::Int8(Vec::new()),
            SQL_SMALLINT => Self::Int16(Vec::new()),
            SQL_INTEGER => Self::Int32(Vec::new()),
            SQL_BIGINT => Self::Int64(Vec::new()),
            SQL_REAL => Self::Float32(Vec::new()),
            SQL_DOUBLE | SQL_FLOAT => Self::Float64(Vec::new()),
            // Integer-scale numerics keep an integer type (and their
            // precision past 2^53) — except where the driver cannot convert
            // DECIMAL to an integer C type (Oracle fails with HY090; see the
            // registry's `odbc_numeric_as_double`). >15 digits cannot be
            // trusted to Int64, so those bind as double too.
            SQL_NUMERIC | SQL_DECIMAL
                if !numeric_as_double && decimal_digits == 0 && (1..=15).contains(&col_size) =>
            {
                Self::Int64(Vec::new())
            }
            SQL_NUMERIC | SQL_DECIMAL => Self::Float64(Vec::new()),
            SQL_BIT => Self::Boolean(Vec::new()),
            SQL_TYPE_DATE => Self::Date(Vec::new()),
            SQL_TYPE_TIME => Self::Time(Vec::new()),
            SQL_TYPE_TIMESTAMP => Self::Timestamp(Vec::new()),
            _ => Self::Text(Vec::new()),
        }
    }

    fn c_type(&self) -> SqlSmallInt {
        match self {
            Self::Int8(_) => SQL_C_STINYINT,
            Self::Int16(_) => SQL_C_SSHORT,
            Self::Int32(_) => SQL_C_SLONG,
            Self::Int64(_) => SQL_C_SBIGINT,
            Self::Float32(_) => SQL_C_FLOAT,
            Self::Float64(_) => SQL_C_DOUBLE,
            Self::Boolean(_) => SQL_C_BIT,
            Self::Date(_) => SQL_C_TYPE_DATE,
            Self::Time(_) => SQL_C_TYPE_TIME,
            Self::Timestamp(_) => SQL_C_TYPE_TIMESTAMP,
            Self::Text(_) => SQL_C_WCHAR,
        }
    }

    fn element_size(&self) -> usize {
        match self {
            Self::Int8(_) => std::mem::size_of::<i8>(),
            Self::Int16(_) => std::mem::size_of::<i16>(),
            Self::Int32(_) => std::mem::size_of::<i32>(),
            Self::Int64(_) => std::mem::size_of::<i64>(),
            Self::Float32(_) => std::mem::size_of::<f32>(),
            Self::Float64(_) => std::mem::size_of::<f64>(),
            Self::Boolean(_) => 1,
            Self::Date(_) => std::mem::size_of::<SqlDateStruct>(),
            Self::Time(_) => std::mem::size_of::<SqlTimeStruct>(),
            Self::Timestamp(_) => std::mem::size_of::<SqlTimestampStruct>(),
            Self::Text(_) => 0, // text uses a separate buffer
        }
    }

    fn into_named_array(self, name: &str) -> (String, ArrayRef) {
        let array: ArrayRef = match self {
            Self::Int8(v) => Arc::new(Int8Array::from(v)),
            Self::Int16(v) => Arc::new(Int16Array::from(v)),
            Self::Int32(v) => Arc::new(Int32Array::from(v)),
            Self::Int64(v) => Arc::new(Int64Array::from(v)),
            Self::Float32(v) => Arc::new(Float32Array::from(v)),
            Self::Float64(v) => Arc::new(Float64Array::from(v)),
            Self::Boolean(v) => Arc::new(BooleanArray::from(v)),
            Self::Date(v) => Arc::new(Date32Array::from(v)),
            Self::Time(v) => Arc::new(Time64NanosecondArray::from(v)),
            Self::Timestamp(v) => Arc::new(TimestampMicrosecondArray::from(v)),
            Self::Text(v) => {
                let refs: Vec<Option<&str>> = v.iter().map(|s| s.as_deref()).collect();
                Arc::new(StringArray::from(refs))
            }
        };
        (name.to_string(), array)
    }
}

// ============================================================================
// Date/time conversion helpers
// ============================================================================

fn odbc_date_to_days(d: &SqlDateStruct) -> Option<i32> {
    chrono::NaiveDate::from_ymd_opt(d.year as i32, d.month as u32, d.day as u32).map(|date| {
        let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
        (date - epoch).num_days() as i32
    })
}

fn odbc_time_to_nanos(t: &SqlTimeStruct) -> i64 {
    let h = t.hour as i64;
    let m = t.minute as i64;
    let s = t.second as i64;
    (h * 3600 + m * 60 + s) * 1_000_000_000
}

fn odbc_timestamp_to_micros(ts: &SqlTimestampStruct) -> Option<i64> {
    chrono::NaiveDate::from_ymd_opt(ts.year as i32, ts.month as u32, ts.day as u32)
        .and_then(|date| {
            date.and_hms_nano_opt(
                ts.hour as u32,
                ts.minute as u32,
                ts.second as u32,
                ts.fraction,
            )
        })
        .map(|dt| dt.and_utc().timestamp_micros())
}

// ============================================================================
// Cursor → DataFrame conversion
// ============================================================================

const BATCH_SIZE: usize = 1000;
/// Per-cell text fetch buffer, in UTF-16 code units (text binds as
/// `SQL_C_WCHAR`). Values longer than this are an explicit error (see the
/// `ColumnBuilder::Text` arm of `extract_batch`) rather than silently
/// truncated; 16 Ki units keeps a 1000-row batch of one text column at
/// 32 MiB.
const DEFAULT_TEXT_BUF_SIZE: usize = 16384;
/// Cap on the per-cell text buffer sized from the driver-reported column
/// size, bounding batch memory (a 1000-row batch of one text column at the
/// cap is ~2 GiB; values beyond the buffer size are an explicit error).
const MAX_TEXT_BUF_SIZE: usize = 1024 * 1024;

/// Reinterpret native-endian bytes as UTF-16 code units, dropping a
/// trailing odd byte if present.
fn u16_units(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_ne_bytes([c[0], c[1]]))
        .collect()
}

struct ColumnBuffer {
    data: Vec<u8>,
    indicators: Vec<SqlLen>,
    text_buf_size: usize,
}

fn cursor_to_dataframe(
    stmt: Statement,
    batch_size: usize,
    numeric_as_double: bool,
) -> Result<DataFrame> {
    let col_count = stmt.num_result_cols()?;
    if col_count == 0 {
        return Ok(DataFrame::empty());
    }

    // Describe all columns
    let mut col_names = Vec::with_capacity(col_count);
    let mut col_sizes = Vec::with_capacity(col_count);
    let mut builders = Vec::with_capacity(col_count);

    for i in 1..=col_count as u16 {
        let (name, data_type, col_size, decimal_digits, _nullable) = stmt.describe_col(i)?;
        col_names.push(name);
        col_sizes.push(col_size);
        builders.push(ColumnBuilder::from_sql_type(
            data_type,
            col_size,
            decimal_digits,
            numeric_as_double,
        ));
    }

    // Set up batch fetching
    stmt.setup_batch_fetch(batch_size)?;
    let mut rows_fetched: SqlULen = 0;
    unsafe { stmt.set_rows_fetched_ptr(&mut rows_fetched)? };

    // Allocate and bind buffers
    let mut buffers: Vec<ColumnBuffer> = builders
        .iter()
        .enumerate()
        .map(|(i, builder)| {
            let (elem_size, text_buf_size) = if matches!(builder, ColumnBuilder::Text(_)) {
                // Size the per-cell buffer from the driver-reported column
                // size when available (×2 for UTF-16 surrogate pairs), so a
                // VARCHAR(4000) doesn't pay the default and long values in
                // sized columns fit. Unsized columns (LONG/CLOB) get the
                // default; anything longer is an explicit error, never a
                // silent truncation. +1 unit for the null terminator; the
                // buffer holds u16 code units in a byte vector, so the byte
                // size is always even.
                let size = if col_sizes[i] > 0 {
                    col_sizes[i]
                        .saturating_mul(2)
                        .clamp(DEFAULT_TEXT_BUF_SIZE, MAX_TEXT_BUF_SIZE)
                } else {
                    DEFAULT_TEXT_BUF_SIZE
                };
                ((size + 1) * 2, size)
            } else {
                (builder.element_size(), 0)
            };

            let data = vec![0u8; elem_size * batch_size];
            let indicators = vec![0isize; batch_size];

            let col_num = (i + 1) as u16;
            let c_type = builder.c_type();
            // We'll bind after creating the buffer
            let _ = (col_num, c_type);

            ColumnBuffer {
                data,
                indicators,
                text_buf_size,
            }
        })
        .collect();

    // Bind columns
    for (i, (builder, buf)) in builders.iter().zip(buffers.iter_mut()).enumerate() {
        let col_num = (i + 1) as u16;
        let c_type = builder.c_type();
        let elem_size = if matches!(builder, ColumnBuilder::Text(_)) {
            ((buf.text_buf_size + 1) * 2) as SqlLen
        } else {
            builder.element_size() as SqlLen
        };

        stmt.bind_col(
            col_num,
            c_type,
            buf.data.as_mut_ptr() as SqlPointer,
            elem_size,
            buf.indicators.as_mut_ptr(),
        )?;
    }

    // Fetch loop
    loop {
        rows_fetched = 0;
        let rc = stmt.fetch_raw();

        match rc {
            SQL_NO_DATA => break,
            SQL_SUCCESS | SQL_SUCCESS_WITH_INFO => {}
            _ => {
                let diag = wrapper::extract_diagnostic(SQL_HANDLE_STMT, stmt.handle() as SqlHandle);
                return Err(GgsqlError::ReaderError(format!(
                    "Failed to fetch batch: {diag}"
                )));
            }
        }

        let n = rows_fetched as usize;
        if n == 0 {
            break;
        }

        // Extract data from buffers into builders
        for (col_idx, (builder, buf)) in builders.iter_mut().zip(buffers.iter()).enumerate() {
            extract_batch(builder, buf, n, &col_names[col_idx])?;
        }
    }

    // Convert builders to named arrays
    let named_arrays: Vec<(String, ArrayRef)> = col_names
        .iter()
        .zip(builders)
        .map(|(name, builder)| builder.into_named_array(name))
        .collect();

    DataFrame::new(named_arrays)
}

fn extract_batch(
    builder: &mut ColumnBuilder,
    buf: &ColumnBuffer,
    num_rows: usize,
    col_name: &str,
) -> Result<()> {
    for row in 0..num_rows {
        let indicator = buf.indicators[row];
        let is_null = indicator == SQL_NULL_DATA;

        match builder {
            ColumnBuilder::Int8(v) => {
                if is_null {
                    v.push(None);
                } else {
                    let val = buf.data[row * std::mem::size_of::<i8>()] as i8;
                    v.push(Some(val));
                }
            }
            ColumnBuilder::Int16(v) => {
                if is_null {
                    v.push(None);
                } else {
                    let offset = row * std::mem::size_of::<i16>();
                    let val = i16::from_ne_bytes(buf.data[offset..offset + 2].try_into().unwrap());
                    v.push(Some(val));
                }
            }
            ColumnBuilder::Int32(v) => {
                if is_null {
                    v.push(None);
                } else {
                    let offset = row * std::mem::size_of::<i32>();
                    let val = i32::from_ne_bytes(buf.data[offset..offset + 4].try_into().unwrap());
                    v.push(Some(val));
                }
            }
            ColumnBuilder::Int64(v) => {
                if is_null {
                    v.push(None);
                } else {
                    let offset = row * std::mem::size_of::<i64>();
                    let val = i64::from_ne_bytes(buf.data[offset..offset + 8].try_into().unwrap());
                    v.push(Some(val));
                }
            }
            ColumnBuilder::Float32(v) => {
                if is_null {
                    v.push(None);
                } else {
                    let offset = row * std::mem::size_of::<f32>();
                    let val = f32::from_ne_bytes(buf.data[offset..offset + 4].try_into().unwrap());
                    v.push(Some(val));
                }
            }
            ColumnBuilder::Float64(v) => {
                if is_null {
                    v.push(None);
                } else {
                    let offset = row * std::mem::size_of::<f64>();
                    let val = f64::from_ne_bytes(buf.data[offset..offset + 8].try_into().unwrap());
                    v.push(Some(val));
                }
            }
            ColumnBuilder::Boolean(v) => {
                if is_null {
                    v.push(None);
                } else {
                    v.push(Some(buf.data[row] != 0));
                }
            }
            ColumnBuilder::Date(v) => {
                if is_null {
                    v.push(None);
                } else {
                    let size = std::mem::size_of::<SqlDateStruct>();
                    let offset = row * size;
                    let d: SqlDateStruct = unsafe {
                        std::ptr::read_unaligned(buf.data[offset..].as_ptr() as *const _)
                    };
                    v.push(odbc_date_to_days(&d));
                }
            }
            ColumnBuilder::Time(v) => {
                if is_null {
                    v.push(None);
                } else {
                    let size = std::mem::size_of::<SqlTimeStruct>();
                    let offset = row * size;
                    let t: SqlTimeStruct = unsafe {
                        std::ptr::read_unaligned(buf.data[offset..].as_ptr() as *const _)
                    };
                    v.push(Some(odbc_time_to_nanos(&t)));
                }
            }
            ColumnBuilder::Timestamp(v) => {
                if is_null {
                    v.push(None);
                } else {
                    let size = std::mem::size_of::<SqlTimestampStruct>();
                    let offset = row * size;
                    let ts: SqlTimestampStruct = unsafe {
                        std::ptr::read_unaligned(buf.data[offset..].as_ptr() as *const _)
                    };
                    v.push(odbc_timestamp_to_micros(&ts));
                }
            }
            ColumnBuilder::Text(v) => {
                if is_null {
                    v.push(None);
                } else {
                    // Text is bound as SQL_C_WCHAR: the buffer holds u16
                    // code units and the indicator reports bytes.
                    let elem_size = (buf.text_buf_size + 1) * 2;
                    let offset = row * elem_size;
                    // indicator is the actual byte length, but may be
                    // SQL_NO_TOTAL (-4) if the driver can't determine length.
                    // In that case, scan for the null terminator (0u16).
                    let actual_units = if indicator >= 0 {
                        if indicator as usize > buf.text_buf_size * 2 {
                            return Err(GgsqlError::ReaderError(format!(
                                "ODBC text value in column '{}' is {} bytes, exceeding the \
                                 {}-byte fetch buffer; refusing to return a truncated value",
                                col_name,
                                indicator,
                                buf.text_buf_size * 2,
                            )));
                        }
                        indicator as usize / 2
                    } else {
                        let units = u16_units(&buf.data[offset..offset + buf.text_buf_size * 2]);
                        match units.iter().position(|&u| u == 0) {
                            Some(pos) => pos,
                            // No terminator: the value filled the buffer and
                            // the driver can't tell us its true length —
                            // almost certainly truncated.
                            None => {
                                return Err(GgsqlError::ReaderError(format!(
                                    "ODBC text value in column '{}' exceeds the {}-byte fetch \
                                     buffer (driver reports SQL_NO_TOTAL); refusing to return \
                                     a truncated value",
                                    col_name,
                                    buf.text_buf_size * 2,
                                )))
                            }
                        }
                    };
                    let units = u16_units(&buf.data[offset..offset + actual_units * 2]);
                    let s = String::from_utf16_lossy(&units);
                    v.push(Some(s));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_dialect_from_dbms_name() {
        let d = crate::reader::registry::detect(Some("Snowflake"), None)
            .unwrap()
            .dialect();
        assert!(!d.sql_greatest(&["a", "b"]).is_empty());

        let d = crate::reader::registry::detect(None, Some("Snowflake ODBC Driver"))
            .unwrap()
            .dialect();
        assert!(!d.sql_greatest(&["a", "b"]).is_empty());

        let err = crate::reader::registry::detect(None, Some("SomeOther"))
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("dialect=ansi"), "got: {err}");
    }

    #[test]
    fn test_register_column_type_via_shared_mapping() {
        use crate::reader::AnsiDialect;
        let ty = |d: &DataType| crate::reader::register_column_type(&AnsiDialect, d).unwrap();
        assert_eq!(ty(&DataType::Int64), "BIGINT");
        assert_eq!(ty(&DataType::Float64), "DOUBLE PRECISION");
        assert_eq!(ty(&DataType::Boolean), "BOOLEAN");
        assert_eq!(ty(&DataType::Date32), "DATE");
        assert_eq!(ty(&DataType::Utf8), "VARCHAR");
    }

    #[test]
    fn test_column_builder_from_sql_type() {
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_TINYINT, 0, 0, false),
            ColumnBuilder::Int8(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_SMALLINT, 0, 0, false),
            ColumnBuilder::Int16(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_INTEGER, 0, 0, false),
            ColumnBuilder::Int32(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_BIGINT, 0, 0, false),
            ColumnBuilder::Int64(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_REAL, 0, 0, false),
            ColumnBuilder::Float32(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_DOUBLE, 0, 0, false),
            ColumnBuilder::Float64(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_FLOAT, 0, 0, false),
            ColumnBuilder::Float64(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_BIT, 0, 0, false),
            ColumnBuilder::Boolean(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_TYPE_DATE, 0, 0, false),
            ColumnBuilder::Date(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_TYPE_TIME, 0, 0, false),
            ColumnBuilder::Time(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_TYPE_TIMESTAMP, 0, 0, false),
            ColumnBuilder::Timestamp(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_VARCHAR, 0, 0, false),
            ColumnBuilder::Text(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_WVARCHAR, 0, 0, false),
            ColumnBuilder::Text(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_LONGVARCHAR, 0, 0, false),
            ColumnBuilder::Text(_)
        ));
        // Integer-scale numerics bind as Int64 where the driver supports
        // it; past 15 digits, with a fractional scale, or with
        // numeric_as_double (Oracle rejects SQL_DECIMAL → SQL_C_SBIGINT
        // with HY090), they bind as double.
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_NUMERIC, 5, 0, false),
            ColumnBuilder::Int64(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_NUMERIC, 15, 0, false),
            ColumnBuilder::Int64(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_NUMERIC, 20, 0, false),
            ColumnBuilder::Float64(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_NUMERIC, 10, 2, false),
            ColumnBuilder::Float64(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_NUMERIC, 5, 0, true),
            ColumnBuilder::Float64(_)
        ));
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_NUMERIC, 25, 0, false),
            ColumnBuilder::Float64(_)
        ));
        // Decimal with scale>0 maps to Float64
        assert!(matches!(
            ColumnBuilder::from_sql_type(SQL_DECIMAL, 10, 2, false),
            ColumnBuilder::Float64(_)
        ));
    }

    #[test]
    fn test_column_builder_c_types() {
        assert_eq!(ColumnBuilder::Int8(vec![]).c_type(), SQL_C_STINYINT);
        assert_eq!(ColumnBuilder::Int16(vec![]).c_type(), SQL_C_SSHORT);
        assert_eq!(ColumnBuilder::Int32(vec![]).c_type(), SQL_C_SLONG);
        assert_eq!(ColumnBuilder::Int64(vec![]).c_type(), SQL_C_SBIGINT);
        assert_eq!(ColumnBuilder::Float32(vec![]).c_type(), SQL_C_FLOAT);
        assert_eq!(ColumnBuilder::Float64(vec![]).c_type(), SQL_C_DOUBLE);
        assert_eq!(ColumnBuilder::Boolean(vec![]).c_type(), SQL_C_BIT);
        assert_eq!(ColumnBuilder::Date(vec![]).c_type(), SQL_C_TYPE_DATE);
        assert_eq!(ColumnBuilder::Time(vec![]).c_type(), SQL_C_TYPE_TIME);
        assert_eq!(
            ColumnBuilder::Timestamp(vec![]).c_type(),
            SQL_C_TYPE_TIMESTAMP
        );
        assert_eq!(ColumnBuilder::Text(vec![]).c_type(), SQL_C_WCHAR);
    }

    #[test]
    fn test_column_builder_element_sizes() {
        assert_eq!(ColumnBuilder::Int8(vec![]).element_size(), 1);
        assert_eq!(ColumnBuilder::Int16(vec![]).element_size(), 2);
        assert_eq!(ColumnBuilder::Int32(vec![]).element_size(), 4);
        assert_eq!(ColumnBuilder::Int64(vec![]).element_size(), 8);
        assert_eq!(ColumnBuilder::Float32(vec![]).element_size(), 4);
        assert_eq!(ColumnBuilder::Float64(vec![]).element_size(), 8);
        assert_eq!(ColumnBuilder::Boolean(vec![]).element_size(), 1);
        assert!(ColumnBuilder::Date(vec![]).element_size() >= 6);
        assert!(ColumnBuilder::Time(vec![]).element_size() >= 6);
        assert!(ColumnBuilder::Timestamp(vec![]).element_size() >= 14);
        assert_eq!(ColumnBuilder::Text(vec![]).element_size(), 0);
    }

    #[test]
    fn test_column_builder_into_named_array() {
        let builder = ColumnBuilder::Int64(vec![Some(1), None, Some(3)]);
        let (name, array) = builder.into_named_array("col");
        assert_eq!(name, "col");
        assert_eq!(array.len(), 3);
        assert!(!array.is_null(0));
        assert!(array.is_null(1));
        assert!(!array.is_null(2));

        let builder = ColumnBuilder::Text(vec![Some("hello".into()), None]);
        let (_, array) = builder.into_named_array("t");
        assert_eq!(array.len(), 2);
        assert!(!array.is_null(0));
        assert!(array.is_null(1));

        let builder = ColumnBuilder::Boolean(vec![Some(true), Some(false)]);
        let (_, array) = builder.into_named_array("b");
        assert_eq!(array.len(), 2);
    }

    #[test]
    fn test_odbc_date_to_days() {
        let d = SqlDateStruct {
            year: 1970,
            month: 1,
            day: 1,
        };
        assert_eq!(odbc_date_to_days(&d), Some(0));

        let d = SqlDateStruct {
            year: 2000,
            month: 1,
            day: 1,
        };
        assert_eq!(odbc_date_to_days(&d), Some(10957));

        let d = SqlDateStruct {
            year: 2024,
            month: 2,
            day: 29,
        };
        assert!(odbc_date_to_days(&d).is_some());

        let d = SqlDateStruct {
            year: 2024,
            month: 13,
            day: 1,
        };
        assert_eq!(odbc_date_to_days(&d), None);
    }

    #[test]
    fn test_odbc_time_to_nanos() {
        let t = SqlTimeStruct {
            hour: 0,
            minute: 0,
            second: 0,
        };
        assert_eq!(odbc_time_to_nanos(&t), 0);

        let t = SqlTimeStruct {
            hour: 1,
            minute: 30,
            second: 45,
        };
        assert_eq!(odbc_time_to_nanos(&t), (3600 + 1800 + 45) * 1_000_000_000);

        let t = SqlTimeStruct {
            hour: 23,
            minute: 59,
            second: 59,
        };
        assert_eq!(odbc_time_to_nanos(&t), (86399) * 1_000_000_000);
    }

    #[test]
    fn test_odbc_timestamp_to_micros() {
        let ts = SqlTimestampStruct {
            year: 1970,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            fraction: 0,
        };
        assert_eq!(odbc_timestamp_to_micros(&ts), Some(0));

        let ts = SqlTimestampStruct {
            year: 2024,
            month: 6,
            day: 15,
            hour: 12,
            minute: 30,
            second: 45,
            fraction: 0,
        };
        assert!(odbc_timestamp_to_micros(&ts).unwrap() > 0);

        let ts = SqlTimestampStruct {
            year: 2024,
            month: 13,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            fraction: 0,
        };
        assert_eq!(odbc_timestamp_to_micros(&ts), None);
    }

    #[test]
    fn test_succeeded() {
        assert!(ffi::succeeded(SQL_SUCCESS));
        assert!(ffi::succeeded(SQL_SUCCESS_WITH_INFO));
        assert!(!ffi::succeeded(SQL_ERROR));
        assert!(!ffi::succeeded(SQL_NO_DATA));
        assert!(!ffi::succeeded(SQL_INVALID_HANDLE));
    }

    #[test]
    fn test_try_load_error_without_odbc() {
        // This tests the error path — if ODBC *is* installed it returns Ok,
        // if not it returns a descriptive error. Either way it shouldn't panic.
        let result = ffi::try_load();
        match result {
            Ok(()) => {} // ODBC is available on this machine
            Err(e) => {
                assert!(
                    e.contains("ODBC driver manager not found") || e.contains("GGSQL_ODBC_LIBRARY")
                );
            }
        }
    }

    #[test]
    fn test_connect_missing_prefix() {
        let result = OdbcReader::from_connection_string("DSN=foo");
        match result {
            Err(e) => assert!(e.to_string().contains("odbc://"), "Got: {}", e),
            Ok(_) => panic!("Should have failed without odbc:// prefix"),
        }
    }

    // ========================================================================
    // ODBC integration tests
    //
    // These require ODBC DSNs to be configured on the machine. Run with:
    //   cargo test --package ggsql -- odbc::tests --include-ignored --nocapture
    // ========================================================================

    fn try_connect(dsn: &str) -> Option<OdbcReader> {
        OdbcReader::from_connection_string(&format!("odbc://DSN={}", dsn)).ok()
    }

    // --- PostgreSQL via ODBC -------------------------------------------------

    const PG_DSN: &str = "ggsql-pg-test";

    #[test]
    #[ignore]
    fn pg_connect_and_detect_dialect() {
        let reader = try_connect(PG_DSN).expect("Cannot connect to PostgreSQL ODBC DSN");
        assert_eq!(
            reader.connection.borrow().dbms_name().as_deref(),
            Some("PostgreSQL")
        );
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_integer() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader.execute_sql("SELECT 42 AS value").unwrap();
        assert_eq!(df.height(), 1);
        assert_eq!(df.width(), 1);
        let col = df.column("value").unwrap();
        assert_eq!(crate::array_util::value_to_string(col, 0), "42");
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_float() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader
            .execute_sql("SELECT 4.28::double precision AS foo")
            .unwrap();
        assert_eq!(df.height(), 1);
        let col = df.column("foo").unwrap();
        let val: f64 = crate::array_util::value_to_string(col, 0).parse().unwrap();
        assert!((val - 4.28).abs() < 0.001);
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_boolean() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader.execute_sql("SELECT true AS t, false AS f").unwrap();
        assert_eq!(df.height(), 1);
        let t = df.column("t").unwrap();
        let f = df.column("f").unwrap();
        assert!(!t.is_null(0));
        assert!(!f.is_null(0));
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_date() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader.execute_sql("SELECT DATE '2024-06-15' AS d").unwrap();
        assert_eq!(df.height(), 1);
        let col = df.column("d").unwrap();
        assert!(!col.is_null(0));
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_timestamp() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader
            .execute_sql("SELECT TIMESTAMP '2024-06-15 12:30:45' AS ts")
            .unwrap();
        assert_eq!(df.height(), 1);
        let col = df.column("ts").unwrap();
        assert!(!col.is_null(0));
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_multiple_types() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader
            .execute_sql("SELECT 1 AS i, 2.5::double precision AS f, 'hello' AS s, true AS b")
            .unwrap();
        assert_eq!(df.height(), 1);
        assert_eq!(df.width(), 4);
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_multiple_rows() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader
            .execute_sql("SELECT generate_series AS n FROM generate_series(1, 100)")
            .unwrap();
        assert_eq!(df.height(), 100);
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_large_batch() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader
            .execute_sql("SELECT generate_series AS n FROM generate_series(1, 5000)")
            .unwrap();
        assert_eq!(df.height(), 5000);
        let col = df.column("n").unwrap();
        assert!(!col.is_null(0));
        assert!(!col.is_null(4999));
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_nulls() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader
            .execute_sql("SELECT NULL::integer AS x UNION ALL SELECT 1")
            .unwrap();
        assert_eq!(df.height(), 2);
        let col = df.column("x").unwrap();
        assert!(col.is_null(0));
        assert!(!col.is_null(1));
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_null_text() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader
            .execute_sql("SELECT NULL::text AS s UNION ALL SELECT 'hello'")
            .unwrap();
        assert_eq!(df.height(), 2);
        let col = df.column("s").unwrap();
        assert!(col.is_null(0));
        assert_eq!(crate::array_util::value_to_string(col, 1), "hello");
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_empty_result() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader.execute_sql("SELECT 1 AS x WHERE false").unwrap();
        assert_eq!(df.height(), 0);
        assert_eq!(df.width(), 1);
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_ddl_returns_empty() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader
            .execute_sql("CREATE TEMPORARY TABLE __ggsql_test_ddl (x int)")
            .unwrap();
        assert_eq!(df.height(), 0);
        let _ = reader.execute_sql("DROP TABLE IF EXISTS __ggsql_test_ddl");
    }

    #[test]
    #[ignore]
    fn pg_execute_sql_unicode() {
        let reader = try_connect(PG_DSN).unwrap();
        let df = reader
            .execute_sql("SELECT 'héllo wörld 日本語' AS s")
            .unwrap();
        assert_eq!(df.height(), 1);
        let col = df.column("s").unwrap();
        let val = crate::array_util::value_to_string(col, 0);
        assert!(val.contains("héllo"));
        assert!(val.contains("日本語"));
    }

    #[test]
    #[ignore]
    fn pg_list_catalogs() {
        use crate::reader::Reader;
        let reader = try_connect(PG_DSN).unwrap();
        let catalogs = reader.list_catalogs().unwrap();
        assert!(!catalogs.is_empty(), "Should have at least one catalog");
    }

    #[test]
    #[ignore]
    fn pg_list_schemas() {
        use crate::reader::Reader;
        let reader = try_connect(PG_DSN).unwrap();
        let schemas = reader.list_schemas("").unwrap();
        assert!(
            schemas.iter().any(|s| s == "public"),
            "Should contain 'public' schema, got: {:?}",
            schemas
        );
    }

    #[test]
    #[ignore]
    fn pg_list_tables() {
        use crate::reader::Reader;
        let reader = try_connect(PG_DSN).unwrap();
        let tables = reader.list_tables("", "public").unwrap();
        for t in &tables {
            assert!(!t.name.is_empty());
            assert!(!t.table_type.is_empty());
        }
    }

    #[test]
    #[ignore]
    fn pg_list_columns() {
        use crate::reader::Reader;
        let reader = try_connect(PG_DSN).unwrap();
        // Create a temp table so we have something to list columns for
        let _ = reader.execute_sql(
            "CREATE TEMPORARY TABLE __ggsql_test_cols (id int, name text, score double precision)",
        );
        let cols = reader.list_columns("", "pg_temp_3", "__ggsql_test_cols");
        // May fail if schema name differs, just check it doesn't crash
        if let Ok(cols) = cols {
            if !cols.is_empty() {
                assert!(!cols[0].name.is_empty());
                assert!(!cols[0].data_type.is_empty());
            }
        }
        let _ = reader.execute_sql("DROP TABLE IF EXISTS __ggsql_test_cols");
    }

    #[test]
    #[ignore]
    fn pg_register_and_query() {
        use crate::reader::Reader;
        let reader = try_connect(PG_DSN).unwrap();

        let df = crate::df!(
            "name" => vec!["alice", "bob", "carol"],
            "score" => vec![85i64, 92, 78]
        )
        .unwrap();

        reader.register("__ggsql_test_reg", df, true).unwrap();

        let result = reader
            .execute_sql("SELECT name, score FROM __ggsql_test_reg ORDER BY name")
            .unwrap();
        assert_eq!(result.height(), 3);

        let name_col = result.column("name").unwrap();
        assert_eq!(crate::array_util::value_to_string(name_col, 0), "alice");

        reader.unregister("__ggsql_test_reg").unwrap();
    }

    #[test]
    #[ignore]
    fn pg_register_with_nulls() {
        use crate::reader::Reader;
        let reader = try_connect(PG_DSN).unwrap();

        let df = crate::df!(
            "x" => vec![Some(1i64), None, Some(3)],
            "s" => vec![Some("a"), None, Some("c")]
        )
        .unwrap();

        reader.register("__ggsql_test_null", df, true).unwrap();

        let result = reader
            .execute_sql("SELECT x, s FROM __ggsql_test_null ORDER BY x NULLS FIRST")
            .unwrap();
        assert_eq!(result.height(), 3);
        let x = result.column("x").unwrap();
        assert!(x.is_null(0));
        assert!(!x.is_null(1));

        reader.unregister("__ggsql_test_null").unwrap();
    }

    #[test]
    #[ignore]
    fn pg_unregister_nonexistent_errors() {
        use crate::reader::Reader;
        let reader = try_connect(PG_DSN).unwrap();
        assert!(reader.unregister("__does_not_exist__").is_err());
    }

    // --- PostgreSQL PostGIS spatial tests ------------------------------------

    #[cfg(feature = "spatial")]
    #[test]
    #[ignore]
    fn pg_spatial_create_temp_table() {
        let reader = try_connect(PG_DSN).unwrap();
        reader
            .execute_sql("CREATE EXTENSION IF NOT EXISTS postgis")
            .unwrap();
        reader
            .execute_sql("DROP TABLE IF EXISTS __ggsql_spatial_test")
            .unwrap();
        reader
            .execute_sql(
                "CREATE TEMP TABLE __ggsql_spatial_test (name TEXT, geom GEOMETRY(Polygon, 4326))",
            )
            .unwrap();
        reader
            .execute_sql(
                "INSERT INTO __ggsql_spatial_test VALUES \
                 ('a', ST_GeomFromText('POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))', 4326))",
            )
            .unwrap();
        let df = reader
            .execute_sql("SELECT name, ST_AsBinary(geom) AS geom FROM __ggsql_spatial_test")
            .unwrap();
        assert_eq!(df.height(), 1);
    }

    #[cfg(feature = "spatial")]
    #[test]
    #[ignore]
    fn pg_spatial_st_transform_proj_string() {
        let reader = try_connect(PG_DSN).unwrap();
        reader
            .execute_sql("CREATE EXTENSION IF NOT EXISTS postgis")
            .unwrap();
        let df = reader
            .execute_sql(
                "SELECT ST_AsText(ST_Transform(\
                    ST_SetSRID(ST_Point(10, 50), 4326), \
                    '+proj=laea +lon_0=10 +lat_0=52'\
                 )) AS wkt",
            )
            .unwrap();
        assert_eq!(df.height(), 1);
        let col = df.column("wkt").unwrap();
        let wkt = crate::array_util::value_to_string(col, 0);
        assert!(wkt.contains("POINT"), "Expected POINT, got: {}", wkt);
    }

    #[cfg(feature = "spatial")]
    #[test]
    #[ignore]
    fn pg_spatial_st_transform_srid() {
        let reader = try_connect(PG_DSN).unwrap();
        reader
            .execute_sql("CREATE EXTENSION IF NOT EXISTS postgis")
            .unwrap();
        let df = reader
            .execute_sql(
                "SELECT ST_SRID(ST_Transform(ST_SetSRID(ST_Point(10, 50), 4326), 3857)) AS srid",
            )
            .unwrap();
        assert_eq!(df.height(), 1);
        let col = df.column("srid").unwrap();
        assert_eq!(crate::array_util::value_to_string(col, 0), "3857");
    }

    #[cfg(all(feature = "spatial", feature = "vegalite"))]
    #[test]
    #[ignore]
    fn pg_spatial_end_to_end_projection() {
        use crate::reader::Reader;
        let reader = try_connect(PG_DSN).unwrap();
        reader
            .execute_sql("CREATE EXTENSION IF NOT EXISTS postgis")
            .unwrap();
        reader
            .execute_sql("DROP TABLE IF EXISTS __ggsql_countries")
            .unwrap();
        reader
            .execute_sql(
                "CREATE TABLE __ggsql_countries (\
                    name TEXT, geom GEOMETRY(Polygon, 4326)\
                 )",
            )
            .unwrap();
        reader
            .execute_sql(
                "INSERT INTO __ggsql_countries VALUES \
                 ('France', ST_GeomFromText(\
                    'POLYGON((2.5 51.1, -4.8 48.4, -1.7 43.3, 3.0 42.4, 7.7 48.9, 2.5 51.1))', 4326)),\
                 ('Germany', ST_GeomFromText(\
                    'POLYGON((6.0 54.8, 14.7 54.0, 15.0 51.0, 12.1 47.7, 5.9 47.6, 6.0 54.8))', 4326))",
            )
            .unwrap();

        let spec = reader
            .execute(
                "SELECT name, geom FROM __ggsql_countries \
                 VISUALISE name AS fill \
                 DRAW spatial MAPPING geom AS geometry \
                 PROJECT TO lambert",
            )
            .unwrap();

        let plot = spec.as_plot().unwrap();
        assert_eq!(plot.plot.layers.len(), 1);
        assert!(plot.layer_data(0).unwrap().height() > 0);

        reader.execute_sql("DROP TABLE __ggsql_countries").unwrap();
    }

    #[cfg(all(feature = "spatial", feature = "vegalite"))]
    #[test]
    #[ignore]
    fn pg_spatial_orthographic_clip() {
        use crate::reader::Reader;
        let reader = try_connect(PG_DSN).unwrap();
        reader
            .execute_sql("CREATE EXTENSION IF NOT EXISTS postgis")
            .unwrap();
        reader
            .execute_sql("DROP TABLE IF EXISTS __ggsql_clip_test")
            .unwrap();
        reader
            .execute_sql(
                "CREATE TABLE __ggsql_clip_test (\
                    name TEXT, geom GEOMETRY(Polygon, 4326)\
                 )",
            )
            .unwrap();
        reader
            .execute_sql(
                "INSERT INTO __ggsql_clip_test VALUES \
                 ('visible', ST_GeomFromText(\
                    'POLYGON((5 45, 15 45, 15 55, 5 55, 5 45))', 4326)),\
                 ('hidden', ST_GeomFromText(\
                    'POLYGON((170 -40, 180 -40, 180 -30, 170 -30, 170 -40))', 4326))",
            )
            .unwrap();

        let spec = reader
            .execute(
                "SELECT name, geom FROM __ggsql_clip_test \
                 VISUALISE name AS fill \
                 DRAW spatial MAPPING geom AS geometry \
                 PROJECT TO orthographic SETTING origin => (10, 50)",
            )
            .unwrap();

        // Only the visible polygon should survive clipping
        assert_eq!(spec.as_plot().unwrap().layer_data(0).unwrap().height(), 1);

        reader.execute_sql("DROP TABLE __ggsql_clip_test").unwrap();
    }

    #[cfg(all(feature = "spatial", feature = "vegalite"))]
    #[test]
    #[ignore]
    fn pg_spatial_point_layer_projection() {
        use crate::reader::Reader;
        use crate::writer::Writer;
        let reader = try_connect(PG_DSN).unwrap();
        reader
            .execute_sql("CREATE EXTENSION IF NOT EXISTS postgis")
            .unwrap();
        reader
            .execute_sql("DROP TABLE IF EXISTS __ggsql_cities")
            .unwrap();
        reader
            .execute_sql(
                "CREATE TABLE __ggsql_cities (\
                    name TEXT, lon DOUBLE PRECISION, lat DOUBLE PRECISION\
                 )",
            )
            .unwrap();
        reader
            .execute_sql(
                "INSERT INTO __ggsql_cities VALUES \
                 ('Amsterdam', 4.90, 52.37),\
                 ('Paris', 2.35, 48.86),\
                 ('Berlin', 13.40, 52.52)",
            )
            .unwrap();

        let spec = reader
            .execute(
                "SELECT name, lon, lat FROM __ggsql_cities \
                 VISUALISE lon AS lon, lat AS lat, name AS label \
                 DRAW point \
                 PROJECT TO lambert SETTING origin => (10, 50)",
            )
            .unwrap();

        let plot = spec.as_plot().unwrap();
        assert_eq!(plot.plot.layers.len(), 1);
        let df = plot.layer_data(0).unwrap();
        assert_eq!(df.height(), 3);

        let writer = crate::writer::vegalite::VegaLiteWriter::new();
        let json_str = writer.write_plot(&plot.plot, &plot.data).unwrap();
        let vl_spec: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // Coordinates should be projected (not raw lon/lat)
        let data = vl_spec["data"]["values"].as_array().unwrap();
        let layer_key = plot.plot.layers[0].data_key.as_ref().unwrap();
        let rows: Vec<_> = data
            .iter()
            .filter(|r| r[crate::naming::SOURCE_COLUMN] == layer_key.as_str())
            .collect();
        assert_eq!(rows.len(), 3);
        for row in &rows {
            let lon = row[crate::naming::aesthetic_column("pos1")]
                .as_f64()
                .expect("pos1 should be numeric");
            let lat = row[crate::naming::aesthetic_column("pos2")]
                .as_f64()
                .expect("pos2 should be numeric");
            // LAEA centered on (10, 50) produces meter-scale values, not degrees
            assert!(
                lon.abs() > 100.0 || lat.abs() > 100.0,
                "Expected projected coordinates (meters), got ({lon}, {lat})"
            );
        }

        reader.execute_sql("DROP TABLE __ggsql_cities").unwrap();
    }

    // --- SQLite via ODBC -----------------------------------------------------

    const SQLITE_DSN: &str = "ggsql-sqlite-test";

    #[test]
    #[ignore]
    fn sqlite_connect_and_detect_dialect() {
        let reader = try_connect(SQLITE_DSN).expect("Cannot connect to SQLite ODBC DSN");
        let dbms = reader.connection.borrow().dbms_name().unwrap_or_default();
        assert!(
            dbms.to_lowercase().contains("sqlite"),
            "Expected SQLite, got: {}",
            dbms
        );
    }

    #[test]
    #[ignore]
    fn sqlite_execute_sql_integer() {
        let reader = try_connect(SQLITE_DSN).unwrap();
        let df = reader.execute_sql("SELECT 42 AS value").unwrap();
        assert_eq!(df.height(), 1);
        let col = df.column("value").unwrap();
        assert_eq!(crate::array_util::value_to_string(col, 0), "42");
    }

    #[test]
    #[ignore]
    fn sqlite_execute_sql_text() {
        let reader = try_connect(SQLITE_DSN).unwrap();
        let df = reader
            .execute_sql("SELECT 'hello world' AS greeting")
            .unwrap();
        assert_eq!(df.height(), 1);
        let col = df.column("greeting").unwrap();
        assert_eq!(crate::array_util::value_to_string(col, 0), "hello world");
    }

    #[test]
    #[ignore]
    fn sqlite_execute_sql_multiple_rows() {
        let reader = try_connect(SQLITE_DSN).unwrap();
        // SQLite doesn't have generate_series by default, use VALUES
        let df = reader
            .execute_sql(
                "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 50) SELECT x FROM cnt",
            )
            .unwrap();
        assert_eq!(df.height(), 50);
    }

    #[test]
    #[ignore]
    fn sqlite_execute_sql_nulls() {
        let reader = try_connect(SQLITE_DSN).unwrap();
        let df = reader
            .execute_sql("SELECT NULL AS x UNION ALL SELECT 1")
            .unwrap();
        assert_eq!(df.height(), 2);
        let col = df.column("x").unwrap();
        assert!(col.is_null(0));
    }

    #[test]
    #[ignore]
    fn sqlite_list_catalogs_empty() {
        use crate::reader::Reader;
        let reader = try_connect(SQLITE_DSN).unwrap();
        let catalogs = reader.list_catalogs().unwrap();
        // SQLite ODBC driver typically returns no catalogs
        let _ = catalogs;
    }

    #[test]
    #[ignore]
    fn sqlite_list_schemas() {
        use crate::reader::Reader;
        let reader = try_connect(SQLITE_DSN).unwrap();
        let schemas = reader.list_schemas("").unwrap();
        let _ = schemas;
    }

    #[test]
    #[ignore]
    fn sqlite_list_tables() {
        use crate::reader::Reader;
        let reader = try_connect(SQLITE_DSN).unwrap();
        let tables = reader.list_tables("", "").unwrap();
        let _ = tables;
    }

    #[test]
    #[ignore]
    fn sqlite_list_columns() {
        use crate::reader::Reader;
        let reader = try_connect(SQLITE_DSN).unwrap();
        // Create a table to list columns for
        let _ = reader
            .execute_sql("CREATE TABLE IF NOT EXISTS __ggsql_test_cols (id INTEGER, name TEXT)");
        let cols = reader.list_columns("", "", "__ggsql_test_cols").unwrap();
        if !cols.is_empty() {
            assert!(!cols[0].name.is_empty());
        }
        let _ = reader.execute_sql("DROP TABLE IF EXISTS __ggsql_test_cols");
    }

    #[test]
    #[ignore]
    fn sqlite_register_and_query() {
        use crate::reader::Reader;
        let reader = try_connect(SQLITE_DSN).unwrap();

        let df = crate::df!(
            "x" => vec![1i64, 2, 3],
            "y" => vec![10i64, 20, 30]
        )
        .unwrap();

        reader.register("__ggsql_test_reg", df, true).unwrap();

        let result = reader
            .execute_sql("SELECT x, y FROM __ggsql_test_reg ORDER BY x")
            .unwrap();
        assert_eq!(result.height(), 3);

        reader.unregister("__ggsql_test_reg").unwrap();
    }

    /// The error a Databricks statement returned after its Workbench token
    /// expired, as recorded on Workbench (Simba Spark ODBC, SQLSTATE 08006).
    const DATABRICKS_EXPIRED: &str = "ODBC execute failed: [08006] [RStudio][ThriftExtension] (10) Access token expired:  Bearer error=\"invalid_token\", error_description=\"The access token expired\"";

    fn entry(scheme: &str) -> &'static crate::reader::registry::DatabaseEntry {
        crate::reader::registry::detect(Some(scheme), None).unwrap()
    }

    #[test]
    fn test_databricks_expired_token_is_expired_credential() {
        assert!(is_expired_credential(
            entry("databricks"),
            DATABRICKS_EXPIRED
        ));
    }

    #[test]
    fn test_expired_credential_match_ignores_case() {
        assert!(is_expired_credential(
            entry("databricks"),
            "ACCESS TOKEN EXPIRED"
        ));
    }

    #[test]
    fn test_syntax_error_is_not_expired_credential() {
        let syntax =
            "ODBC execute failed: [42000] [RStudio][Hardy] (80) Syntax or semantic analysis error";
        assert!(!is_expired_credential(entry("databricks"), syntax));
    }

    #[test]
    fn test_generic_08006_is_not_expired_credential() {
        let dropped = "ODBC execute failed: [08006] Communication link failure";
        assert!(!is_expired_credential(entry("databricks"), dropped));
    }

    #[test]
    fn test_snowflake_entry_does_not_match_databricks_expiry() {
        assert!(!is_expired_credential(
            entry("snowflake"),
            DATABRICKS_EXPIRED
        ));
    }

    #[test]
    fn test_retry_reconnects_once_after_expired_credential() {
        let attempts = std::cell::Cell::new(0);
        let reconnects = std::cell::Cell::new(0);
        let result = retry_after_expired_credential(
            Some(entry("databricks")),
            || {
                attempts.set(attempts.get() + 1);
                if attempts.get() == 1 {
                    Err(GgsqlError::ReaderError(DATABRICKS_EXPIRED.into()))
                } else {
                    Ok(42)
                }
            },
            || {
                reconnects.set(reconnects.get() + 1);
                Ok(())
            },
        );
        assert_eq!(result.unwrap(), 42);
        assert_eq!(attempts.get(), 2);
        assert_eq!(reconnects.get(), 1);
    }

    #[test]
    fn test_retry_returns_second_failure_without_reconnecting_again() {
        let attempts = std::cell::Cell::new(0);
        let reconnects = std::cell::Cell::new(0);
        let result: Result<i32> = retry_after_expired_credential(
            Some(entry("databricks")),
            || {
                attempts.set(attempts.get() + 1);
                Err(GgsqlError::ReaderError(DATABRICKS_EXPIRED.into()))
            },
            || {
                reconnects.set(reconnects.get() + 1);
                Ok(())
            },
        );
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Access token expired"));
        assert_eq!(attempts.get(), 2);
        assert_eq!(reconnects.get(), 1);
    }

    #[test]
    fn test_retry_leaves_other_errors_alone() {
        let attempts = std::cell::Cell::new(0);
        let reconnects = std::cell::Cell::new(0);
        let result: Result<i32> = retry_after_expired_credential(
            Some(entry("databricks")),
            || {
                attempts.set(attempts.get() + 1);
                Err(GgsqlError::ReaderError("[42000] Syntax error".into()))
            },
            || {
                reconnects.set(reconnects.get() + 1);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert_eq!(attempts.get(), 1);
        assert_eq!(reconnects.get(), 0);
    }

    #[test]
    fn test_retry_returns_reconnect_failure() {
        let result: Result<i32> = retry_after_expired_credential(
            Some(entry("databricks")),
            || Err(GgsqlError::ReaderError(DATABRICKS_EXPIRED.into())),
            || {
                Err(GgsqlError::ReaderError(
                    "ODBC connect failed: no token".into(),
                ))
            },
        );
        assert!(result.unwrap_err().to_string().contains("no token"));
    }

    #[test]
    fn test_unregister_retry_succeeds_when_reconnect_dropped_the_table() {
        let tables = crate::reader::RegisteredTables::new();
        tables.note_registered("t");
        let drops = std::cell::Cell::new(0);
        let result = retry_after_expired_credential(
            Some(entry("databricks")),
            || {
                drop_registered_table(&tables, "t", || {
                    drops.set(drops.get() + 1);
                    Err(GgsqlError::ReaderError(DATABRICKS_EXPIRED.into()))
                })
            },
            || {
                tables.clear();
                Ok(())
            },
        );
        assert!(result.is_ok());
        assert_eq!(drops.get(), 1);
        assert!(!tables.is_registered("t"));
    }

    #[test]
    fn test_drop_registered_table_keeps_name_when_drop_fails() {
        let tables = crate::reader::RegisteredTables::new();
        tables.note_registered("t");
        let result = drop_registered_table(&tables, "t", || {
            Err(GgsqlError::ReaderError("[42000] Syntax error".into()))
        });
        assert!(result.is_err());
        assert!(tables.is_registered("t"));
    }

    #[test]
    fn test_drop_registered_table_forgets_name_after_drop() {
        let tables = crate::reader::RegisteredTables::new();
        tables.note_registered("t");
        drop_registered_table(&tables, "t", || Ok(())).unwrap();
        assert!(!tables.is_registered("t"));
    }
}
