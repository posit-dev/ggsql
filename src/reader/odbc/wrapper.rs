//! Safe Rust wrappers around ODBC handles.
//!
//! Provides `Environment`, `Connection`, `Statement`, and `PreparedStatement`
//! types that own ODBC handles and call through the runtime-loaded FFI.

use super::ffi::*;
use crate::{GgsqlError, Result};
use std::sync::OnceLock;

// ============================================================================
// Diagnostic helpers
// ============================================================================

pub(crate) fn extract_diagnostic(handle_type: SqlSmallInt, handle: SqlHandle) -> String {
    let f = fns();
    let mut parts = Vec::new();

    // Drivers may stack several records; the first is not always the most
    // specific (unixODBC translation errors can shadow the driver's record).
    for rec in 1..=8u16 {
        let mut state = [0u16; 6];
        let mut native_error: SqlInteger = 0;
        let mut buf = vec![0u16; 1024];
        let mut text_len: SqlSmallInt = 0;

        let rc = unsafe {
            (f.SQLGetDiagRecW)(
                handle_type,
                handle,
                rec as SqlSmallInt,
                state.as_mut_ptr(),
                &mut native_error,
                buf.as_mut_ptr(),
                buf.len() as SqlSmallInt,
                &mut text_len,
            )
        };

        if rc == SQL_NO_DATA {
            break;
        }
        if !succeeded(rc) {
            break;
        }

        if text_len as usize >= buf.len() {
            // Clamp to what fits a SqlSmallInt length argument — a longer
            // diagnostic would wrap the `as SqlSmallInt` cast negative.
            let new_len = (text_len as usize + 1).min(SqlSmallInt::MAX as usize);
            buf.resize(new_len, 0);
            let mut text_len2: SqlSmallInt = 0;
            let rc2 = unsafe {
                (f.SQLGetDiagRecW)(
                    handle_type,
                    handle,
                    rec as SqlSmallInt,
                    state.as_mut_ptr(),
                    &mut native_error,
                    buf.as_mut_ptr(),
                    buf.len() as SqlSmallInt,
                    &mut text_len2,
                )
            };
            if succeeded(rc2) {
                text_len = text_len2;
            }
        }

        let n = (text_len.max(0) as usize).min(buf.len());
        let state_str = wide_to_string(&state[..5]);
        let msg = String::from_utf16_lossy(&buf[..n]);
        parts.push(format!("[{state_str}] (native {native_error}) {msg}"));
    }

    if parts.is_empty() {
        "Unknown ODBC error (no diagnostic record)".to_string()
    } else {
        parts.join(" | ")
    }
}

fn check(rc: SqlReturn, handle_type: SqlSmallInt, handle: SqlHandle, context: &str) -> Result<()> {
    match rc {
        SQL_SUCCESS | SQL_SUCCESS_WITH_INFO => Ok(()),
        SQL_NO_DATA => Ok(()),
        _ => {
            let diag = extract_diagnostic(handle_type, handle);
            Err(GgsqlError::ReaderError(format!("{}: {}", context, diag)))
        }
    }
}

/// Check if the SQLSTATE from the last operation matches a specific code.
fn sqlstate_is(handle_type: SqlSmallInt, handle: SqlHandle, expected: &[u8; 5]) -> bool {
    let f = fns();
    let mut state = [0u16; 6];
    let mut native_error: SqlInteger = 0;
    let mut text_len: SqlSmallInt = 0;
    let rc = unsafe {
        (f.SQLGetDiagRecW)(
            handle_type,
            handle,
            1,
            state.as_mut_ptr(),
            &mut native_error,
            std::ptr::null_mut(),
            0,
            &mut text_len,
        )
    };
    succeeded(rc)
        && state[..5]
            .iter()
            .map(|&c| c as u8)
            .eq(expected.iter().copied())
}

// ============================================================================
// UTF-16 helpers for the wide ODBC entry points
// ============================================================================

/// Decode UTF-16 code units as a string, tolerating unpaired surrogates.
fn wide_to_string(units: &[u16]) -> String {
    String::from_utf16_lossy(units)
}

/// Encode `s` as UTF-16 without a terminator; interior NUL is an error.
fn str_to_wide(s: &str) -> Result<Vec<u16>> {
    if s.contains('\0') {
        return Err(GgsqlError::ReaderError(
            "ODBC string argument contains null byte".into(),
        ));
    }
    Ok(s.encode_utf16().collect())
}

// ============================================================================
// Environment
// ============================================================================

pub struct Environment {
    handle: SqlHEnv,
}

unsafe impl Send for Environment {}
unsafe impl Sync for Environment {}

impl Environment {
    fn new(version: SqlInteger) -> Result<Self> {
        let f = fns();
        let mut handle = SQL_NULL_HANDLE;
        let rc = unsafe { (f.SQLAllocHandle)(SQL_HANDLE_ENV, SQL_NULL_HANDLE, &mut handle) };
        if !succeeded(rc) {
            return Err(GgsqlError::ReaderError(
                "Failed to allocate ODBC environment handle".into(),
            ));
        }

        let rc =
            unsafe { (f.SQLSetEnvAttr)(handle, SQL_ATTR_ODBC_VERSION, version as SqlPointer, 0) };
        check(rc, SQL_HANDLE_ENV, handle, "Failed to set ODBC version")?;

        Ok(Environment { handle })
    }

    pub fn handle(&self) -> SqlHEnv {
        self.handle
    }
}

impl Drop for Environment {
    fn drop(&mut self) {
        let f = fns();
        unsafe { (f.SQLFreeHandle)(SQL_HANDLE_ENV, self.handle) };
    }
}

/// Lazily initialized per-process ODBC environment at the given version.
fn env_singleton(
    slot: &'static OnceLock<std::result::Result<Environment, String>>,
    version: SqlInteger,
) -> Result<&'static Environment> {
    let result = slot.get_or_init(|| Environment::new(version).map_err(|e| e.to_string()));
    match result {
        Ok(env) => Ok(env),
        Err(e) => Err(GgsqlError::ReaderError(e.clone())),
    }
}

/// Global ODBC environment (singleton per process).
pub fn odbc_env() -> Result<&'static Environment> {
    static ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();
    env_singleton(&ENV, SQL_OV_ODBC3_80)
}

/// Environment with ODBC 3.0 (rather than 3.80) semantics. Some drivers
/// (MonetDB) fail `SQLAllocHandle` on SQL_HANDLE_DBC under a 3.80
/// environment — unixODBC's IM005 — but connect fine under 3.0; used as a
/// fallback after an IM005 from [`odbc_env`].
pub fn odbc_env_legacy() -> Result<&'static Environment> {
    static ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();
    env_singleton(&ENV, SQL_OV_ODBC3)
}

// ============================================================================
// Connection
// ============================================================================

pub struct Connection {
    handle: SqlHDbc,
}

unsafe impl Send for Connection {}

/// Allocate a statement handle on `conn`, or report `context` with the
/// connection's diagnostics.
fn alloc_stmt(conn: &Connection, context: &str) -> Result<SqlHStmt> {
    let f = fns();
    let mut stmt_handle = SQL_NULL_HANDLE;
    let rc = unsafe { (f.SQLAllocHandle)(SQL_HANDLE_STMT, conn.handle(), &mut stmt_handle) };
    check(rc, SQL_HANDLE_DBC, conn.handle(), context)?;
    Ok(stmt_handle)
}

/// Free a statement handle on an error path (best effort — the error being
/// handled takes precedence over cleanup failures).
///
/// # Safety
/// `handle` must be a live statement handle.
unsafe fn free_stmt(handle: SqlHStmt) {
    let f = fns();
    unsafe { (f.SQLFreeHandle)(SQL_HANDLE_STMT, handle) };
}

/// Drop a statement handle. Freeing has no meaningful recovery path — a
/// failure leaves the handle for the driver manager to reap at disconnect —
/// so failures are asserted in debug builds and otherwise ignored.
fn drop_stmt_handle(handle: SqlHStmt) {
    let rc = unsafe { (fns().SQLFreeHandle)(SQL_HANDLE_STMT, handle) };
    // Skip the assert while unwinding: a second panic here would abort.
    debug_assert!(
        succeeded(rc) || std::thread::panicking(),
        "SQLFreeHandle(STMT) failed: {}",
        extract_diagnostic(SQL_HANDLE_STMT, handle)
    );
}

impl Connection {
    pub fn connect(env: &Environment, conn_str: &str) -> Result<Self> {
        let f = fns();
        let mut handle = SQL_NULL_HANDLE;
        let rc = unsafe { (f.SQLAllocHandle)(SQL_HANDLE_DBC, env.handle(), &mut handle) };
        if !succeeded(rc) {
            return Err(GgsqlError::ReaderError(
                "Failed to allocate ODBC connection handle".into(),
            ));
        }

        let conn_wide = str_to_wide(conn_str)
            .map_err(|_| GgsqlError::ReaderError("Connection string contains null byte".into()))?;
        let rc = unsafe {
            (f.SQLDriverConnectW)(
                handle,
                std::ptr::null_mut(), // no window handle
                conn_wide.as_ptr(),
                conn_wide.len() as SqlSmallInt,
                std::ptr::null_mut(), // no output buffer
                0,
                std::ptr::null_mut(),
                SQL_DRIVER_NOPROMPT,
            )
        };
        if !succeeded(rc) {
            let diag = extract_diagnostic(SQL_HANDLE_DBC, handle);
            unsafe { (f.SQLFreeHandle)(SQL_HANDLE_DBC, handle) };
            return Err(GgsqlError::ReaderError(format!(
                "ODBC connection failed: {}",
                diag
            )));
        }

        Ok(Connection { handle })
    }

    pub fn handle(&self) -> SqlHDbc {
        self.handle
    }

    /// Execute a SQL statement, returning a Statement if it produces a result set.
    pub fn execute(&self, sql: &str) -> Result<Option<Statement>> {
        let f = fns();
        let stmt_handle = alloc_stmt(self, "Failed to allocate statement")?;

        let sql_wide = str_to_wide(sql)
            .map_err(|_| GgsqlError::ReaderError("SQL string contains null byte".into()))?;
        let rc = unsafe {
            (f.SQLExecDirectW)(stmt_handle, sql_wide.as_ptr(), sql_wide.len() as SqlInteger)
        };

        match rc {
            SQL_SUCCESS | SQL_SUCCESS_WITH_INFO => {}
            SQL_NO_DATA => {
                // DDL or statement with no result set
                unsafe { free_stmt(stmt_handle) };
                return Ok(None);
            }
            _ => {
                let diag = extract_diagnostic(SQL_HANDLE_STMT, stmt_handle);
                unsafe { free_stmt(stmt_handle) };
                return Err(GgsqlError::ReaderError(format!(
                    "ODBC execute failed: {}",
                    diag
                )));
            }
        }

        // Check if there's a result set
        let mut col_count: SqlSmallInt = 0;
        let rc = unsafe { (f.SQLNumResultCols)(stmt_handle, &mut col_count) };
        check(
            rc,
            SQL_HANDLE_STMT,
            stmt_handle,
            "Failed to get column count",
        )?;

        if col_count == 0 {
            unsafe { free_stmt(stmt_handle) };
            return Ok(None);
        }

        Ok(Some(Statement {
            handle: stmt_handle,
        }))
    }

    /// Prepare a SQL statement for repeated execution with parameters.
    pub fn prepare(&self, sql: &str) -> Result<PreparedStatement> {
        let f = fns();
        let stmt_handle = alloc_stmt(self, "Failed to allocate statement")?;

        let sql_wide = str_to_wide(sql)
            .map_err(|_| GgsqlError::ReaderError("SQL string contains null byte".into()))?;
        let rc = unsafe {
            (f.SQLPrepareW)(stmt_handle, sql_wide.as_ptr(), sql_wide.len() as SqlInteger)
        };
        if !succeeded(rc) {
            let diag = extract_diagnostic(SQL_HANDLE_STMT, stmt_handle);
            unsafe { free_stmt(stmt_handle) };
            return Err(GgsqlError::ReaderError(format!(
                "ODBC prepare failed: {}",
                diag
            )));
        }

        Ok(PreparedStatement {
            handle: stmt_handle,
        })
    }

    /// Get DBMS name via SQLGetInfoW.
    pub fn dbms_name(&self) -> Option<String> {
        let f = fns();
        let mut buf = vec![0u16; 256];
        let mut len: SqlSmallInt = 0;
        let rc = unsafe {
            (f.SQLGetInfoW)(
                self.handle,
                SQL_DBMS_NAME,
                buf.as_mut_ptr() as SqlPointer,
                (buf.len() * 2) as SqlSmallInt, // byte length, even for W
                &mut len,
            )
        };
        if succeeded(rc) && len > 0 {
            // SQLGetInfo reports string lengths in bytes, not characters.
            let units = (len as usize / 2).min(buf.len());
            Some(wide_to_string(&buf[..units]))
        } else {
            None
        }
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        let f = fns();
        let rc = unsafe { (f.SQLDisconnect)(self.handle) };
        // If there's an open transaction, attempt rollback then retry
        if !succeeded(rc) && sqlstate_is(SQL_HANDLE_DBC, self.handle, b"25000") {
            unsafe {
                (f.SQLEndTran)(SQL_HANDLE_DBC, self.handle, SQL_ROLLBACK);
                (f.SQLDisconnect)(self.handle);
            }
        }
        unsafe { (f.SQLFreeHandle)(SQL_HANDLE_DBC, self.handle) };
    }
}

// ============================================================================
// Statement (result cursor)
// ============================================================================

pub struct Statement {
    handle: SqlHStmt,
}

impl Statement {
    pub fn handle(&self) -> SqlHStmt {
        self.handle
    }

    pub fn num_result_cols(&self) -> Result<usize> {
        let f = fns();
        let mut count: SqlSmallInt = 0;
        let rc = unsafe { (f.SQLNumResultCols)(self.handle, &mut count) };
        check(
            rc,
            SQL_HANDLE_STMT,
            self.handle,
            "Failed to get column count",
        )?;
        Ok(count as usize)
    }

    /// Describe column `col` (1-based).
    /// Returns (name, sql_data_type, column_size, decimal_digits, nullable).
    pub fn describe_col(
        &self,
        col: u16,
    ) -> Result<(String, SqlSmallInt, SqlULen, SqlSmallInt, bool)> {
        let f = fns();
        let mut name_buf = vec![0u16; 256];
        let mut name_len: SqlSmallInt = 0;
        let mut data_type: SqlSmallInt = 0;
        let mut col_size: SqlULen = 0;
        let mut decimal_digits: SqlSmallInt = 0;
        let mut nullable: SqlSmallInt = 0;

        let rc = unsafe {
            (f.SQLDescribeColW)(
                self.handle,
                col,
                name_buf.as_mut_ptr(),
                name_buf.len() as SqlSmallInt,
                &mut name_len,
                &mut data_type,
                &mut col_size,
                &mut decimal_digits,
                &mut nullable,
            )
        };
        check(
            rc,
            SQL_HANDLE_STMT,
            self.handle,
            "Failed to describe column",
        )?;

        // name_len is in characters for the W entry point.
        let name = wide_to_string(&name_buf[..(name_len.max(0) as usize).min(name_buf.len())]);

        Ok((
            name,
            data_type,
            col_size,
            decimal_digits,
            nullable != SQL_NO_NULLS,
        ))
    }

    /// Bind a column buffer for batch fetching (1-based column index).
    pub fn bind_col(
        &self,
        col: u16,
        c_type: SqlSmallInt,
        buffer: SqlPointer,
        buffer_len: SqlLen,
        indicator: *mut SqlLen,
    ) -> Result<()> {
        let f = fns();
        let rc = unsafe { (f.SQLBindCol)(self.handle, col, c_type, buffer, buffer_len, indicator) };
        check(rc, SQL_HANDLE_STMT, self.handle, "Failed to bind column")
    }

    /// Set a statement attribute.
    pub fn set_stmt_attr(
        &self,
        attribute: SqlInteger,
        value: SqlPointer,
        string_length: SqlInteger,
    ) -> Result<()> {
        let f = fns();
        let rc = unsafe { (f.SQLSetStmtAttr)(self.handle, attribute, value, string_length) };
        check(
            rc,
            SQL_HANDLE_STMT,
            self.handle,
            "Failed to set statement attribute",
        )
    }

    /// Set up batch fetching with the given batch size.
    /// Returns a mutable reference location for rows_fetched.
    pub fn setup_batch_fetch(&self, batch_size: usize) -> Result<()> {
        // Column-wise binding
        self.set_stmt_attr(SQL_ATTR_ROW_BIND_TYPE, SQL_BIND_BY_COLUMN as SqlPointer, 0)?;
        // Array size
        self.set_stmt_attr(SQL_ATTR_ROW_ARRAY_SIZE, batch_size as SqlPointer, 0)?;
        Ok(())
    }

    /// Set the rows-fetched pointer.
    ///
    /// # Safety
    /// `rows_fetched` must remain valid and pinned for the lifetime of the cursor.
    pub unsafe fn set_rows_fetched_ptr(&self, rows_fetched: *mut SqlULen) -> Result<()> {
        self.set_stmt_attr(SQL_ATTR_ROWS_FETCHED_PTR, rows_fetched as SqlPointer, 0)
    }

    /// Fetch the next batch of rows. Returns the ODBC return code.
    pub fn fetch_raw(&self) -> SqlReturn {
        let f = fns();
        unsafe { (f.SQLFetch)(self.handle) }
    }
}

impl Drop for Statement {
    fn drop(&mut self) {
        drop_stmt_handle(self.handle);
    }
}

// ============================================================================
// PreparedStatement (for bulk insert)
// ============================================================================

pub struct PreparedStatement {
    handle: SqlHStmt,
}

impl PreparedStatement {
    /// Bind a text parameter (1-based index) as UTF-16 (`SQL_C_WCHAR`).
    ///
    /// # Safety
    /// `value_ptr` and `indicator` must remain valid until execute() or reset_params().
    pub unsafe fn bind_text_parameter(
        &self,
        param_num: u16,
        value_ptr: *const SqlWChar,
        len_chars: SqlLen,
        indicator: *mut SqlLen,
    ) -> Result<()> {
        let f = fns();
        let rc = unsafe {
            (f.SQLBindParameter)(
                self.handle,
                param_num,
                SQL_PARAM_INPUT,
                SQL_C_WCHAR,
                SQL_WVARCHAR,
                len_chars as SqlULen, // column size in characters
                0,
                value_ptr as SqlPointer,
                len_chars * 2, // buffer length in bytes
                indicator,
            )
        };
        check(rc, SQL_HANDLE_STMT, self.handle, "Failed to bind parameter")
    }

    pub fn execute(&self) -> Result<()> {
        let f = fns();
        let rc = unsafe { (f.SQLExecute)(self.handle) };
        check(
            rc,
            SQL_HANDLE_STMT,
            self.handle,
            "Failed to execute prepared statement",
        )
    }

    pub fn reset_params(&self) -> Result<()> {
        let f = fns();
        let rc = unsafe { (f.SQLFreeStmt)(self.handle, SQL_RESET_PARAMS) };
        check(
            rc,
            SQL_HANDLE_STMT,
            self.handle,
            "Failed to reset parameters",
        )
    }
}

impl Drop for PreparedStatement {
    fn drop(&mut self) {
        drop_stmt_handle(self.handle);
    }
}

// ============================================================================
// ODBC catalog function helpers
// ============================================================================

/// Execute SQLTables and return the result as a Statement cursor.
pub fn sql_tables(
    conn: &Connection,
    catalog: Option<&str>,
    schema: Option<&str>,
    table: Option<&str>,
    table_type: Option<&str>,
) -> Result<Statement> {
    let f = fns();
    let stmt_handle = alloc_stmt(conn, "Failed to allocate statement for SQLTables")?;

    let (cat_cs, cat_len) = str_to_odbc_wide(catalog)?;
    let (sch_cs, sch_len) = str_to_odbc_wide(schema)?;
    let (tbl_cs, tbl_len) = str_to_odbc_wide(table)?;
    let (typ_cs, typ_len) = str_to_odbc_wide(table_type)?;

    let rc = unsafe {
        (f.SQLTablesW)(
            stmt_handle,
            wide_ptr(&cat_cs),
            cat_len,
            wide_ptr(&sch_cs),
            sch_len,
            wide_ptr(&tbl_cs),
            tbl_len,
            wide_ptr(&typ_cs),
            typ_len,
        )
    };
    if !succeeded(rc) {
        let diag = extract_diagnostic(SQL_HANDLE_STMT, stmt_handle);
        unsafe { free_stmt(stmt_handle) };
        return Err(GgsqlError::ReaderError(format!(
            "SQLTables failed: {}",
            diag
        )));
    }

    Ok(Statement {
        handle: stmt_handle,
    })
}

/// Execute SQLColumns and return the result as a Statement cursor.
pub fn sql_columns(
    conn: &Connection,
    catalog: Option<&str>,
    schema: Option<&str>,
    table: Option<&str>,
    column: Option<&str>,
) -> Result<Statement> {
    let f = fns();
    let stmt_handle = alloc_stmt(conn, "Failed to allocate statement for SQLColumns")?;

    let (cat_cs, cat_len) = str_to_odbc_wide(catalog)?;
    let (sch_cs, sch_len) = str_to_odbc_wide(schema)?;
    let (tbl_cs, tbl_len) = str_to_odbc_wide(table)?;
    let (col_cs, col_len) = str_to_odbc_wide(column)?;

    let rc = unsafe {
        (f.SQLColumnsW)(
            stmt_handle,
            wide_ptr(&cat_cs),
            cat_len,
            wide_ptr(&sch_cs),
            sch_len,
            wide_ptr(&tbl_cs),
            tbl_len,
            wide_ptr(&col_cs),
            col_len,
        )
    };
    if !succeeded(rc) {
        let diag = extract_diagnostic(SQL_HANDLE_STMT, stmt_handle);
        unsafe { free_stmt(stmt_handle) };
        return Err(GgsqlError::ReaderError(format!(
            "SQLColumns failed: {}",
            diag
        )));
    }

    Ok(Statement {
        handle: stmt_handle,
    })
}

fn str_to_odbc_wide(s: Option<&str>) -> Result<(Option<Vec<SqlWChar>>, SqlSmallInt)> {
    match s {
        Some(s) => {
            let wide = str_to_wide(s).map_err(|_| {
                GgsqlError::ReaderError("ODBC catalog argument contains null byte".into())
            })?;
            let len = wide.len() as SqlSmallInt;
            Ok((Some(wide), len))
        }
        None => Ok((None, 0)),
    }
}

fn wide_ptr(cs: &Option<Vec<SqlWChar>>) -> *const SqlWChar {
    match cs {
        Some(cs) => cs.as_ptr(),
        None => std::ptr::null(),
    }
}
