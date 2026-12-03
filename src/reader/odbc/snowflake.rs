//! Snowflake Workbench credential detection and connection resolution.

/// Registry `odbc_credential_provider` hook for Snowflake: rewrite the
/// connection string to supply credentials before connecting. Resolves a
/// `ConnectionName=` reference from `~/.snowflake/connections.toml`, then
/// injects a Posit Workbench OAuth token when [`workbench_token_for`] finds
/// one for the string.
pub(crate) fn apply_workbench_credentials(conn_str: &mut String) {
    if let Some(resolved) = resolve_connection_name(conn_str) {
        *conn_str = resolved;
    }
    let snowflake_home = std::env::var("SNOWFLAKE_HOME").ok();
    let connections_toml = snowflake_home.as_deref().and_then(|home| {
        std::fs::read_to_string(std::path::Path::new(home).join("connections.toml")).ok()
    });
    if let Some(token) = workbench_token_for(
        conn_str,
        snowflake_home.as_deref(),
        connections_toml.as_deref(),
    ) {
        add_token(conn_str, &token);
    }
}

pub(super) fn has_token(conn_str: &str) -> bool {
    super::has_odbc_key(conn_str, "token")
}

fn home_dir() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var("USERPROFILE")
            .ok()
            .map(std::path::PathBuf::from)
    }
    #[cfg(not(target_os = "windows"))]
    {
        std::env::var("HOME").ok().map(std::path::PathBuf::from)
    }
}

/// Find the Snowflake connections.toml file, checking standard locations.
fn find_snowflake_connections_toml() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;

    if let Ok(snowflake_home) = std::env::var("SNOWFLAKE_HOME") {
        let p = PathBuf::from(&snowflake_home).join("connections.toml");
        if p.exists() {
            return Some(p);
        }
    }

    if let Some(home) = home_dir() {
        let p = home.join(".snowflake").join("connections.toml");
        if p.exists() {
            return Some(p);
        }
    }

    if let Some(home) = home_dir() {
        #[cfg(target_os = "macos")]
        {
            let p = home.join("Library/Application Support/snowflake/connections.toml");
            if p.exists() {
                return Some(p);
            }
        }

        #[cfg(target_os = "linux")]
        {
            let xdg = std::env::var("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|_| home.join(".config"));
            let p = xdg.join("snowflake").join("connections.toml");
            if p.exists() {
                return Some(p);
            }
        }

        #[cfg(target_os = "windows")]
        {
            let p = home.join("AppData/Local/snowflake/connections.toml");
            if p.exists() {
                return Some(p);
            }
        }
    }

    None
}

/// Resolve a `ConnectionName=<name>` parameter in a Snowflake ODBC connection
/// string by reading the named entry from `~/.snowflake/connections.toml` and
/// building a full ODBC connection string from it.
pub(super) fn resolve_connection_name(conn_str: &str) -> Option<String> {
    let lower = conn_str.to_lowercase();
    let cn_key = "connectionname=";
    let cn_start = lower.find(cn_key)?;
    let value_start = cn_start + cn_key.len();

    let rest = &conn_str[value_start..];
    let value_end = rest.find(';').unwrap_or(rest.len());
    let connection_name = rest[..value_end].trim();

    if connection_name.is_empty() {
        return None;
    }

    let toml_path = find_snowflake_connections_toml()?;
    let content = std::fs::read_to_string(&toml_path).ok()?;
    let doc = content.parse::<toml_edit::DocumentMut>().ok()?;

    let entry = doc.get(connection_name)?;
    if !entry.is_table() && !entry.is_inline_table() {
        return None;
    }

    let get_str = |key: &str| -> Option<String> { entry.get(key)?.as_str().map(|s| s.to_string()) };

    let account = get_str("account")?;
    let mut parts = vec![
        "Driver=Snowflake".to_string(),
        format!("Server={}.snowflakecomputing.com", account),
    ];

    if let Some(user) = get_str("user") {
        parts.push(format!("UID={}", user));
    }
    if let Some(password) = get_str("password") {
        parts.push(format!("PWD={}", password));
    }
    if let Some(authenticator) = get_str("authenticator") {
        parts.push(format!("Authenticator={}", authenticator));
    }
    if let Some(token) = get_str("token") {
        parts.push(format!("Token={}", token));
    }
    if let Some(warehouse) = get_str("warehouse") {
        parts.push(format!("Warehouse={}", warehouse));
    }
    if let Some(database) = get_str("database") {
        parts.push(format!("Database={}", database));
    }
    if let Some(schema) = get_str("schema") {
        parts.push(format!("Schema={}", schema));
    }
    if let Some(role) = get_str("role") {
        parts.push(format!("Role={}", role));
    }

    Some(parts.join(";"))
}

/// The Posit Workbench OAuth token to add to a connection string, or `None`.
/// A token is returned only when `snowflake_home` (the value of
/// `SNOWFLAKE_HOME`) is a Workbench-managed path, the string has no
/// credentials of its own (`Token=`, any `Authenticator=` other than `oauth`,
/// or `UID=` with `PWD=`), and its `Server=` names the `[workbench]` account
/// (or the entry's `host`), so the token never goes to an account it was not
/// issued for.
pub(super) fn workbench_token_for(
    conn_str: &str,
    snowflake_home: Option<&str>,
    connections_toml: Option<&str>,
) -> Option<String> {
    use super::{has_odbc_key, normalize_host};

    if !snowflake_home?.contains("posit-workbench") {
        return None;
    }
    let has_password = has_odbc_key(conn_str, "uid") && has_odbc_key(conn_str, "pwd");
    let other_authenticator = crate::reader::connection::odbc_values(conn_str, "authenticator")
        .iter()
        .any(|a| !a.eq_ignore_ascii_case("oauth"));
    if has_token(conn_str) || has_password || other_authenticator {
        return None;
    }

    let doc = connections_toml?.parse::<toml_edit::DocumentMut>().ok()?;
    let entry = doc.get("workbench")?;
    let get_str = |key: &str| entry.get(key)?.as_str().map(str::to_string);

    // A destination that appears more than once is ambiguous: the token goes
    // nowhere rather than to a guess.
    let [server]: [String; 1] = crate::reader::connection::odbc_values(conn_str, "server")
        .try_into()
        .ok()?;
    let server = normalize_host(&server);
    // Snowflake serves an account at its public and PrivateLink hostnames,
    // and an account with underscores in its name also at the hostnames with
    // hyphens in their place. Account names never contain hyphens, so the
    // alias cannot name another account.
    let mut allowed = Vec::new();
    if let Some(account) = get_str("account").map(|a| a.to_lowercase()) {
        for name in [account.clone(), account.replace('_', "-")] {
            allowed.push(format!("{name}.snowflakecomputing.com"));
            allowed.push(format!("{name}.privatelink.snowflakecomputing.com"));
        }
    }
    if let Some(host) = get_str("host") {
        allowed.push(normalize_host(&host));
    }
    if !allowed.contains(&server) {
        return None;
    }

    get_str("token").filter(|token| !token.is_empty())
}

/// Add the Workbench token to a connection string, along with
/// `Authenticator=oauth` unless the string already names it.
pub(super) fn add_token(conn_str: &mut String, token: &str) {
    if is_oauth_authenticator(conn_str) {
        let trimmed = conn_str.trim_end_matches(';').len();
        conn_str.truncate(trimmed);
        conn_str.push_str(";Token=");
        conn_str.push_str(token);
    } else {
        *conn_str = inject_snowflake_token(conn_str, token);
    }
}

fn is_oauth_authenticator(conn_str: &str) -> bool {
    let authenticators = crate::reader::connection::odbc_values(conn_str, "authenticator");
    !authenticators.is_empty()
        && authenticators
            .iter()
            .all(|a| a.eq_ignore_ascii_case("oauth"))
}

/// Inject OAuth token into a Snowflake ODBC connection string.
pub(super) fn inject_snowflake_token(conn_str: &str, token: &str) -> String {
    let mut result = conn_str.trim_end_matches(';').to_string();
    result.push_str(";Authenticator=oauth;Token=");
    result.push_str(token);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_credential_hook_dispatches_on_driver() {
        // The registry dispatches the credential hook on the Driver= value.
        let driver = crate::reader::connection::extract_odbc_value(
            "Driver=Snowflake;Server=foo.snowflakecomputing.com",
            "driver",
        );
        let entry = crate::reader::registry::detect(None, driver.as_deref()).unwrap();
        assert_eq!(entry.scheme, "snowflake");
        assert!(entry.odbc_credential_provider.is_some());

        let driver = crate::reader::connection::extract_odbc_value(
            "Driver={PostgreSQL};Server=localhost",
            "driver",
        );
        let entry = crate::reader::registry::detect(None, driver.as_deref()).unwrap();
        assert!(entry.odbc_credential_provider.is_none());
    }

    #[test]
    fn test_has_token() {
        assert!(has_token("Driver=Snowflake;Token=abc123"));
        assert!(!has_token("Driver=Snowflake;Server=foo"));
    }

    #[test]
    fn test_inject_snowflake_token() {
        let result = inject_snowflake_token(
            "Driver=Snowflake;Server=foo.snowflakecomputing.com",
            "mytoken",
        );
        assert!(result.contains("Authenticator=oauth"));
        assert!(result.contains("Token=mytoken"));
    }

    #[test]
    fn test_resolve_connection_name_with_toml() {
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let toml_path = dir.path().join("connections.toml");
        let mut f = std::fs::File::create(&toml_path).unwrap();
        writeln!(
            f,
            r#"
default_connection_name = "myconn"

[myconn]
account = "myaccount"
user = "myuser"
password = "mypass"
warehouse = "mywh"
database = "mydb"
schema = "public"
role = "myrole"

[other]
account = "otheraccount"
"#
        )
        .unwrap();

        std::env::set_var("SNOWFLAKE_HOME", dir.path());

        let result = resolve_connection_name("Driver=Snowflake;ConnectionName=myconn");
        assert!(result.is_some());
        let conn = result.unwrap();
        assert!(conn.contains("Driver=Snowflake"));
        assert!(conn.contains("Server=myaccount.snowflakecomputing.com"));
        assert!(conn.contains("UID=myuser"));
        assert!(conn.contains("PWD=mypass"));
        assert!(conn.contains("Warehouse=mywh"));
        assert!(conn.contains("Database=mydb"));
        assert!(conn.contains("Schema=public"));
        assert!(conn.contains("Role=myrole"));

        let result2 = resolve_connection_name("Driver=Snowflake;ConnectionName=other");
        assert!(result2.is_some());
        let conn2 = result2.unwrap();
        assert!(conn2.contains("Server=otheraccount.snowflakecomputing.com"));
        assert!(!conn2.contains("UID="));

        let result3 = resolve_connection_name("Driver=Snowflake;ConnectionName=nonexistent");
        assert!(result3.is_none());

        let result4 = resolve_connection_name("Driver=Snowflake;Server=foo");
        assert!(result4.is_none());

        std::env::remove_var("SNOWFLAKE_HOME");
    }

    const SF_HOME: &str = "/home/u/.local/share/posit-workbench/snowflake";
    const SF_TOML: &str =
        "[workbench]\naccount = \"myorg-acct\"\ntoken = \"sf-tok\"\nauthenticator = \"oauth\"\n";
    const SF_DRIVER: &str =
        "Driver=/opt/rstudio-drivers/snowflake/bin/lib/libsnowflakeodbc_sb64.so";

    #[test]
    fn test_token_for_matching_account_server() {
        let s = format!("{SF_DRIVER};Server=MYORG-ACCT.snowflakecomputing.com");
        assert_eq!(
            workbench_token_for(&s, Some(SF_HOME), Some(SF_TOML)),
            Some("sf-tok".into())
        );
    }

    #[test]
    fn test_token_for_matching_spcs_host() {
        let toml = "[workbench]\naccount = \"a\"\nhost = \"a.internal.snowflakecomputing.com\"\ntoken = \"t\"\n";
        let s = format!("{SF_DRIVER};Server=a.internal.snowflakecomputing.com");
        assert_eq!(
            workbench_token_for(&s, Some(SF_HOME), Some(toml)),
            Some("t".into())
        );
    }

    #[test]
    fn test_server_mismatch_gets_no_token() {
        let s = format!("{SF_DRIVER};Server=other.snowflakecomputing.com");
        assert_eq!(workbench_token_for(&s, Some(SF_HOME), Some(SF_TOML)), None);
    }

    #[test]
    fn test_existing_auth_gets_no_token() {
        for extra in [";Authenticator=externalbrowser", ";UID=u;PWD=p", ";Token=x"] {
            let s = format!("{SF_DRIVER};Server=myorg-acct.snowflakecomputing.com{extra}");
            assert_eq!(
                workbench_token_for(&s, Some(SF_HOME), Some(SF_TOML)),
                None,
                "{extra}"
            );
        }
    }

    #[test]
    fn test_oauth_authenticator_without_token_gets_token() {
        let s = format!("{SF_DRIVER};Server=myorg-acct.snowflakecomputing.com;Authenticator=oauth");
        assert_eq!(
            workbench_token_for(&s, Some(SF_HOME), Some(SF_TOML)),
            Some("sf-tok".into())
        );
        let mut conn = s.clone();
        add_token(&mut conn, "sf-tok");
        assert_eq!(conn, format!("{s};Token=sf-tok"));
    }

    #[test]
    fn test_hyphenated_hostname_alias_for_underscore_account() {
        let toml = "[workbench]\naccount = \"myorg-my_acct\"\ntoken = \"t\"\n";
        for server in ["myorg-my_acct", "myorg-my-acct"] {
            let s = format!("{SF_DRIVER};Server={server}.snowflakecomputing.com");
            assert_eq!(
                workbench_token_for(&s, Some(SF_HOME), Some(toml)),
                Some("t".into()),
                "{server}"
            );
        }
        let other = format!("{SF_DRIVER};Server=myorg-other.snowflakecomputing.com");
        assert_eq!(workbench_token_for(&other, Some(SF_HOME), Some(toml)), None);
    }

    #[test]
    fn test_ambiguous_server_gets_no_token() {
        let s = format!(
            "{SF_DRIVER};Warehouse={{w;Server=myorg-acct.snowflakecomputing.com}};Server=other.snowflakecomputing.com"
        );
        let repeated = format!(
            "{SF_DRIVER};Server=myorg-acct.snowflakecomputing.com;Server=other.snowflakecomputing.com"
        );
        for s in [s, repeated] {
            assert_eq!(
                workbench_token_for(&s, Some(SF_HOME), Some(SF_TOML)),
                None,
                "{s}"
            );
        }
    }

    #[test]
    fn test_privatelink_and_url_forms_of_the_account_get_token() {
        let toml = "[workbench]\naccount = \"myorg-my_acct\"\ntoken = \"t\"\n";
        for server in [
            "myorg-my_acct.privatelink.snowflakecomputing.com",
            "myorg-my-acct.privatelink.snowflakecomputing.com",
            "https://myorg-my_acct.snowflakecomputing.com/",
            "myorg-my_acct.snowflakecomputing.com:443",
        ] {
            let s = format!("{SF_DRIVER};Server={server}");
            assert_eq!(
                workbench_token_for(&s, Some(SF_HOME), Some(toml)),
                Some("t".into()),
                "{server}"
            );
        }
        let other = format!("{SF_DRIVER};Server=myorg-other.privatelink.snowflakecomputing.com");
        assert_eq!(workbench_token_for(&other, Some(SF_HOME), Some(toml)), None);
    }

    #[test]
    fn test_empty_or_repeated_auth_keys_count_as_present() {
        for extra in [
            ";Authenticator=",
            ";Authenticator=oauth;Authenticator=snowflake",
            ";UID=;UID=u;PWD=p",
        ] {
            let s = format!("{SF_DRIVER};Server=myorg-acct.snowflakecomputing.com{extra}");
            assert_eq!(
                workbench_token_for(&s, Some(SF_HOME), Some(SF_TOML)),
                None,
                "{extra}"
            );
        }
    }

    #[test]
    fn test_requires_workbench_home() {
        let s = format!("{SF_DRIVER};Server=myorg-acct.snowflakecomputing.com");
        assert_eq!(
            workbench_token_for(&s, Some("/home/u/.snowflake"), Some(SF_TOML)),
            None
        );
    }

    #[test]
    fn test_pro_driver_path_dispatches_to_snowflake() {
        let driver = crate::reader::connection::extract_odbc_value(SF_DRIVER, "driver");
        assert_eq!(
            crate::reader::registry::detect(None, driver.as_deref())
                .unwrap()
                .scheme,
            "snowflake"
        );
    }
}
