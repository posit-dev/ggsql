//! Databricks Workbench credential detection.

use super::{has_odbc_key, normalize_host};

/// Profile read when `DATABRICKS_CONFIG_PROFILE` is unset; the one Posit
/// Workbench writes.
const DEFAULT_PROFILE: &str = "workbench";

/// Registry `odbc_credential_provider` hook for Databricks: when Posit
/// Workbench manages Databricks credentials for this session, add its OAuth
/// token to a connection string that carries no credentials of its own.
pub(crate) fn apply_workbench_credentials(conn_str: &mut String) {
    let config_file = std::env::var("DATABRICKS_CONFIG_FILE").ok();
    let contents = config_file
        .as_deref()
        .and_then(|path| std::fs::read_to_string(path).ok());
    let profile = std::env::var("DATABRICKS_CONFIG_PROFILE")
        .ok()
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| DEFAULT_PROFILE.to_string());
    if let Some(rewritten) = workbench_credentials(
        conn_str,
        config_file.as_deref(),
        contents.as_deref(),
        &profile,
    ) {
        *conn_str = rewritten;
    }
}

/// The connection string with the Workbench token added, or `None` to leave
/// it unchanged. The token is added only when `config_file_env` (the value of
/// `DATABRICKS_CONFIG_FILE`) is a Workbench-managed path, the string has no
/// credentials, and the profile's host is the string's `Host=`, so the token
/// never goes to a workspace it was not issued for.
pub(super) fn workbench_credentials(
    conn_str: &str,
    config_file_env: Option<&str>,
    config_contents: Option<&str>,
    profile: &str,
) -> Option<String> {
    if !config_file_env?.contains("posit-workbench") {
        return None;
    }
    // Any `UID`, `PWD`, `AuthMech` or `Auth_*` key means the caller already
    // chose how to authenticate.
    let chose_auth = has_odbc_key(conn_str, "uid")
        || has_odbc_key(conn_str, "pwd")
        || crate::reader::connection::odbc_pairs(conn_str)
            .iter()
            .any(|(key, _)| key.to_ascii_lowercase().starts_with("auth"));
    if chose_auth {
        return None;
    }
    let (host, token) = read_profile(config_contents?, profile)?;
    // A destination that appears more than once is ambiguous: the token goes
    // nowhere rather than to a guess.
    let [conn_host] = crate::reader::connection::odbc_values(conn_str, "host")
        .try_into()
        .ok()?;
    if token.is_empty() || normalize_host(&host) != normalize_host(&conn_host) {
        return None;
    }
    Some(format!(
        "{};AuthMech=11;Auth_Flow=0;Auth_AccessToken={}",
        conn_str.trim_end_matches(';'),
        token
    ))
}

/// The `(host, token)` pair from the named section of a Databricks config
/// file. Reads only `[section]` headers and `key = value` lines, which is all
/// the file Workbench writes contains.
pub(super) fn read_profile(contents: &str, profile: &str) -> Option<(String, String)> {
    let mut in_profile = false;
    let mut host = None;
    let mut token = None;
    for line in contents.lines().map(str::trim) {
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            in_profile = name.trim() == profile;
        } else if in_profile {
            if let Some((key, value)) = line.split_once('=') {
                match key.trim() {
                    "host" => host = Some(value.trim().to_string()),
                    "token" => token = Some(value.trim().to_string()),
                    _ => {}
                }
            }
        }
    }
    Some((host?, token?))
}

#[cfg(test)]
mod tests {
    use super::*;

    const WB_FILE: &str = "/home/u/.local/share/posit-workbench/databricks/databricks.cfg";
    const WB_CFG: &str =
        "[workbench]\nhost = https://adb-1.azuredatabricks.net\ntoken = dapi-tok\n";
    const LINE: &str = "Driver=/opt/rstudio-drivers/spark/bin/lib/libsparkodbc_sb64.so;Host=adb-1.azuredatabricks.net;Port=443;HTTPPath=/sql/1.0/warehouses/abc";

    #[test]
    fn test_injects_workbench_token() {
        assert_eq!(
            workbench_credentials(LINE, Some(WB_FILE), Some(WB_CFG), "workbench"),
            Some(format!(
                "{LINE};AuthMech=11;Auth_Flow=0;Auth_AccessToken=dapi-tok"
            ))
        );
    }

    #[test]
    fn test_host_mismatch_gets_no_token() {
        let other = LINE.replace("adb-1", "adb-2");
        assert_eq!(
            workbench_credentials(&other, Some(WB_FILE), Some(WB_CFG), "workbench"),
            None
        );
    }

    #[test]
    fn test_host_match_ignores_scheme_case_and_trailing_slash() {
        let cfg = "[workbench]\nhost = HTTPS://ADB-1.azuredatabricks.net/\ntoken = t\n";
        assert!(workbench_credentials(LINE, Some(WB_FILE), Some(cfg), "workbench").is_some());
    }

    #[test]
    fn test_existing_auth_is_left_alone() {
        for extra in [
            ";AuthMech=3",
            ";UID=token;PWD=dapi-x",
            ";Auth_AccessToken=x",
        ] {
            let s = format!("{LINE}{extra}");
            assert_eq!(
                workbench_credentials(&s, Some(WB_FILE), Some(WB_CFG), "workbench"),
                None,
                "{extra}"
            );
        }
    }

    #[test]
    fn test_proxy_settings_do_not_count_as_credentials_or_host() {
        let proxied = format!("{LINE};ProxyHost=proxy;ProxyUID=pu;ProxyPWD=pp;UseProxy=1");
        assert!(
            workbench_credentials(&proxied, Some(WB_FILE), Some(WB_CFG), "workbench").is_some()
        );

        let elsewhere =
            "Driver=Databricks;ProxyHost=adb-1.azuredatabricks.net;Host=evil.example;HTTPPath=/p";
        assert_eq!(
            workbench_credentials(elsewhere, Some(WB_FILE), Some(WB_CFG), "workbench"),
            None
        );
    }

    #[test]
    fn test_ambiguous_destination_gets_no_token() {
        let braced =
            "Driver=Databricks;HTTPPath={/x;Host=adb-1.azuredatabricks.net};Host=evil.example";
        let repeated = format!("{LINE};Host=evil.example");
        for s in [braced.to_string(), repeated] {
            assert_eq!(
                workbench_credentials(&s, Some(WB_FILE), Some(WB_CFG), "workbench"),
                None,
                "{s}"
            );
        }
    }

    #[test]
    fn test_any_chosen_auth_method_is_left_alone() {
        for extra in [
            ";Auth_Flow=1;Auth_Client_ID=c;Auth_Client_Secret=s",
            ";Auth_RefreshToken=r",
            ";UID=;UID=token",
        ] {
            let s = format!("{LINE}{extra}");
            assert_eq!(
                workbench_credentials(&s, Some(WB_FILE), Some(WB_CFG), "workbench"),
                None,
                "{extra}"
            );
        }
    }

    #[test]
    fn test_requires_workbench_config_path() {
        assert_eq!(
            workbench_credentials(
                LINE,
                Some("/home/u/.databrickscfg"),
                Some(WB_CFG),
                "workbench"
            ),
            None
        );
        assert_eq!(
            workbench_credentials(LINE, None, Some(WB_CFG), "workbench"),
            None
        );
    }

    #[test]
    fn test_missing_or_empty_token_is_none() {
        assert_eq!(
            workbench_credentials(LINE, Some(WB_FILE), None, "workbench"),
            None
        );
        let cfg = "[workbench]\nhost = https://adb-1.azuredatabricks.net\ntoken = \n";
        assert_eq!(
            workbench_credentials(LINE, Some(WB_FILE), Some(cfg), "workbench"),
            None
        );
    }

    #[test]
    fn test_read_profile_picks_named_section() {
        let cfg = "[other]\nhost = https://x\ntoken = a\n\n[dev]\nhost = https://y\ntoken = b\n";
        assert_eq!(
            read_profile(cfg, "dev"),
            Some(("https://y".into(), "b".into()))
        );
        assert_eq!(read_profile(cfg, "missing"), None);
    }

    #[test]
    fn test_pro_driver_path_dispatches_to_databricks() {
        let driver = crate::reader::connection::extract_odbc_value(LINE, "driver");
        let entry = crate::reader::registry::detect(None, driver.as_deref()).unwrap();
        assert_eq!(entry.scheme, "databricks");
        assert!(entry.odbc_credential_provider.is_some());
    }
}
