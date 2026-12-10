//! `TABULATE FACET` resolution: validates the clause's `SETTING` parameters
//! against `TABLE_FACET_PARAMS`, applies defaults, and marks the facet
//! resolved. Unlike plot facet resolution, no data context is involved —
//! group extraction happens during table execution.

use crate::params::{DefaultParamValue, ParamConstraint, ParamDefinition};
use crate::plot::facet::Facet;
use crate::plot::ParameterValue;

/// `SETTING` parameters a `TABULATE FACET` accepts.
const TABLE_FACET_PARAMS: &[ParamDefinition] = &[
    ParamDefinition {
        // Where group labels go: a stub column on the left, or interleaved
        // rows above each group.
        name: "place",
        default: DefaultParamValue::String("left"),
        constraint: ParamConstraint::string_option(&["left", "top"]),
    },
    ParamDefinition {
        // Where rows with null facet values go: a group sorted first or
        // last, or dropped from the table.
        name: "missing",
        default: DefaultParamValue::String("last"),
        constraint: ParamConstraint::string_option(&["first", "last", "drop"]),
    },
    ParamDefinition {
        // Joins nested group labels into one, e.g. 'north - q1'. Unset
        // keeps one label row/column per nesting level.
        name: "separator",
        default: DefaultParamValue::Null,
        constraint: ParamConstraint::string(),
    },
];

/// Validate a table facet's settings: no unknown keys, every present value
/// within its constraint. Passes `None` straight through.
pub(crate) fn validate_settings(facet: &Option<Facet>) -> Result<(), String> {
    if let Some(facet) = facet {
        crate::params::validate_parameters(&facet.properties, TABLE_FACET_PARAMS, "FACET setting")?;
    }
    Ok(())
}

/// Validate a table facet's settings, apply defaults, and return the
/// resolved facet. Passes `None` straight through.
pub(crate) fn resolve_settings(facet: &Option<Facet>) -> Result<Option<Facet>, String> {
    let Some(facet) = facet else {
        return Ok(None);
    };

    let mut resolved = facet.clone();
    resolved.properties =
        crate::params::resolve_parameters(&facet.properties, TABLE_FACET_PARAMS, "FACET setting")?;
    resolved.resolved = true;
    Ok(Some(resolved))
}

/// Whether a resolved table facet weaves its group labels in as interleaved
/// rows (`place => 'top'`) rather than group stub columns (`place =>
/// 'left'`, the default).
pub(crate) fn groups_are_woven(facet: &Facet) -> bool {
    // Unresolved facet: 'left' is the default
    ParameterValue::is_str(facet.properties.get("place"), "top")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plot::facet::FacetLayout;
    use crate::plot::Parameters;

    fn table_facet(settings: Parameters) -> Facet {
        Facet {
            layout: FacetLayout::Wrap {
                variables: vec!["region".to_string()],
            },
            properties: settings,
            resolved: false,
        }
    }

    #[test]
    fn resolve_settings_materializes_default_settings() {
        let facet = table_facet(Parameters::new());

        let resolved = resolve_settings(&Some(facet)).unwrap().unwrap();

        assert_eq!(resolved.properties.get("place"), Some(&"left".into()));
        assert_eq!(resolved.properties.get("missing"), Some(&"last".into()));
        assert!(resolved.resolved);
    }

    #[test]
    fn resolve_settings_passes_none_through() {
        assert_eq!(resolve_settings(&None).unwrap(), None);
    }

    #[test]
    fn validate_settings_rejects_an_invalid_place_value() {
        let settings = crate::params! { "place" => "bottom" };
        assert!(validate_settings(&Some(table_facet(settings))).is_err());
    }

    #[test]
    fn validate_settings_rejects_an_unknown_setting() {
        let settings = crate::params! { "bogus" => 1.0 };
        assert!(validate_settings(&Some(table_facet(settings))).is_err());
    }

    #[test]
    fn validate_settings_accepts_none_and_defaults() {
        assert!(validate_settings(&None).is_ok());
        assert!(validate_settings(&Some(table_facet(Parameters::new()))).is_ok());
    }

    #[test]
    fn groups_are_woven_only_when_place_is_top() {
        let settings = crate::params! { "place" => "top" };
        let woven = resolve_settings(&Some(table_facet(settings)))
            .unwrap()
            .unwrap();
        assert!(groups_are_woven(&woven));

        let left = resolve_settings(&Some(table_facet(Parameters::new())))
            .unwrap()
            .unwrap();
        assert!(!groups_are_woven(&left));
    }

    #[test]
    fn groups_are_woven_defaults_to_left_before_resolution() {
        assert!(!groups_are_woven(&table_facet(Parameters::new())));
    }
}
