//! Facet types for ggsql visualization specifications
//!
//! This module defines faceting configuration for small multiples.

pub mod panels;
mod resolve;
mod types;

pub use panels::{
    distinct_levels, element_to_key, is_binned, level_keys, order_levels, ordered_levels,
    panel_keys, rows_in_panel, FacetLevel, LevelKey, PanelKey,
};
pub use resolve::{resolve_properties, FacetDataContext};
pub(crate) use types::validate_layout;
pub use types::{Facet, FacetLayout};
