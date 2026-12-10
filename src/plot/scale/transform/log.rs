//! Log transform implementation (parameterized by base)
//!
//! This module provides a unified logarithm transform that supports any base.
//! Common bases (10, 2, e) have named constructors for convenience.

use super::{TransformKind, TransformTrait, ZygosMath};
use crate::plot::scale::breaks::{extent_minor_breaks, log_minor_breaks, log_pretty_breaks};

/// Log transform - logarithm with configurable base
///
/// Domain: (0, +∞) - positive values only
///
/// The base determines which `TransformKind` is returned:
/// - Base 10 → `TransformKind::Log10`
/// - Base 2 → `TransformKind::Log2`
/// - Base e → `TransformKind::Log`
#[derive(Debug, Clone, Copy)]
pub struct Log {
    base: f64,
}

impl Log {
    /// Create a log transform with the given base
    pub fn new(base: f64) -> Self {
        assert!(
            base > 0.0 && base != 1.0,
            "Log base must be positive and not 1"
        );
        Self { base }
    }

    /// Create a base-10 logarithm transform
    pub fn base10() -> Self {
        Self { base: 10.0 }
    }

    /// Create a base-2 logarithm transform
    pub fn base2() -> Self {
        Self { base: 2.0 }
    }

    /// Create a natural logarithm transform (base e)
    pub fn natural() -> Self {
        Self {
            base: std::f64::consts::E,
        }
    }

    /// Get the base of this logarithm
    pub fn base(&self) -> f64 {
        self.base
    }

    /// Check if this is a base-10 log (within floating point tolerance)
    fn is_base10(&self) -> bool {
        (self.base - 10.0).abs() < 1e-10
    }

    /// Check if this is a base-2 log (within floating point tolerance)
    fn is_base2(&self) -> bool {
        (self.base - 2.0).abs() < 1e-10
    }

    /// zygos's log for this base: its own member for bases 10, 2 and e, and the
    /// natural log divided by `ln(base)` for any other.
    fn math(&self) -> ZygosMath {
        match self.transform_kind() {
            TransformKind::Log if (self.base - std::f64::consts::E).abs() >= 1e-10 => {
                ZygosMath::with_scale(TransformKind::Log, self.base.ln())
            }
            kind => ZygosMath::of(kind),
        }
    }
}

impl TransformTrait for Log {
    fn transform_kind(&self) -> TransformKind {
        if self.is_base10() {
            TransformKind::Log10
        } else if self.is_base2() {
            TransformKind::Log2
        } else {
            // Natural log and any other base map to Log
            TransformKind::Log
        }
    }

    fn name(&self) -> &'static str {
        if self.is_base10() {
            "log"
        } else if self.is_base2() {
            "log2"
        } else {
            "ln"
        }
    }

    fn allowed_domain(&self) -> (f64, f64) {
        // Strictly positive, not zygos's `(0, +∞)` bound: scale resolution clips
        // an out-of-domain limit to this minimum, and zero has no logarithm.
        (f64::MIN_POSITIVE, f64::INFINITY)
    }

    fn calculate_breaks(&self, min: f64, max: f64, n: usize, _pretty: bool) -> Vec<f64> {
        let breaks = log_pretty_breaks(min, max, n, self.base);
        // A narrow domain can hold one or none of the 1-2-5 stops (54–100 fits
        // only 100; 56–97 fits nothing at all) — augment with the whole-number
        // multiples between powers, the same stops minor breaks use, so a
        // sub-decade axis keeps real ticks. Base 2 has no integer multiple
        // between its powers (its minor stop is the geometric midpoint, which
        // labels poorly as a major), so it keeps the sparse pretty set.
        if breaks.len() >= 2 || self.is_base2() {
            return breaks;
        }
        let mut all = log_minor_breaks(min, max, self.base);
        all.extend(breaks);
        all.sort_by(f64::total_cmp);
        all.dedup_by(|a, b| (*a - *b).abs() < (*b).abs() * 1e-9);
        all
    }

    fn calculate_minor_breaks(
        &self,
        major_breaks: &[f64],
        n: usize,
        range: Option<(f64, f64)>,
    ) -> Vec<f64> {
        extent_minor_breaks(major_breaks, n, range, |min, max| {
            log_minor_breaks(min, max, self.base)
        })
    }

    fn default_minor_break_count(&self) -> usize {
        // The whole-number multiples between powers fix the density (2-9 for
        // base 10); any non-zero count asks for them.
        8
    }

    fn transform(&self, value: f64) -> f64 {
        self.math().forward(value)
    }

    fn inverse(&self, value: f64) -> f64 {
        self.math().inverse(value)
    }

    fn expand_range(&self, min: f64, max: f64, mult: (f64, f64), add: (f64, f64)) -> (f64, f64) {
        self.math().expand_range(min, max, mult, add)
    }
}

impl std::fmt::Display for Log {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::E;

    // ==================== Consolidated Transform Tests ====================

    /// Test data for all log bases
    fn get_transforms() -> Vec<(Log, TransformKind, &'static str)> {
        vec![
            (Log::base10(), TransformKind::Log10, "log"),
            (Log::base2(), TransformKind::Log2, "log2"),
            (Log::natural(), TransformKind::Log, "ln"),
        ]
    }

    #[test]
    fn test_all_bases_domain() {
        for (t, _, name) in get_transforms() {
            let (min, max) = t.allowed_domain();
            assert!(min > 0.0, "{}: domain min should be > 0", name);
            assert!(max.is_infinite(), "{}: domain max should be infinite", name);
        }
    }

    #[test]
    fn test_all_bases_kind_and_name() {
        for (t, expected_kind, expected_name) in get_transforms() {
            assert_eq!(
                t.transform_kind(),
                expected_kind,
                "Kind mismatch for {}",
                expected_name
            );
            assert_eq!(t.name(), expected_name);
        }
    }

    #[test]
    fn test_all_bases_breaks_delegate_to_zygos() {
        // Break placement is zygos's contract and tested there; ggsql only
        // owns the delegation, including that `pretty` has no powers-only
        // alternative for log scales.
        for (t, _, _) in get_transforms() {
            let pretty = t.calculate_breaks(1.0, 100.0, 5, true);
            assert!(!pretty.is_empty(), "{}: no breaks", t.name());
            assert_eq!(
                t.calculate_breaks(1.0, 100.0, 5, false),
                pretty,
                "{}: pretty flag should be ignored",
                t.name()
            );
        }
    }

    #[test]
    fn test_narrow_domain_falls_back_to_integer_multiples() {
        // A sub-decade domain can hold no 1-2-5 stop: 56–97 admits 70 alone,
        // and 7 is not a stop. The axis must not come back empty.
        let breaks = Log::base10().calculate_breaks(56.0, 97.0, 5, true);
        assert_eq!(breaks, vec![60.0, 70.0, 80.0, 90.0]);

        // One stop in range is still too few — augment it too.
        let breaks = Log::base10().calculate_breaks(54.0, 101.0, 5, true);
        assert_eq!(breaks, vec![60.0, 70.0, 80.0, 90.0, 100.0]);

        // A domain with a healthy 1-2-5 set is untouched.
        let breaks = Log::base10().calculate_breaks(8.0, 300.0, 5, true);
        assert_eq!(breaks, vec![10.0, 20.0, 50.0, 100.0, 200.0]);

        // Base 2: the dense stops are its powers (no integer fits between).
        let breaks = Log::base2().calculate_breaks(3.0, 7.0, 5, true);
        assert_eq!(breaks, vec![4.0]);
    }

    #[test]
    fn test_all_bases_display() {
        assert_eq!(format!("{}", Log::base10()), "log");
        assert_eq!(format!("{}", Log::base2()), "log2");
        assert_eq!(format!("{}", Log::natural()), "ln");
    }

    // ==================== General Tests ====================

    #[test]
    fn test_base_accessor() {
        assert!((Log::base10().base() - 10.0).abs() < 1e-10);
        assert!((Log::base2().base() - 2.0).abs() < 1e-10);
        assert!((Log::natural().base() - E).abs() < 1e-10);
    }

    #[test]
    fn test_custom_base() {
        let t = Log::new(5.0);
        // 5^2 = 25, so log_5(25) = 2
        assert!((t.transform(25.0) - 2.0).abs() < 1e-10);
        assert!((t.inverse(2.0) - 25.0).abs() < 1e-10);
        // Custom base maps to TransformKind::Log
        assert_eq!(t.transform_kind(), TransformKind::Log);
        assert_eq!(t.name(), "ln");
    }

    #[test]
    fn test_invalid_bases() {
        // Test all invalid base cases in one test
        let invalid_bases = [(0.0, "zero"), (1.0, "one"), (-2.0, "negative")];
        for (base, desc) in invalid_bases {
            let result = std::panic::catch_unwind(|| Log::new(base));
            assert!(
                result.is_err(),
                "Log::new({}) should panic for {} base",
                base,
                desc
            );
        }
    }

    // ==================== Minor Breaks Tests ====================

    #[test]
    fn test_default_minor_break_count() {
        // All log transforms should have the same default
        for (t, _, name) in get_transforms() {
            assert_eq!(
                t.default_minor_break_count(),
                8,
                "{} should have default minor count of 8",
                name
            );
        }
    }
}
