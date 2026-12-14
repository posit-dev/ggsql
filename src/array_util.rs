//! Typed array access helpers for Arrow arrays.
//!
//! Replaces the polars pattern of `series.f64()`, `series.str()`, etc.
//! with arrow downcasting via `as_f64(array)`, `as_str(array)`, etc.

use arrow::array::{
    Array, ArrayRef, BooleanArray, Date32Array, Date64Array, Float32Array, Float64Array,
    Int16Array, Int32Array, Int64Array, Int8Array, LargeStringArray, StringArray,
    Time64NanosecondArray, TimestampMicrosecondArray, UInt16Array, UInt32Array, UInt64Array,
    UInt8Array,
};
use arrow::compute;
use arrow::datatypes::DataType;
use std::sync::Arc;

use crate::{GgsqlError, Result};

// ============================================================================
// Type classification
// ============================================================================

/// The kind of data an Arrow [`DataType`] holds: a factual classification,
/// free of any consumer's policy.
///
/// Every consumer maps [`DataKind`] to its own verdict rather than matching
/// on [`DataType`] directly, so the dtype lists can't drift between sites.
/// The policy enums built on top of this, one per layer:
///
/// | Enum | Layer | Location |
/// | --- | --- | --- |
/// | `TypeFamily` | coercion lattice | `plot/scale/scale_type/mod.rs` |
/// | `ScaleTypeKind` | rendering behaviour | `plot/scale/scale_type/mod.rs` |
/// | `CastTargetType` | SQL cast targets | `plot/types.rs` |
/// | `ArrayElementType` | typed literals | `params.rs` |
/// | `ValueKind` | SUMMARISE compute units | `execute/table/summary.rs` |
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataKind {
    /// `Boolean`
    Boolean,
    /// `Int8`–`Int64`, `UInt8`–`UInt64`
    Integer,
    /// `Float16`, `Float32`, `Float64`
    Float,
    /// `Date32`, `Date64`
    Date,
    /// `Timestamp` (any unit or timezone)
    Timestamp,
    /// `Time32`, `Time64`
    Time,
    /// `Utf8`, `LargeUtf8`, `Utf8View`
    String,
    /// Anything else (`Dictionary`, `Decimal`, nested types, …)
    Other,
}

impl DataKind {
    /// Classify an Arrow data type.
    pub fn of(dtype: &DataType) -> Self {
        match dtype {
            DataType::Boolean => Self::Boolean,
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64 => Self::Integer,
            DataType::Float16 | DataType::Float32 | DataType::Float64 => Self::Float,
            DataType::Date32 | DataType::Date64 => Self::Date,
            DataType::Timestamp(_, _) => Self::Timestamp,
            DataType::Time32(_) | DataType::Time64(_) => Self::Time,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Self::String,
            _ => Self::Other,
        }
    }

    /// Integers and floats. Excludes [`Boolean`](Self::Boolean): consumers
    /// disagree on whether booleans are numeric (the coercion lattice says
    /// yes, SUMMARISE says no), so each opts in explicitly.
    pub fn is_numeric(self) -> bool {
        matches!(self, Self::Integer | Self::Float)
    }

    /// Dates, timestamps and times.
    pub fn is_temporal(self) -> bool {
        matches!(self, Self::Date | Self::Timestamp | Self::Time)
    }

    /// The schema-extraction definition of discrete: strings and booleans.
    /// Scale inference's broader discrete catch-all stays policy and lives
    /// with the scales. `Dictionary` is [`Other`](Self::Other) here;
    /// `execute/schema.rs` keeps its explicit dictionary check on top.
    pub fn is_discrete(self) -> bool {
        matches!(self, Self::String | Self::Boolean)
    }
}

// ============================================================================
// Temporal unit constants
// ============================================================================

/// Milliseconds in one day (the `Date64` epoch unit).
pub const MILLIS_PER_DAY: f64 = 86_400_000.0;
/// Microseconds in one day (the `Date32` epoch unit, in µs).
pub const MICROS_PER_DAY: f64 = 86_400_000_000.0;
/// Microseconds in one second.
pub const MICROS_PER_SECOND: f64 = 1e6;
/// Microseconds in one millisecond.
pub const MICROS_PER_MILLISECOND: f64 = 1e3;
/// Microseconds in one nanosecond.
pub const MICROS_PER_NANOSECOND: f64 = 1e-3;
/// Nanoseconds in one millisecond.
pub const NANOS_PER_MILLISECOND: f64 = 1e6;
/// Nanoseconds in one second.
pub const NANOS_PER_SECOND: f64 = 1e9;
/// Nanoseconds in one minute.
pub const NANOS_PER_MINUTE: f64 = 6e10;
/// Nanoseconds in one hour (the `Time64` epoch unit is nanoseconds since
/// midnight).
pub const NANOS_PER_HOUR: f64 = 3.6e12;

// ============================================================================
// Downcast helpers
// ============================================================================

macro_rules! downcast_fn {
    ($fn_name:ident, $arrow_type:ty, $type_name:expr) => {
        pub fn $fn_name(array: &ArrayRef) -> Result<&$arrow_type> {
            array.as_any().downcast_ref::<$arrow_type>().ok_or_else(|| {
                GgsqlError::InternalError(format!(
                    "Expected {} array, got {:?}",
                    $type_name,
                    array.data_type()
                ))
            })
        }
    };
}

downcast_fn!(as_f64, Float64Array, "Float64");
downcast_fn!(as_f32, Float32Array, "Float32");
downcast_fn!(as_i64, Int64Array, "Int64");
downcast_fn!(as_i32, Int32Array, "Int32");
downcast_fn!(as_i16, Int16Array, "Int16");
downcast_fn!(as_i8, Int8Array, "Int8");
downcast_fn!(as_u64, UInt64Array, "UInt64");
downcast_fn!(as_u32, UInt32Array, "UInt32");
downcast_fn!(as_u16, UInt16Array, "UInt16");
downcast_fn!(as_u8, UInt8Array, "UInt8");
downcast_fn!(as_str, StringArray, "String");
downcast_fn!(as_bool, BooleanArray, "Boolean");
downcast_fn!(as_date32, Date32Array, "Date32");
downcast_fn!(as_date64, Date64Array, "Date64");
downcast_fn!(
    as_timestamp_us,
    TimestampMicrosecondArray,
    "Timestamp(Microsecond)"
);
downcast_fn!(as_time64_ns, Time64NanosecondArray, "Time64(Nanosecond)");

// ============================================================================
// Cast helper
// ============================================================================

/// Cast an array to a different data type.
///
/// Arrow's `compute::cast` can't cast directly between temporal types (dates,
/// timestamps, times) and floating-point types — it only allows going via the
/// integer backing representation. This wrapper bridges the gap so callers can
/// treat temporal columns as numeric without special-casing every site. The
/// bridged value is the raw backing integer (days for `Date32`, milliseconds
/// for `Date64`, and so on), so callers mixing temporal types on one axis must
/// still reconcile units themselves.
pub fn cast_array(array: &ArrayRef, to: &DataType) -> Result<ArrayRef> {
    let from = array.data_type();
    let do_cast = |arr: &ArrayRef, dt: &DataType| -> Result<ArrayRef> {
        compute::cast(arr, dt)
            .map_err(|e| GgsqlError::InternalError(format!("Failed to cast to {:?}: {}", dt, e)))
    };

    let bridge = match (from, to) {
        // Temporal → floating: go via the integer backing type.
        (DataType::Date32 | DataType::Time32(_), DataType::Float32 | DataType::Float64) => {
            Some(DataType::Int32)
        }
        (
            DataType::Date64 | DataType::Timestamp(_, _) | DataType::Time64(_),
            DataType::Float32 | DataType::Float64,
        ) => Some(DataType::Int64),
        // Floating → temporal: same bridge in reverse.
        (DataType::Float32 | DataType::Float64, DataType::Date32 | DataType::Time32(_)) => {
            Some(DataType::Int32)
        }
        (
            DataType::Float32 | DataType::Float64,
            DataType::Date64 | DataType::Timestamp(_, _) | DataType::Time64(_),
        ) => Some(DataType::Int64),
        _ => None,
    };

    match bridge {
        Some(mid) => {
            let intermediate = do_cast(array, &mid)?;
            do_cast(&intermediate, to)
        }
        None => do_cast(array, to),
    }
}

// ============================================================================
// Array construction helpers
// ============================================================================

/// Create a Float64 array from optional values.
pub fn new_f64_array(values: Vec<Option<f64>>) -> ArrayRef {
    Arc::new(Float64Array::from(values))
}

/// Create a Float64 array from non-null values.
pub fn new_f64_array_non_null(values: Vec<f64>) -> ArrayRef {
    Arc::new(Float64Array::from(values))
}

/// Create an Int32 array from optional values.
pub fn new_i32_array(values: Vec<Option<i32>>) -> ArrayRef {
    Arc::new(Int32Array::from(values))
}

/// Create an Int64 array from optional values.
pub fn new_i64_array(values: Vec<Option<i64>>) -> ArrayRef {
    Arc::new(Int64Array::from(values))
}

/// Create a String array from optional values.
pub fn new_str_array(values: Vec<Option<&str>>) -> ArrayRef {
    Arc::new(StringArray::from(values))
}

/// Create a String array from owned strings.
pub fn new_string_array(values: Vec<String>) -> ArrayRef {
    let refs: Vec<&str> = values.iter().map(|s| s.as_str()).collect();
    Arc::new(StringArray::from(refs))
}

/// Create a Boolean array from optional values.
pub fn new_bool_array(values: Vec<Option<bool>>) -> ArrayRef {
    Arc::new(BooleanArray::from(values))
}

/// Create a constant Float64 array (all same value).
pub fn new_constant_f64(value: f64, len: usize) -> ArrayRef {
    Arc::new(Float64Array::from(vec![value; len]))
}

/// Create a constant String array (all same value).
pub fn new_constant_str(value: &str, len: usize) -> ArrayRef {
    Arc::new(StringArray::from(vec![value; len]))
}

/// Create a constant Boolean array (all same value).
pub fn new_constant_bool(value: bool, len: usize) -> ArrayRef {
    Arc::new(BooleanArray::from(vec![value; len]))
}

// ============================================================================
// Null handling
// ============================================================================

/// Replace null values in a Float64 array with a fill value.
pub fn fill_null_f64(array: &Float64Array, fill: f64) -> Float64Array {
    let mut builder = arrow::array::Float64Builder::with_capacity(array.len());
    for v in array.iter() {
        builder.append_value(v.unwrap_or(fill));
    }
    builder.finish()
}

// ============================================================================
// Value extraction helpers
// ============================================================================

/// Get the display text of the value at an index, for any array type; `None`
/// for a null cell.
pub fn value_to_display(array: &ArrayRef, idx: usize) -> Option<String> {
    if array.is_null(idx) {
        return None;
    }
    Some(match array.data_type() {
        DataType::Int8 => as_i8(array).unwrap().value(idx).to_string(),
        DataType::Int16 => as_i16(array).unwrap().value(idx).to_string(),
        DataType::Int32 => as_i32(array).unwrap().value(idx).to_string(),
        DataType::Int64 => as_i64(array).unwrap().value(idx).to_string(),
        DataType::UInt8 => as_u8(array).unwrap().value(idx).to_string(),
        DataType::UInt16 => as_u16(array).unwrap().value(idx).to_string(),
        DataType::UInt32 => as_u32(array).unwrap().value(idx).to_string(),
        DataType::UInt64 => as_u64(array).unwrap().value(idx).to_string(),
        DataType::Float32 => as_f32(array).unwrap().value(idx).to_string(),
        DataType::Float64 => as_f64(array).unwrap().value(idx).to_string(),
        DataType::Utf8 => as_str(array).unwrap().value(idx).to_string(),
        DataType::LargeUtf8 => array
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .unwrap()
            .value(idx)
            .to_string(),
        DataType::Boolean => as_bool(array).unwrap().value(idx).to_string(),
        // Arrow here reads only fixed offsets as zones, not names such as
        // `UTC`. The stored value is an instant, so retagging the cell as
        // `+00:00` writes the same moment, in UTC.
        DataType::Timestamp(unit, Some(_)) => arrow::compute::cast(
            &array.slice(idx, 1),
            &DataType::Timestamp(*unit, Some("+00:00".into())),
        )
        .ok()
        .and_then(|cell| formatted(&cell, 0))
        .unwrap_or_else(|| format!("{:?}", array.data_type())),
        _ => formatted(array, idx).unwrap_or_else(|| format!("{:?}", array.data_type())),
    })
}

/// Arrow's own display text for the value at `idx`.
fn formatted(array: &ArrayRef, idx: usize) -> Option<String> {
    arrow::util::display::ArrayFormatter::try_new(array.as_ref(), &Default::default())
        .ok()
        .map(|f| f.value(idx).to_string())
}

/// Get a string representation of a value at an index, for any array type.
/// Nulls render as the literal "null".
pub fn value_to_string(array: &ArrayRef, idx: usize) -> String {
    value_to_display(array, idx).unwrap_or_else(|| "null".to_string())
}

/// Map every row of an array to a value.
pub fn map_column<T>(array: &ArrayRef, f: impl Fn(usize) -> T) -> Vec<T> {
    (0..array.len()).map(f).collect()
}

/// Get a string representation of every value in an array.
pub fn column_to_strings(array: &ArrayRef) -> Vec<String> {
    map_column(array, |idx| value_to_string(array, idx))
}

/// Read an array as identity text: cast non-text columns to Utf8 with arrow's
/// cast kernel and substitute `null_as` for null cells. Callers differ only in
/// what a null should become: the empty string (raw labels, facet level
/// identity) or the sentinel category a scale's domain knows about.
///
/// Not display text — the cast kernel renders floats differently than
/// [`value_to_display`] (`"3.0"` vs `"3"`), so user-visible text goes through
/// [`column_to_strings`] instead.
pub fn cast_to_strings(array: &ArrayRef, null_as: &str) -> Result<Vec<String>> {
    let casted;
    let str_array: &StringArray = if matches!(array.data_type(), DataType::Utf8) {
        as_str(array)?
    } else {
        casted = cast_array(array, &DataType::Utf8)?;
        as_str(&casted)?
    };
    Ok(map_column(array, |i| {
        if str_array.is_null(i) {
            null_as.to_string()
        } else {
            str_array.value(i).to_string()
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_timestamps_with_a_time_zone_are_written_in_utc() {
        let arr: ArrayRef = Arc::new(
            arrow::array::TimestampMicrosecondArray::from(vec![Some(1_704_164_645_000_000), None])
                .with_timezone("UTC"),
        );
        assert_eq!(value_to_string(&arr, 0), "2024-01-02T03:04:05Z");
        assert_eq!(value_to_display(&arr, 1), None);
        let dates: ArrayRef = Arc::new(arrow::array::Date32Array::from(vec![19723]));
        assert_eq!(value_to_string(&dates, 0), "2024-01-01");
    }

    #[test]
    fn test_downcast_f64() {
        let arr: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0]));
        let f64_arr = as_f64(&arr).unwrap();
        assert_eq!(f64_arr.value(0), 1.0);
        assert_eq!(f64_arr.value(2), 3.0);
    }

    #[test]
    fn test_downcast_wrong_type() {
        let arr: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        assert!(as_f64(&arr).is_err());
    }

    #[test]
    fn test_cast_array() {
        let arr: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        let casted = cast_array(&arr, &DataType::Float64).unwrap();
        let f64_arr = as_f64(&casted).unwrap();
        assert_eq!(f64_arr.value(0), 1.0);
    }

    #[test]
    fn test_cast_date32_to_float64() {
        // Arrow can't cast Date32 → Float64 directly; cast_array bridges via Int32.
        let arr: ArrayRef = Arc::new(Date32Array::from(vec![19723, 19875]));
        let casted = cast_array(&arr, &DataType::Float64).unwrap();
        let f64_arr = as_f64(&casted).unwrap();
        assert_eq!(f64_arr.value(0), 19723.0);
        assert_eq!(f64_arr.value(1), 19875.0);
    }

    #[test]
    fn test_cast_float64_to_date32() {
        // Reverse: Float64 → Date32 also needs to bridge via Int32.
        let arr: ArrayRef = Arc::new(Float64Array::from(vec![19723.0, 19875.0]));
        let casted = cast_array(&arr, &DataType::Date32).unwrap();
        assert_eq!(casted.data_type(), &DataType::Date32);
    }

    #[test]
    fn test_cast_timestamp_to_float64() {
        use arrow::datatypes::TimeUnit;
        let arr: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![
            1_000_000_i64,
            2_000_000,
        ]));
        let casted = cast_array(&arr, &DataType::Float64).unwrap();
        let f64_arr = as_f64(&casted).unwrap();
        assert_eq!(f64_arr.value(0), 1_000_000.0);
        // Make sure the reverse also works with a concrete unit/tz.
        let back = cast_array(&casted, &DataType::Timestamp(TimeUnit::Microsecond, None)).unwrap();
        assert!(matches!(back.data_type(), DataType::Timestamp(_, _)));
    }

    #[test]
    fn test_cast_date64_to_float64() {
        // Date64 bridges via its Int64 backing (milliseconds since epoch).
        let arr: ArrayRef = Arc::new(Date64Array::from(vec![1_704_067_200_000]));
        let casted = cast_array(&arr, &DataType::Float64).unwrap();
        let f64_arr = as_f64(&casted).unwrap();
        assert_eq!(f64_arr.value(0), 1_704_067_200_000.0);
        let back = cast_array(&casted, &DataType::Date64).unwrap();
        assert_eq!(back.data_type(), &DataType::Date64);
    }

    #[test]
    fn test_cast_time32_to_float64() {
        // Time32 bridges via its Int32 backing.
        use arrow::array::Time32SecondArray;
        use arrow::datatypes::TimeUnit;
        let arr: ArrayRef = Arc::new(Time32SecondArray::from(vec![3600, 86399]));
        let casted = cast_array(&arr, &DataType::Float64).unwrap();
        let f64_arr = as_f64(&casted).unwrap();
        assert_eq!(f64_arr.value(0), 3600.0);
        let back = cast_array(&casted, &DataType::Time32(TimeUnit::Second)).unwrap();
        assert_eq!(back.data_type(), &DataType::Time32(TimeUnit::Second));
    }

    #[test]
    fn test_fill_null_f64() {
        let arr = Float64Array::from(vec![Some(1.0), None, Some(3.0)]);
        let filled = fill_null_f64(&arr, 0.0);
        assert_eq!(filled.value(0), 1.0);
        assert_eq!(filled.value(1), 0.0);
        assert_eq!(filled.value(2), 3.0);
        assert!(!filled.is_null(1));
    }

    #[test]
    fn test_new_constant_f64() {
        let arr = new_constant_f64(42.0, 3);
        let f64_arr = as_f64(&arr).unwrap();
        assert_eq!(f64_arr.len(), 3);
        assert_eq!(f64_arr.value(0), 42.0);
        assert_eq!(f64_arr.value(2), 42.0);
    }

    #[test]
    fn test_data_kind_classification() {
        use arrow::datatypes::TimeUnit;
        let cases: &[(DataType, DataKind)] = &[
            (DataType::Boolean, DataKind::Boolean),
            (DataType::Int8, DataKind::Integer),
            (DataType::Int16, DataKind::Integer),
            (DataType::Int32, DataKind::Integer),
            (DataType::Int64, DataKind::Integer),
            (DataType::UInt8, DataKind::Integer),
            (DataType::UInt16, DataKind::Integer),
            (DataType::UInt32, DataKind::Integer),
            (DataType::UInt64, DataKind::Integer),
            (DataType::Float32, DataKind::Float),
            (DataType::Float64, DataKind::Float),
            (DataType::Date32, DataKind::Date),
            (DataType::Date64, DataKind::Date),
            (
                DataType::Timestamp(TimeUnit::Microsecond, None),
                DataKind::Timestamp,
            ),
            (
                DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
                DataKind::Timestamp,
            ),
            (DataType::Time32(TimeUnit::Second), DataKind::Time),
            (DataType::Time64(TimeUnit::Nanosecond), DataKind::Time),
            (DataType::Utf8, DataKind::String),
            (DataType::LargeUtf8, DataKind::String),
            (
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                DataKind::Other,
            ),
        ];
        for (dtype, kind) in cases {
            assert_eq!(&DataKind::of(dtype), kind, "{dtype:?}");
        }
    }

    #[test]
    fn test_data_kind_predicates() {
        use arrow::datatypes::TimeUnit;
        // Booleans are not numeric; consumers opt in explicitly.
        assert!(!DataKind::Boolean.is_numeric());
        assert!(DataKind::Integer.is_numeric());
        assert!(DataKind::Float.is_numeric());
        // Date64, Time32 and Time64 classify as temporal everywhere.
        assert!(DataKind::Date.is_temporal());
        assert!(DataKind::Timestamp.is_temporal());
        assert!(DataKind::Time.is_temporal());
        assert!(!DataKind::of(&DataType::Utf8).is_temporal());
        // Discrete = strings and booleans.
        assert!(DataKind::String.is_discrete());
        assert!(DataKind::Boolean.is_discrete());
        assert!(DataKind::of(&DataType::LargeUtf8).is_discrete());
        assert!(!DataKind::of(&DataType::Float64).is_discrete());
        assert!(!DataKind::of(&DataType::Time32(TimeUnit::Second)).is_discrete());
    }

    #[test]
    fn test_value_to_string() {
        let arr: ArrayRef = Arc::new(StringArray::from(vec!["hello", "world"]));
        assert_eq!(value_to_string(&arr, 0), "hello");

        let arr: ArrayRef = Arc::new(Float64Array::from(vec![3.24]));
        assert_eq!(value_to_string(&arr, 0), "3.24");

        let arr: ArrayRef = Arc::new(Date32Array::from(vec![19737]));
        assert_eq!(value_to_string(&arr, 0), "2024-01-15");
    }
}
