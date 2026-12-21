/// A span within a query string (0-based, half-open). A point location is a
/// zero-width span. Columns count bytes, matching tree-sitter's `Point`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Location {
    pub line: std::ops::Range<usize>,
    pub column: std::ops::Range<usize>,
}

impl Location {
    /// A span location.
    pub fn span(lines: std::ops::Range<usize>, columns: std::ops::Range<usize>) -> Self {
        Self {
            line: lines,
            column: columns,
        }
    }
}

impl std::fmt::Display for Location {
    // Renders 1-based; a zero-width span renders as a point.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let point = self.line.len() <= 1 && self.column.len() <= 1;
        if point {
            write!(
                f,
                "line {}, column {}",
                self.line.start + 1,
                self.column.start + 1
            )
        } else if self.line.len() > 1 {
            write!(f, "lines {}-{}", self.line.start + 1, self.line.end)
        } else {
            write!(
                f,
                "line {}, columns {}-{}",
                self.line.start + 1,
                self.column.start + 1,
                self.column.end
            )
        }
    }
}

/// Context attached to an error. Growable without breaking changes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ErrorContext {
    /// Where in the query string the error occurred, if known.
    pub location: Option<Location>,
}

/// Main library error type
#[derive(Debug, Clone)]
pub enum GgsqlError {
    ParseError(String, ErrorContext),
    ValidationError(String),
    ReaderError(String),
    WriterError(String),
    InternalError(String),
    /// Several failures reported together, each keeping its own kind and
    /// location.
    Multiple(Vec<GgsqlError>),
}

impl GgsqlError {
    /// A parse error with no known location.
    pub fn parse(message: impl Into<String>) -> Self {
        GgsqlError::ParseError(message.into(), ErrorContext::default())
    }

    /// A parse error at a known location (0-based, half-open ranges; equal
    /// starts and ends give a point).
    pub fn parse_location(
        message: impl Into<String>,
        lines: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
    ) -> Self {
        GgsqlError::ParseError(
            message.into(),
            ErrorContext {
                location: Some(Location::span(lines, columns)),
            },
        )
    }

    /// A validation error.
    pub fn validation(message: impl Into<String>) -> Self {
        GgsqlError::ValidationError(message.into())
    }

    /// A reader error.
    pub fn reader(message: impl Into<String>) -> Self {
        GgsqlError::ReaderError(message.into())
    }

    /// A writer error.
    pub fn writer(message: impl Into<String>) -> Self {
        GgsqlError::WriterError(message.into())
    }

    /// An internal error.
    pub fn internal(message: impl Into<String>) -> Self {
        GgsqlError::InternalError(message.into())
    }

    /// Several errors as one value, each keeping its own kind and location.
    pub fn multiple(errors: Vec<GgsqlError>) -> Self {
        GgsqlError::Multiple(errors)
    }

    /// Whether the error message contains `needle` — a test assertion helper.
    #[cfg(test)]
    pub(crate) fn contains(&self, needle: &str) -> bool {
        self.message().contains(needle)
    }

    /// The error message, without the variant's display prefix. For a
    /// `Multiple`, the joined plain messages.
    pub fn message(&self) -> String {
        match self {
            GgsqlError::ParseError(m, _)
            | GgsqlError::ValidationError(m)
            | GgsqlError::ReaderError(m)
            | GgsqlError::WriterError(m)
            | GgsqlError::InternalError(m) => m.clone(),
            GgsqlError::Multiple(errors) => errors
                .iter()
                .map(|e| e.message())
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

impl std::fmt::Display for GgsqlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, location) = match self {
            GgsqlError::ParseError(_, ctx) => ("Parse error", ctx.location.as_ref()),
            GgsqlError::ValidationError(_) => ("Validation error", None),
            GgsqlError::ReaderError(_) => ("Data source error", None),
            GgsqlError::WriterError(_) => ("Output generation error", None),
            GgsqlError::InternalError(_) => ("Internal error", None),
            GgsqlError::Multiple(errors) => {
                return write!(
                    f,
                    "Multiple errors:\n{}",
                    errors
                        .iter()
                        .map(|e| format!("- {e}"))
                        .collect::<Vec<_>>()
                        .join("\n")
                )
            }
        };
        match location {
            Some(loc) => write!(f, "{}: {} (at {})", kind, self.message(), loc),
            None => write!(f, "{}: {}", kind, self.message()),
        }
    }
}

impl std::error::Error for GgsqlError {}

/// The closest vocabulary entry to `word` when it looks like a misspelling:
/// edit distance at most 1 for words up to 4 characters, at most 2 above.
/// None means there is no suggestion to make — either `word` is a valid
/// entry itself or nothing is close enough to be trustworthy.
pub(crate) fn suggest<'a>(word: &str, vocabulary: &[&'a str]) -> Option<&'a str> {
    let word = word.to_lowercase();
    if vocabulary.contains(&word.as_str()) {
        return None;
    }
    let max = if word.len() <= 4 { 1 } else { 2 };
    vocabulary
        .iter()
        .filter_map(|entry| edit_distance(&word, entry, max).map(|d| (d, entry)))
        .min_by_key(|(d, _)| *d)
        .map(|(_, entry)| *entry)
}

// Levenshtein distance, or None once it exceeds `max`.
fn edit_distance(a: &str, b: &str, max: usize) -> Option<usize> {
    if a.len().abs_diff(b.len()) > max {
        return None;
    }
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.chars().enumerate() {
        cur[0] = i + 1;
        let mut row_min = cur[0];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(ca != *cb))
                .min(prev[j + 1] + 1)
                .min(cur[j] + 1);
            row_min = row_min.min(cur[j + 1]);
        }
        if row_min > max {
            return None;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    (prev[b.len()] <= max).then_some(prev[b.len()])
}

pub type Result<T> = std::result::Result<T, GgsqlError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multiple_keeps_each_errors_kind_and_location() {
        let e = GgsqlError::multiple(vec![
            GgsqlError::parse_location("first", 0..0, 4..4),
            GgsqlError::validation("second"),
        ]);
        assert_eq!(
            e.to_string(),
            "Multiple errors:\n- Parse error: first (at line 1, column 5)\n- Validation error: second"
        );
        assert_eq!(e.message(), "first\nsecond");
    }
}
