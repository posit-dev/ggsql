/// A span within a query string (0-based, half-open). A point location is a
/// zero-width span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Location {
    pub line: std::ops::Range<usize>,
    pub column: std::ops::Range<usize>,
}

impl Location {
    /// A point location (zero-width span).
    pub fn point(line: usize, column: usize) -> Self {
        Self {
            line: line..line,
            column: column..column,
        }
    }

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
#[derive(Debug)]
pub enum GgsqlError {
    ParseError(String, ErrorContext),
    ValidationError(String),
    ReaderError(String),
    WriterError(String),
    InternalError(String),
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

    /// The error message, without the variant's display prefix.
    pub fn message(&self) -> &str {
        match self {
            GgsqlError::ParseError(m, _)
            | GgsqlError::ValidationError(m)
            | GgsqlError::ReaderError(m)
            | GgsqlError::WriterError(m)
            | GgsqlError::InternalError(m) => m,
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
        };
        match location {
            Some(loc) => write!(f, "{}: {} (at {})", kind, self.message(), loc),
            None => write!(f, "{}: {}", kind, self.message()),
        }
    }
}

impl std::error::Error for GgsqlError {}

pub type Result<T> = std::result::Result<T, GgsqlError>;
