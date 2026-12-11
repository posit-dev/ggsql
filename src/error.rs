/// Main library error type
#[derive(thiserror::Error, Debug)]
pub enum GgsqlError {
    #[error("Parse error: {0}")]
    ParseError(String),

    #[error("Validation error: {0}")]
    ValidationError(String),

    #[error("Data source error: {0}")]
    ReaderError(String),

    #[error("Output generation error: {0}")]
    WriterError(String),

    #[error("Internal error: {0}")]
    InternalError(String),
}

impl GgsqlError {
    /// The error message, without the variant's display prefix.
    pub fn message(&self) -> &str {
        match self {
            GgsqlError::ParseError(m)
            | GgsqlError::ValidationError(m)
            | GgsqlError::ReaderError(m)
            | GgsqlError::WriterError(m)
            | GgsqlError::InternalError(m) => m,
        }
    }
}

pub type Result<T> = std::result::Result<T, GgsqlError>;
