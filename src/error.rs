//! Error types returned by I/O, persistence, and visualization operations.

use std::error::Error as StdError;
use std::result;
use std::{fmt, io};

/// A type alias for `Result<T, GenError>`.
pub type GenResult<T> = result::Result<T, GenError>;

/// An error that can occur when saving, loading, or rendering networks and populations.
#[derive(Debug)]
pub struct GenError(Box<ErrorKind>);

/// Crate-private constructor for [`GenError`].
pub(crate) fn new_gen_error(kind: ErrorKind) -> GenError {
    GenError(Box::new(kind))
}

/// Crate-private helper for serialization, deserialization, or persistence validation errors.
pub(crate) fn serialization_error(msg: impl Into<String>) -> GenError {
    new_gen_error(ErrorKind::Serialization(msg.into()))
}

/// Crate-private helper for Graphviz DOT/SVG rendering errors.
pub(crate) fn render_error(msg: impl Into<String>) -> GenError {
    new_gen_error(ErrorKind::Render(msg.into()))
}

impl GenError {
    /// Return the specific kind of this error.
    pub fn kind(&self) -> &ErrorKind {
        &self.0
    }

    /// Unwrap this error into its underlying [`ErrorKind`].
    pub fn into_kind(self) -> ErrorKind {
        *self.0
    }
}

/// The specific kind of a [`GenError`].
///
/// This enum is marked `#[non_exhaustive]` because new variants may be added in future minor
/// releases.
#[non_exhaustive]
#[derive(Debug)]
pub enum ErrorKind {
    /// An I/O error that occurred while reading, writing, or spawning an external tool.
    Io(io::Error),
    /// A serialization, deserialization, format-version, or invariant-validation error.
    Serialization(String),
    /// A visualization rendering error (for example, Graphviz `dot` exiting with a non-zero status).
    Render(String),
}

impl StdError for GenError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match *self.0 {
            ErrorKind::Io(ref err) => Some(err),
            ErrorKind::Serialization(_) | ErrorKind::Render(_) => None,
        }
    }
}

impl fmt::Display for GenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self.0 {
            ErrorKind::Io(ref err) => err.fmt(f),
            ErrorKind::Serialization(ref msg) | ErrorKind::Render(ref msg) => f.write_str(msg),
        }
    }
}

impl From<io::Error> for GenError {
    fn from(err: io::Error) -> Self {
        new_gen_error(ErrorKind::Io(err))
    }
}

impl From<GenError> for io::Error {
    fn from(err: GenError) -> Self {
        io::Error::other(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_error_is_send_sync_and_preserves_io_source() {
        fn assert_error<T: StdError + Send + Sync + 'static>() {}
        assert_error::<GenError>();

        let io_err = io::Error::new(io::ErrorKind::NotFound, "missing file");
        let err = GenError::from(io_err);
        assert!(err.source().is_some());
        assert!(matches!(err.kind(), ErrorKind::Io(_)));

        let ser_err = serialization_error("bad header");
        assert!(ser_err.source().is_none());
        assert_eq!(ser_err.to_string(), "bad header");

        let ren_err = render_error("dot failed");
        assert!(ren_err.source().is_none());
        assert_eq!(ren_err.to_string(), "dot failed");
    }
}
