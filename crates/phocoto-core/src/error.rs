use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Result of a fallible operation in this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong while working with photos.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The file could not be read or written.
    #[error("file access failed: {0}")]
    Io(#[from] std::io::Error),
    /// The file is not a picture this build can open.
    #[error("unsupported file format")]
    Unsupported,
    /// The file claims to be a picture but its contents are broken.
    #[error("damaged file: {0}")]
    Damaged(String),
    /// Decoding would need an unreasonable amount of memory.
    #[error("the picture is too large: {width} x {height}")]
    TooLarge {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
    /// Other large pictures use the memory at the moment.
    #[error("busy with other large pictures")]
    Busy,
    /// Decoding needs more memory than this computer can spare.
    #[error("not enough memory")]
    NotEnoughMemory,
    /// The work was abandoned because its result is no longer needed.
    #[error("cancelled")]
    Cancelled,
    /// The file could not be moved to the trash.
    #[error("moving to the trash failed: {0}")]
    Trash(String),
    /// The subject of the photo could not be separated.
    #[error("removing the background failed: {0}")]
    Background(String),
}

impl From<image::ImageError> for Error {
    fn from(error: image::ImageError) -> Self {
        match error {
            image::ImageError::IoError(error)
                if error.kind() != std::io::ErrorKind::UnexpectedEof =>
            {
                Self::Io(error)
            }
            image::ImageError::Unsupported(_) => Self::Unsupported,
            other => Self::Damaged(other.to_string()),
        }
    }
}

/// Shared flag that asks a running job to stop.
#[derive(Debug, Clone, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
    /// Asks every holder of this flag to stop.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    /// Whether the work should stop.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// Turns a requested stop into an error, for use with `?`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cancelled`] once [`Cancel::cancel`] was called.
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
}
