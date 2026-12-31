//! Everything that differs between operating systems.

use std::path::{Path, PathBuf};

use directories::{BaseDirs, UserDirs};

use crate::{Error, Result};

/// Folder with the thumbnails shared between desktop applications.
#[must_use]
pub fn thumbnail_folder() -> Option<PathBuf> {
    let cache = BaseDirs::new()?.cache_dir().to_path_buf();
    if cfg!(target_os = "linux") {
        Some(cache.join("thumbnails"))
    } else {
        Some(cache.join("Phocoto").join("thumbnails"))
    }
}

/// Folder for the settings of the application.
#[must_use]
pub fn settings_folder() -> Option<PathBuf> {
    Some(BaseDirs::new()?.config_dir().join("phocoto"))
}

/// The personal pictures folder, or the home folder when there is none.
#[must_use]
pub fn pictures_folder() -> Option<PathBuf> {
    let user = UserDirs::new()?;
    Some(
        user.picture_dir()
            .filter(|path| path.is_dir())
            .unwrap_or_else(|| user.home_dir())
            .to_path_buf(),
    )
}

/// All memory of the computer and the part that is free, in bytes.
pub(crate) fn memory() -> Option<(u64, u64)> {
    parse_memory(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

fn parse_memory(text: &str) -> Option<(u64, u64)> {
    let bytes = |name: &str| {
        let kibibytes: u64 = text
            .lines()
            .find_map(|line| line.strip_prefix(name))?
            .trim_end_matches("kB")
            .trim()
            .parse()
            .ok()?;
        kibibytes.checked_mul(1024)
    };
    Some((bytes("MemTotal:")?, bytes("MemAvailable:")?))
}

/// Moves a file to the trash, from where the user can restore it.
///
/// # Errors
///
/// Fails when the file is missing or the file system has no trash.
pub fn move_to_trash(path: &Path) -> Result<()> {
    trash::delete(path).map_err(|error| Error::Trash(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_memory_should_read_total_and_free_bytes() {
        let text = "MemTotal:       16000000 kB\nMemFree:          500000 kB\nMemAvailable:    9000000 kB\n";
        assert_eq!(
            (parse_memory(text), parse_memory("MemTotal: 1 kB")),
            (Some((16_384_000_000, 9_216_000_000)), None),
            "free memory includes what the system can give back"
        );
    }
}
