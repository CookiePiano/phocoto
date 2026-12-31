//! Lists photos and folders on disk.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::Result;
use crate::format::Format;

/// A photo file in a folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Location of the file.
    pub path: PathBuf,
    /// File name for display.
    pub name: String,
    /// Time of the last change.
    pub modified: SystemTime,
    /// File size in bytes.
    pub bytes: u64,
}

/// Order of photos in a list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[expect(clippy::exhaustive_enums, reason = "the app lists every choice")]
pub enum Order {
    /// By name, with numbers compared by value.
    #[default]
    Name,
    /// Most recently changed first.
    Newest,
    /// Least recently changed first.
    Oldest,
    /// Largest file first.
    Largest,
}

/// Lists the photos directly inside `folder`. Hidden files are skipped.
///
/// # Errors
///
/// Fails when the folder cannot be read.
pub fn photos(folder: &Path) -> Result<Vec<Entry>> {
    let mut entries = Vec::new();
    for item in std::fs::read_dir(folder)? {
        let Ok(item) = item else { continue };
        let file_name = item.file_name();
        let name = file_name.to_string_lossy();
        if name.starts_with('.') || Format::from_path(Path::new(&file_name)).is_none() {
            continue;
        }
        let Ok(file_type) = item.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            continue;
        }
        let path = item.path();
        let details = if file_type.is_symlink() {
            let Ok(details) = std::fs::metadata(&path) else {
                continue;
            };
            if !details.is_file() {
                continue;
            }
            details
        } else if file_type.is_file() {
            let Ok(details) = item.metadata() else {
                continue;
            };
            details
        } else {
            continue;
        };
        entries.push(Entry {
            path,
            name: name.into_owned(),
            modified: details.modified().unwrap_or(SystemTime::UNIX_EPOCH),
            bytes: details.len(),
        });
    }
    Ok(entries)
}

/// Lists the visible folders directly inside `folder`, sorted by name.
///
/// # Errors
///
/// Fails when the folder cannot be read.
pub fn subfolders(folder: &Path) -> Result<Vec<PathBuf>> {
    let mut folders: Vec<(String, PathBuf)> = std::fs::read_dir(folder)?
        .flatten()
        .filter_map(|item| {
            let file_name = item.file_name();
            let name = file_name.to_string_lossy();
            if name.starts_with('.') {
                return None;
            }
            let file_type = item.file_type().ok()?;
            if file_type.is_dir() {
                Some((name.into_owned(), item.path()))
            } else if file_type.is_symlink() {
                let path = item.path();
                path.is_dir().then(|| (name.into_owned(), path))
            } else {
                None
            }
        })
        .collect();
    folders.sort_by(|(left, _), (right, _)| natural(left, right));
    Ok(folders.into_iter().map(|(_, path)| path).collect())
}

/// Last component of a path for display.
#[must_use]
pub fn display_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Sorts photos in place.
pub fn sort(entries: &mut [Entry], order: Order) {
    entries.sort_by(|left, right| {
        let by_name = || natural(&left.name, &right.name);
        match order {
            Order::Name => by_name(),
            Order::Newest => right.modified.cmp(&left.modified).then_with(by_name),
            Order::Oldest => left.modified.cmp(&right.modified).then_with(by_name),
            Order::Largest => right.bytes.cmp(&left.bytes).then_with(by_name),
        }
    });
}

/// Compares names the way people do: `photo2` comes before `photo10`.
#[must_use]
pub fn natural(left: &str, right: &str) -> Ordering {
    let (mut a, mut b) = (left, right);
    loop {
        let (Some(first), Some(second)) = (a.chars().next(), b.chars().next()) else {
            return a.len().cmp(&b.len()).then_with(|| left.cmp(right));
        };
        let order = if first.is_ascii_digit() && second.is_ascii_digit() {
            let (number_a, rest_a) = split_number(a);
            let (number_b, rest_b) = split_number(b);
            (a, b) = (rest_a, rest_b);
            number_a
                .len()
                .cmp(&number_b.len())
                .then_with(|| number_a.cmp(number_b))
        } else {
            a = &a[first.len_utf8()..];
            b = &b[second.len_utf8()..];
            if first.is_ascii() && second.is_ascii() {
                first.to_ascii_lowercase().cmp(&second.to_ascii_lowercase())
            } else {
                first.to_lowercase().cmp(second.to_lowercase())
            }
        };
        if order != Ordering::Equal {
            return order;
        }
    }
}

/// Splits leading digits, without leading zeros, from the rest.
fn split_number(text: &str) -> (&str, &str) {
    let end = text
        .find(|character: char| !character.is_ascii_digit())
        .unwrap_or(text.len());
    (text[..end].trim_start_matches('0'), &text[end..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_should_compare_numbers_by_value() {
        let mut names = ["img10.jpg", "IMG2.jpg", "img1.jpg", "가10", "가9"];
        names.sort_by(|left, right| natural(left, right));
        assert_eq!(
            names,
            ["img1.jpg", "IMG2.jpg", "img10.jpg", "가9", "가10"],
            "case is ignored and numbers are values"
        );
    }

    #[test]
    fn natural_should_be_a_total_order_for_equal_looking_names() {
        assert_ne!(
            natural("a01", "a1"),
            Ordering::Equal,
            "different files never compare equal"
        );
    }

    #[test]
    fn photos_should_only_list_visible_pictures() {
        let folder = tempfile::tempdir().expect("temporary folder");
        for name in ["b.png", "a.JPG", ".hidden.png", "notes.txt"] {
            std::fs::write(folder.path().join(name), b"x").expect("writable");
        }
        std::fs::create_dir(folder.path().join("folder.png")).expect("writable");
        let mut entries = photos(folder.path()).expect("readable");
        sort(&mut entries, Order::Name);
        let names: Vec<&str> = entries.iter().map(|entry| entry.name.as_str()).collect();
        assert_eq!(
            names,
            ["a.JPG", "b.png"],
            "no text, hidden files or folders"
        );
    }

    #[test]
    fn subfolders_should_skip_hidden_folders() {
        let folder = tempfile::tempdir().expect("temporary folder");
        for name in ["trip 10", "trip 9", ".git"] {
            std::fs::create_dir(folder.path().join(name)).expect("writable");
        }
        let names: Vec<String> = subfolders(folder.path())
            .expect("readable")
            .iter()
            .map(|path| display_name(path))
            .collect();
        assert_eq!(names, ["trip 9", "trip 10"], "sorted naturally");
    }
}
