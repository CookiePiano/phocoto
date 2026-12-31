//! Choices that are remembered between starts.

use std::path::{Path, PathBuf};

use phocoto_core::folder::Order;
use phocoto_core::platform;
use serde::{Deserialize, Serialize};

use crate::i18n::Language;

const RECENT_LIMIT: usize = 5;

/// Light or dark colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Appearance {
    #[default]
    System,
    Light,
    Dark,
}

/// Order of the photos in a folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Sort {
    #[default]
    Name,
    Newest,
    Oldest,
    Largest,
}

impl Sort {
    pub(crate) const ALL: [Self; 4] = [Self::Name, Self::Newest, Self::Oldest, Self::Largest];
}

impl From<Sort> for Order {
    fn from(sort: Sort) -> Self {
        match sort {
            Sort::Name => Self::Name,
            Sort::Newest => Self::Newest,
            Sort::Oldest => Self::Oldest,
            Sort::Largest => Self::Largest,
        }
    }
}

/// Everything that is remembered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Settings {
    /// `None` until the user has finished the first start.
    pub(crate) language: Option<Language>,
    pub(crate) appearance: Appearance,
    pub(crate) sort: Sort,
    /// Edge length of a photo in the gallery in logical pixels.
    pub(crate) cell: f32,
    pub(crate) sidebar: bool,
    pub(crate) window: [f32; 2],
    pub(crate) last_folder: Option<PathBuf>,
    pub(crate) pinned: Vec<PathBuf>,
    pub(crate) recent: Vec<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            language: None,
            appearance: Appearance::System,
            sort: Sort::Name,
            cell: 180.0,
            sidebar: true,
            window: [1200.0, 780.0],
            last_folder: None,
            pinned: platform::pictures_folder().into_iter().collect(),
            recent: Vec::new(),
        }
    }
}

impl Settings {
    /// Location of the settings file.
    pub(crate) fn file() -> Option<PathBuf> {
        Some(platform::settings_folder()?.join("settings.toml"))
    }

    /// Reads the settings. A missing or broken file yields the defaults.
    pub(crate) fn load(file: &Path) -> Self {
        std::fs::read_to_string(file)
            .ok()
            .and_then(|text| toml::from_str(&text).ok())
            .map_or_else(Self::default, Self::sanitized)
    }

    /// Writes the settings, replacing the old file in one step.
    pub(crate) fn save(&self, file: &Path) -> std::io::Result<()> {
        let text = toml::to_string(self).map_err(std::io::Error::other)?;
        if let Some(folder) = file.parent() {
            std::fs::create_dir_all(folder)?;
        }
        let temporary = file.with_extension("tmp");
        std::fs::write(&temporary, text)?;
        std::fs::rename(temporary, file)
    }

    fn sanitized(self) -> Self {
        let default = Self::default();
        let finite = |value: f32, fallback: f32| if value.is_finite() { value } else { fallback };
        let [width, height] = self.window;
        Self {
            cell: finite(self.cell, default.cell).clamp(110.0, 300.0),
            window: [
                finite(width, default.window[0]).clamp(640.0, 8192.0),
                finite(height, default.window[1]).clamp(480.0, 8192.0),
            ],
            ..self
        }
    }

    /// Remembers a folder the user opened.
    pub(crate) fn visit(&mut self, folder: &Path) {
        self.last_folder = Some(folder.to_path_buf());
        self.recent.retain(|recent| recent != folder);
        if !self.pinned.iter().any(|pinned| pinned == folder) {
            self.recent.insert(0, folder.to_path_buf());
            self.recent.truncate(RECENT_LIMIT);
        }
    }

    /// Adds a folder to the favourites, or removes it.
    pub(crate) fn toggle_pin(&mut self, folder: &Path) {
        if self.pinned.iter().any(|pinned| pinned == folder) {
            self.pinned.retain(|pinned| pinned != folder);
        } else {
            self.recent.retain(|recent| recent != folder);
            self.pinned.push(folder.to_path_buf());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_should_survive_a_restart() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let file = folder.path().join("new/settings.toml");
        let settings = Settings {
            language: Some(Language::English),
            appearance: Appearance::Dark,
            last_folder: Some(PathBuf::from("/사진/여행")),
            ..Settings::default()
        };
        settings.save(&file).expect("writable");
        assert_eq!(Settings::load(&file), settings, "nothing is lost");
    }

    #[test]
    fn load_should_ignore_a_broken_file() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let file = folder.path().join("settings.toml");
        std::fs::write(&file, "language = 7").expect("writable");
        assert_eq!(Settings::load(&file), Settings::default(), "still starts");
    }

    #[test]
    fn visit_should_keep_a_short_list_without_duplicates() {
        let mut settings = Settings {
            pinned: vec![PathBuf::from("/pinned")],
            ..Settings::default()
        };
        for name in ["/1", "/2", "/3", "/4", "/5", "/6", "/3", "/pinned"] {
            settings.visit(Path::new(name));
        }
        let recent: Vec<&str> = settings
            .recent
            .iter()
            .filter_map(|path| path.to_str())
            .collect();
        assert_eq!(recent, ["/3", "/6", "/5", "/4", "/2"], "newest first");
    }

    #[test]
    fn load_should_recover_from_non_finite_numbers() {
        let broken = Settings {
            cell: f32::NAN,
            window: [f32::INFINITY, f32::NEG_INFINITY],
            ..Settings::default()
        };
        assert_eq!(
            broken.sanitized(),
            Settings::default(),
            "non-finite sizes fall back to defaults"
        );
    }
}
