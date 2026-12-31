//! Phocoto, a fast and friendly photo viewer with simple editing.

mod app;
mod crop_tool;
mod editor;
mod gallery;
mod geometry;
mod i18n;
mod icon;
mod jobs;
mod photo_view;
mod settings;
mod sidebar;
mod sound;
mod style;
mod viewer;
mod widgets;

use std::path::PathBuf;

use app::App;
use iced::window;
use settings::Settings;

const HELP: &str = "\
Phocoto, a fast and friendly photo viewer

Usage: phocoto [PHOTO OR FOLDER]

Options:
  -h, --help     Show this help
  -V, --version  Show the version";

fn main() -> iced::Result {
    let argument = std::env::args_os().nth(1);
    match argument.as_ref().and_then(|argument| argument.to_str()) {
        Some("-h" | "--help") => {
            println!("{HELP}");
            return Ok(());
        }
        Some("-V" | "--version") => {
            println!("phocoto {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        _ => {}
    }
    let target = argument.map(PathBuf::from);
    let file = Settings::file();
    let settings = file
        .as_deref()
        .map_or_else(Settings::default, Settings::load);
    let [width, height] = settings.window;

    let mut application = iced::application(
        move || App::new(settings.clone(), file.clone(), target.clone()),
        App::update,
        App::view,
    )
    .title(App::title)
    .theme(App::theme)
    .subscription(App::subscription)
    .settings(iced::Settings {
        default_font: style::REGULAR,
        default_text_size: 14.into(),
        antialiasing: true,
        // Waiting for the display can stall for good under GNOME without animations.
        // The compositor limits the frame rate anyway.
        vsync: false,
        ..iced::Settings::default()
    })
    .window(window::Settings {
        size: iced::Size::new(width, height),
        min_size: Some(iced::Size::new(640.0, 480.0)),
        platform_specific: platform_settings(),
        ..window::Settings::default()
    })
    .exit_on_close_request(false)
    .font(icon::FONT);
    for font in style::FONTS {
        application = application.font(font);
    }
    application.run()
}

/// Lets the desktop connect the window with its menu entry and icon.
#[cfg(target_os = "linux")]
fn platform_settings() -> window::settings::PlatformSpecific {
    window::settings::PlatformSpecific {
        application_id: "io.github.cookiepiano.Phocoto".to_owned(),
        ..window::settings::PlatformSpecific::default()
    }
}

#[cfg(not(target_os = "linux"))]
fn platform_settings() -> window::settings::PlatformSpecific {
    window::settings::PlatformSpecific::default()
}
