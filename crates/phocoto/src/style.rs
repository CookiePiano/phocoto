//! Colours and widget styles. One accent colour, few borders, no shadows except
//! for things that float.

#![expect(
    clippy::unreadable_literal,
    reason = "colours are easier to recognise in the usual rrggbb form"
)]

use iced::overlay::menu;
use iced::theme::{Mode, Palette};
use iced::widget::{button, container, pick_list, scrollable, slider, text, text_input};
use iced::{Background, Border, Color, Font, Shadow, Theme, Vector, color, font};

/// The text font, embedded in the app.
pub(crate) const FONTS: [&[u8]; 3] = [
    include_bytes!("../../../assets/fonts/Pretendard-Regular.otf"),
    include_bytes!("../../../assets/fonts/Pretendard-Medium.otf"),
    include_bytes!("../../../assets/fonts/Pretendard-SemiBold.otf"),
];
pub(crate) const REGULAR: Font = Font::with_name("Pretendard");
pub(crate) const MEDIUM: Font = Font {
    weight: font::Weight::Medium,
    ..REGULAR
};
pub(crate) const BOLD: Font = Font {
    weight: font::Weight::Semibold,
    ..REGULAR
};

/// Whether a toggle is active or a choice is selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Activity {
    On,
    Off,
}

impl From<bool> for Activity {
    fn from(active: bool) -> Self {
        if active { Self::On } else { Self::Off }
    }
}

/// Corner radius of buttons and fields.
const RADIUS: f32 = 6.0;

/// The colours of one theme.
#[derive(Debug)]
pub(crate) struct Colors {
    background: Color,
    side: Color,
    raised: Color,
    hover: Color,
    pressed: Color,
    line: Color,
    text: Color,
    muted: Color,
    accent: Color,
    accent_hover: Color,
    accent_soft: Color,
    danger: Color,
    /// Fields behind transparent photos.
    pub(crate) checker: [[f32; 3]; 2],
}

static LIGHT: Colors = Colors {
    background: color!(0xffffff),
    side: color!(0xf7f7f5),
    raised: color!(0xffffff),
    hover: color!(0xefefed),
    pressed: color!(0xe5e5e2),
    line: color!(0xe6e6e3),
    text: color!(0x2f2e2b),
    muted: color!(0x6b6a66),
    accent: color!(0x2f6fde),
    accent_hover: color!(0x2560c8),
    accent_soft: color!(0xe8f0fd),
    danger: color!(0xc93c37),
    checker: [[1.0; 3], [0.9; 3]],
};

static DARK: Colors = Colors {
    background: color!(0x191919),
    side: color!(0x202020),
    raised: color!(0x262626),
    hover: color!(0x2d2d2d),
    pressed: color!(0x383838),
    line: color!(0x303030),
    text: color!(0xe6e6e3),
    muted: color!(0xa3a29d),
    accent: color!(0x3f7ce8),
    accent_hover: color!(0x5a90f0),
    accent_soft: color!(0x23324d),
    danger: color!(0xe5645f),
    checker: [[0.28; 3], [0.21; 3]],
};

/// Colours that belong to an iced theme.
pub(crate) fn colors(theme: &Theme) -> &'static Colors {
    if theme.extended_palette().is_dark {
        &DARK
    } else {
        &LIGHT
    }
}

/// The theme for light or dark surroundings.
pub(crate) fn theme(mode: Mode) -> Theme {
    let (name, colors) = match mode {
        Mode::Dark => ("Phocoto Dark", &DARK),
        Mode::Light | Mode::None => ("Phocoto Light", &LIGHT),
    };
    Theme::custom(
        name,
        Palette {
            background: colors.background,
            text: colors.text,
            primary: colors.accent,
            success: colors.accent,
            warning: colors.danger,
            danger: colors.danger,
        },
    )
}

const fn rounded(radius: f32) -> Border {
    Border {
        color: Color::TRANSPARENT,
        width: 0.0,
        radius: iced::border::Radius {
            top_left: radius,
            top_right: radius,
            bottom_right: radius,
            bottom_left: radius,
        },
    }
}

fn outlined(color: Color, radius: f32) -> Border {
    Border {
        color,
        width: 1.0,
        ..rounded(radius)
    }
}

pub(crate) fn muted(theme: &Theme) -> text::Style {
    text::Style {
        color: Some(colors(theme).muted),
    }
}

pub(crate) fn accent(theme: &Theme) -> text::Style {
    text::Style {
        color: Some(colors(theme).accent),
    }
}

pub(crate) fn side(theme: &Theme) -> container::Style {
    container::background(colors(theme).side)
}

pub(crate) fn surface(theme: &Theme) -> container::Style {
    container::background(colors(theme).background)
}

/// A one pixel line between areas.
pub(crate) fn line(theme: &Theme) -> container::Style {
    container::background(colors(theme).line)
}

/// An empty place where a photo will appear.
pub(crate) fn placeholder(theme: &Theme) -> container::Style {
    container::background(colors(theme).hover).border(rounded(RADIUS))
}

pub(crate) fn dialog(theme: &Theme) -> container::Style {
    let colors = colors(theme);
    container::Style {
        border: outlined(colors.line, 12.0),
        shadow: floating(),
        ..container::background(colors.raised)
    }
}

pub(crate) fn note(theme: &Theme) -> container::Style {
    container::background(colors(theme).accent_soft).border(rounded(RADIUS))
}

/// Darkens everything behind a dialog.
pub(crate) fn shade(_theme: &Theme) -> container::Style {
    container::background(Color::from_rgba(0.0, 0.0, 0.0, 0.4))
}

/// Short messages, always dark so that they stand out.
pub(crate) fn toast(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(Color::WHITE),
        border: rounded(8.0),
        shadow: floating(),
        ..container::background(color!(0x2f2e2b))
    }
}

pub(crate) fn tooltip(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(Color::WHITE),
        border: rounded(RADIUS),
        ..container::background(color!(0x2f2e2b))
    }
}

fn floating() -> Shadow {
    Shadow {
        color: Color::from_rgba(0.0, 0.0, 0.0, 0.22),
        offset: Vector::new(0.0, 6.0),
        blur_radius: 24.0,
    }
}

fn plain(background: Option<Color>, text_color: Color, border: Border) -> button::Style {
    button::Style {
        background: background.map(Background::Color),
        text_color,
        border,
        ..button::Style::default()
    }
}

fn faded(color: Color) -> Color {
    color.scale_alpha(0.4)
}

/// The most important action of a screen.
pub(crate) fn primary(theme: &Theme, status: button::Status) -> button::Style {
    let colors = colors(theme);
    let (background, text) = match status {
        button::Status::Active => (colors.accent, Color::WHITE),
        button::Status::Hovered | button::Status::Pressed => (colors.accent_hover, Color::WHITE),
        button::Status::Disabled => (faded(colors.accent), Color::WHITE.scale_alpha(0.7)),
    };
    plain(Some(background), text, rounded(RADIUS))
}

/// An action that destroys something.
pub(crate) fn danger(theme: &Theme, status: button::Status) -> button::Style {
    let colors = colors(theme);
    let background = match status {
        button::Status::Active => colors.danger,
        _ => colors.danger.scale_alpha(0.85),
    };
    plain(Some(background), Color::WHITE, rounded(RADIUS))
}

/// A normal action with a visible outline.
pub(crate) fn secondary(theme: &Theme, status: button::Status) -> button::Style {
    let colors = colors(theme);
    let (background, text) = match status {
        button::Status::Active => (colors.raised, colors.text),
        button::Status::Hovered => (colors.hover, colors.text),
        button::Status::Pressed => (colors.pressed, colors.text),
        button::Status::Disabled => (colors.raised, faded(colors.text)),
    };
    plain(Some(background), text, outlined(colors.line, RADIUS))
}

/// A quiet action that only shows itself under the cursor.
pub(crate) fn quiet(theme: &Theme, status: button::Status) -> button::Style {
    let colors = colors(theme);
    let (background, text) = match status {
        button::Status::Active => (None, colors.text),
        button::Status::Hovered => (Some(colors.hover), colors.text),
        button::Status::Pressed => (Some(colors.pressed), colors.text),
        button::Status::Disabled => (None, faded(colors.text)),
    };
    plain(background, text, rounded(RADIUS))
}

/// A choice in a list, highlighted when selected.
pub(crate) fn choice(selected: Activity) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |theme, status| {
        let colors = colors(theme);
        if selected == Activity::On {
            plain(Some(colors.accent_soft), colors.text, rounded(RADIUS))
        } else {
            quiet(theme, status)
        }
    }
}

/// An icon that works only while the mouse button is held on it.
pub(crate) fn pressable(held: Activity) -> impl Fn(&Theme) -> container::Style {
    move |theme| {
        let colors = colors(theme);
        container::Style {
            background: (held == Activity::On).then_some(Background::Color(colors.accent_soft)),
            border: rounded(RADIUS),
            ..container::Style::default()
        }
    }
}

/// Like [`choice`], with an outline for choices that stand alone.
pub(crate) fn chip(selected: Activity) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |theme, status| {
        let colors = colors(theme);
        if selected == Activity::On {
            plain(
                Some(colors.accent_soft),
                colors.text,
                outlined(colors.accent, RADIUS),
            )
        } else {
            secondary(theme, status)
        }
    }
}

/// A photo in the gallery.
pub(crate) fn cell(selected: Activity) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |theme, status| {
        let colors = colors(theme);
        let highlight = match (selected, status) {
            (Activity::On, _) => colors.accent,
            (Activity::Off, button::Status::Hovered | button::Status::Pressed) => {
                colors.accent.scale_alpha(0.45)
            }
            (Activity::Off, _) => Color::TRANSPARENT,
        };
        plain(
            None,
            colors.text,
            Border {
                color: highlight,
                width: 3.0,
                ..rounded(9.0)
            },
        )
    }
}

/// Buttons on top of a photo.
pub(crate) fn over_photo(_theme: &Theme, status: button::Status) -> button::Style {
    let strength = match status {
        button::Status::Active => 0.45,
        button::Status::Hovered | button::Status::Pressed => 0.7,
        button::Status::Disabled => 0.15,
    };
    plain(
        Some(Color::from_rgba(0.0, 0.0, 0.0, strength)),
        Color::WHITE,
        rounded(20.0),
    )
}

/// A round sample of a colour.
pub(crate) fn swatch(
    [red, green, blue]: [u8; 3],
    selected: Activity,
) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |theme, _status| {
        let colors = colors(theme);
        let border = if selected == Activity::On {
            Border {
                color: colors.accent,
                width: 3.0,
                ..rounded(16.0)
            }
        } else {
            outlined(colors.pressed, 16.0)
        };
        plain(
            Some(Color::from_rgb8(red, green, blue)),
            colors.text,
            border,
        )
    }
}

pub(crate) fn range(theme: &Theme, status: slider::Status) -> slider::Style {
    let colors = colors(theme);
    let handle = match status {
        slider::Status::Active => colors.accent,
        slider::Status::Hovered | slider::Status::Dragged => colors.accent_hover,
    };
    slider::Style {
        rail: slider::Rail {
            backgrounds: (colors.accent.into(), colors.pressed.into()),
            width: 4.0,
            border: rounded(2.0),
        },
        handle: slider::Handle {
            shape: slider::HandleShape::Circle { radius: 8.0 },
            background: handle.into(),
            border_width: 2.0,
            border_color: colors.background,
        },
    }
}

pub(crate) fn scroll(theme: &Theme, status: scrollable::Status) -> scrollable::Style {
    let colors = colors(theme);
    let default = scrollable::default(theme, status);
    let color = match status {
        scrollable::Status::Active { .. } => colors.pressed,
        scrollable::Status::Hovered { .. } | scrollable::Status::Dragged { .. } => {
            faded(colors.muted)
        }
    };
    let rail = scrollable::Rail {
        background: None,
        border: rounded(4.0),
        scroller: scrollable::Scroller {
            background: color.into(),
            border: rounded(4.0),
        },
    };
    scrollable::Style {
        container: container::Style::default(),
        vertical_rail: rail,
        horizontal_rail: rail,
        gap: None,
        ..default
    }
}

pub(crate) fn field(theme: &Theme, status: text_input::Status) -> text_input::Style {
    let colors = colors(theme);
    let line = match status {
        text_input::Status::Focused { .. } => colors.accent,
        _ => colors.line,
    };
    text_input::Style {
        background: colors.raised.into(),
        border: outlined(line, RADIUS),
        icon: colors.muted,
        placeholder: colors.muted,
        value: colors.text,
        selection: colors.accent_soft,
    }
}

pub(crate) fn select(theme: &Theme, status: pick_list::Status) -> pick_list::Style {
    let colors = colors(theme);
    let background = match status {
        pick_list::Status::Active => colors.raised,
        _ => colors.hover,
    };
    pick_list::Style {
        text_color: colors.text,
        placeholder_color: colors.muted,
        handle_color: colors.muted,
        background: background.into(),
        border: outlined(colors.line, RADIUS),
    }
}

pub(crate) fn select_menu(theme: &Theme) -> menu::Style {
    let colors = colors(theme);
    menu::Style {
        background: colors.raised.into(),
        border: outlined(colors.line, RADIUS),
        text_color: colors.text,
        selected_text_color: colors.text,
        selected_background: colors.accent_soft.into(),
        shadow: floating(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Contrast as defined by the Web Content Accessibility Guidelines.
    fn contrast(first: Color, second: Color) -> f32 {
        let (a, b) = (first.relative_luminance(), second.relative_luminance());
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    #[test]
    fn text_should_be_readable_everywhere() {
        for colors in [&LIGHT, &DARK] {
            for behind in [colors.background, colors.side, colors.raised, colors.hover] {
                for front in [colors.text, colors.muted] {
                    let ratio = contrast(front, behind);
                    assert!(ratio >= 4.5, "{front:?} on {behind:?}: {ratio}");
                }
            }
        }
    }

    #[test]
    fn button_labels_should_be_readable() {
        for colors in [&LIGHT, &DARK] {
            let ratio = contrast(Color::WHITE, colors.accent);
            assert!(ratio >= 3.5, "white on the accent colour: {ratio}");
        }
    }
}
