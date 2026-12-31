//! Icons from Lucide, embedded as a small font.

use iced::Font;
use iced::widget::{Text, text};

/// The font file with exactly the icons listed below.
pub(crate) const FONT: &[u8] = include_bytes!("../../../assets/fonts/PhocotoIcons.ttf");

macro_rules! icons {
    ($($name:ident = $code:literal,)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum Icon { $($name,)* }

        impl Icon {
            const fn code(self) -> char {
                match self { $(Self::$name => $code,)* }
            }
        }
    };
}

icons! {
    ArrowLeft = '\u{e048}',
    ChevronDown = '\u{e06d}',
    ChevronLeft = '\u{e06e}',
    ChevronRight = '\u{e06f}',
    CircleAlert = '\u{e077}',
    Clock = '\u{e087}',
    Contrast = '\u{e09d}',
    Crop = '\u{e0ab}',
    Droplet = '\u{e0b4}',
    Eye = '\u{e0ba}',
    FlipHorizontal2 = '\u{e35e}',
    FlipVertical2 = '\u{e360}',
    Folder = '\u{e0d7}',
    FolderOpen = '\u{e247}',
    Images = '\u{e5c4}',
    Info = '\u{e0f9}',
    Maximize = '\u{e112}',
    Minimize = '\u{e11a}',
    Minus = '\u{e11c}',
    Monitor = '\u{e11d}',
    Moon = '\u{e11e}',
    PanelLeft = '\u{e12a}',
    Pin = '\u{e259}',
    PinOff = '\u{e2b6}',
    Plus = '\u{e13d}',
    Redo2 = '\u{e2a0}',
    RotateCcw = '\u{e148}',
    RotateCw = '\u{e149}',
    Scaling = '\u{e2ec}',
    Settings = '\u{e154}',
    SlidersHorizontal = '\u{e29a}',
    Sparkles = '\u{e412}',
    Sun = '\u{e178}',
    Thermometer = '\u{e186}',
    Trash2 = '\u{e18e}',
    Undo2 = '\u{e2a1}',
    WandSparkles = '\u{e357}',
    X = '\u{e1b2}',
}

/// Shows an icon with the given edge length.
pub(crate) fn icon<'a>(icon: Icon, size: f32) -> Text<'a> {
    text(icon.code())
        .font(Font::with_name("lucide"))
        .size(size)
        .line_height(1.0)
}
