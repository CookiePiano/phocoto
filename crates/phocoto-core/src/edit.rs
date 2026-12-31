//! Describes edits as small values, so undoing never copies pixels.

use crate::cast::{pixels, real};
use crate::{Pixels, Size};

/// Every change applied to a photo. The default value changes nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edit {
    /// Clockwise quarter turns, from 0 to 3.
    pub turns: u8,
    /// Whether the turned photo is mirrored left to right.
    pub mirrored: bool,
    /// Clockwise fine rotation in degrees.
    pub straighten: f32,
    /// Visible part of the turned and straightened photo.
    pub crop: Crop,
    /// Colour and light adjustments.
    pub tone: Tone,
    /// What is shown behind the subject.
    pub background: Background,
    /// Longest edge of the saved photo, or `None` for the original resolution.
    pub longest_edge: Option<u32>,
}

impl Default for Edit {
    fn default() -> Self {
        Self {
            turns: 0,
            mirrored: false,
            straighten: 0.0,
            crop: Crop::FULL,
            tone: Tone::default(),
            background: Background::Original,
            longest_edge: None,
        }
    }
}

/// Part of a photo as fractions of its width and height.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crop {
    /// Distance from the left edge.
    pub x: f32,
    /// Distance from the top edge.
    pub y: f32,
    /// Width of the part.
    pub width: f32,
    /// Height of the part.
    pub height: f32,
}

impl Crop {
    /// The whole photo.
    pub const FULL: Self = Self {
        x: 0.0,
        y: 0.0,
        width: 1.0,
        height: 1.0,
    };

    /// Largest centred part with the given ratio of width to height.
    #[must_use]
    pub fn centered(frame: Size, ratio: f32) -> Self {
        if !ratio.is_finite() || ratio <= 0.0 {
            return Self::FULL;
        }
        let current = real(frame.width.max(1)) / real(frame.height.max(1));
        let (width, height) = if current > ratio {
            (ratio / current, 1.0)
        } else {
            (1.0, current / ratio)
        };
        Self {
            x: (1.0 - width) / 2.0,
            y: (1.0 - height) / 2.0,
            width,
            height,
        }
    }

    fn turned_right(self) -> Self {
        Self {
            x: 1.0 - self.y - self.height,
            y: self.x,
            width: self.height,
            height: self.width,
        }
    }

    fn mirrored(self) -> Self {
        Self {
            x: 1.0 - self.x - self.width,
            ..self
        }
    }
}

/// Colour and light adjustments from -1 to 1, where 0 changes nothing.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Tone {
    /// Darker or brighter, keeping black and white.
    pub brightness: f32,
    /// Flatter or stronger differences between dark and bright.
    pub contrast: f32,
    /// Greyer or more colourful.
    pub saturation: f32,
    /// Bluer or more orange.
    pub warmth: f32,
    /// Crisper edges, from 0 to 1.
    pub sharpness: f32,
}

impl Tone {
    /// Whether colours stay as they are, ignoring sharpness.
    #[must_use]
    pub fn keeps_colors(self) -> bool {
        Self {
            sharpness: 0.0,
            ..self
        } == Self::default()
    }

    /// Adjusts one colour with channels from 0 to 1.
    ///
    /// The preview shader of the app contains the same formulas.
    #[must_use]
    pub fn apply(self, color: [f32; 3]) -> [f32; 3] {
        PreparedTone::new(self).apply(color)
    }
}

/// Precomputed constants for applying [`Tone`] across many pixels.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PreparedTone {
    gain: f32,
    contrast: f32,
    saturation_scale: f32,
    warmth_red: f32,
    warmth_blue: f32,
}

impl PreparedTone {
    pub(crate) fn new(tone: Tone) -> Self {
        Self {
            gain: (tone.brightness * 2.0).exp2(),
            contrast: tone.contrast,
            saturation_scale: 1.0 + tone.saturation,
            warmth_red: 1.0 + 0.2 * tone.warmth,
            warmth_blue: 1.0 - 0.2 * tone.warmth,
        }
    }

    fn curve(self, value: f32) -> f32 {
        let value = value.clamp(0.0, 1.0);
        let value = self.gain * value / (1.0 + (self.gain - 1.0) * value);
        if self.contrast >= 0.0 {
            let steep = value * value * (3.0 - 2.0 * value);
            value + (steep - value) * self.contrast
        } else {
            value + (0.5 - value) * self.contrast * -0.6
        }
    }

    pub(crate) fn apply(self, [red, green, blue]: [f32; 3]) -> [f32; 3] {
        let red = self.curve(red * self.warmth_red);
        let green = self.curve(green);
        let blue = self.curve(blue * self.warmth_blue);
        self.saturate([red, green, blue])
    }

    pub(crate) fn saturate(self, [red, green, blue]: [f32; 3]) -> [f32; 3] {
        let grey = 0.2126 * red + 0.7152 * green + 0.0722 * blue;
        [red, green, blue]
            .map(|value| (grey + (value - grey) * self.saturation_scale).clamp(0.0, 1.0))
    }

    pub(crate) fn byte_tables(self) -> [[f32; 256]; 3] {
        let scale = [self.warmth_red, 1.0, self.warmth_blue];
        std::array::from_fn(|channel| {
            let factor = scale[channel] / 255.0;
            std::array::from_fn(|value| {
                let value = u8::try_from(value).unwrap_or(u8::MAX);
                self.curve(f32::from(value) * factor)
            })
        })
    }
}

/// What is shown behind the subject of a photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[expect(clippy::exhaustive_enums, reason = "the app lists every choice")]
pub enum Background {
    /// The photo as it was taken.
    #[default]
    Original,
    /// Nothing, so other pictures can shine through.
    Transparent,
    /// A single colour.
    Color([u8; 3]),
}

/// Maps positions in the result to positions in the source, both from 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mapping {
    /// Source movement for a step along the width of the result.
    pub along_x: [f32; 2],
    /// Source movement for a step along the height of the result.
    pub along_y: [f32; 2],
    /// Source position of the top left corner of the result.
    pub origin: [f32; 2],
}

impl Mapping {
    /// Source position of a position in the result.
    #[must_use]
    pub fn at(self, x: f32, y: f32) -> [f32; 2] {
        [0, 1].map(|axis| self.origin[axis] + self.along_x[axis] * x + self.along_y[axis] * y)
    }
}

impl Edit {
    /// Turns the visible photo a quarter clockwise.
    #[must_use]
    pub fn turned_right(self) -> Self {
        let step = if self.mirrored { 3 } else { 1 };
        Self {
            turns: (self.turns + step) % 4,
            crop: self.crop.turned_right(),
            ..self
        }
    }

    /// Turns the visible photo a quarter counterclockwise.
    #[must_use]
    pub fn turned_left(self) -> Self {
        self.turned_right().turned_right().turned_right()
    }

    /// Mirrors the visible photo left to right.
    #[must_use]
    pub fn flipped_horizontally(self) -> Self {
        Self {
            mirrored: !self.mirrored,
            straighten: -self.straighten,
            crop: self.crop.mirrored(),
            ..self
        }
    }

    /// Mirrors the visible photo top to bottom.
    #[must_use]
    pub fn flipped_vertically(self) -> Self {
        self.turned_right().turned_right().flipped_horizontally()
    }

    /// Whether only quarter turns and mirroring change the photo.
    #[must_use]
    pub fn only_turns(self) -> bool {
        let upright = Self {
            turns: 0,
            mirrored: false,
            ..self
        };
        upright == Self::default()
    }

    /// Size of the whole photo after quarter turns.
    #[must_use]
    pub const fn frame(self, source: Size) -> Size {
        if self.turns % 2 == 1 {
            source.transposed()
        } else {
            source
        }
    }

    /// Size of the result before limiting the longest edge.
    #[must_use]
    pub fn cropped_size(self, source: Size) -> Size {
        let frame = self.frame(source);
        let part = |total: u32, share: f32| {
            pixels(f64::from(total) * f64::from(share)).clamp(1, total.max(1))
        };
        Size::new(
            part(frame.width, self.crop.width),
            part(frame.height, self.crop.height),
        )
    }

    /// Size of the saved photo.
    #[must_use]
    pub fn output_size(self, source: Size) -> Size {
        let size = self.cropped_size(source);
        self.longest_edge.map_or(size, |edge| {
            let edge = edge.max(1);
            size.fit_within(Size::new(edge, edge))
        })
    }

    /// Computes where the result takes its pixels from.
    ///
    /// Straightening enlarges the photo just enough to hide the empty corners.
    #[must_use]
    pub fn mapping(self, source: Size) -> Mapping {
        let frame = self.frame(source);
        let (width, height) = (real(frame.width.max(1)), real(frame.height.max(1)));
        let (sine, cosine) = self.straighten.to_radians().sin_cos();
        let zoom = {
            let (sine, cosine) = (sine.abs(), cosine.abs());
            (cosine + sine * height / width).max(cosine + sine * width / height)
        };
        let straightened = |x: f32, y: f32| {
            let (x, y) = ((x - 0.5) * width / zoom, (y - 0.5) * height / zoom);
            [
                (x * cosine + y * sine) / width + 0.5,
                (y * cosine - x * sine) / height + 0.5,
            ]
        };
        let source_at = |x: f32, y: f32| {
            let [x, y] = straightened(
                self.crop.x + x * self.crop.width,
                self.crop.y + y * self.crop.height,
            );
            let x = if self.mirrored { 1.0 - x } else { x };
            match self.turns % 4 {
                0 => [x, y],
                1 => [y, 1.0 - x],
                2 => [1.0 - x, 1.0 - y],
                _ => [1.0 - y, x],
            }
        };
        let origin = source_at(0.0, 0.0);
        let step = |end: [f32; 2]| [end[0] - origin[0], end[1] - origin[1]];
        Mapping {
            along_x: step(source_at(1.0, 0.0)),
            along_y: step(source_at(0.0, 1.0)),
            origin,
        }
    }

    /// Whether the result can be transparent.
    #[must_use]
    pub fn can_be_transparent(self, source: &Pixels) -> bool {
        match self.background {
            Background::Transparent => true,
            Background::Color(_) => false,
            Background::Original => !source.is_opaque(),
        }
    }
}

/// Undo and redo history of an edit.
#[derive(Debug, Clone, Default)]
pub struct History {
    current: Edit,
    past: Vec<Edit>,
    future: Vec<Edit>,
}

impl History {
    /// The edit as it is now.
    #[must_use]
    pub const fn current(&self) -> Edit {
        self.current
    }

    /// Changes the edit without a new undo step, for example while a slider moves.
    pub const fn preview(&mut self, edit: Edit) {
        self.current = edit;
    }

    /// Records a finished change that started from `before`.
    pub fn commit(&mut self, before: Edit) {
        if before != self.current {
            self.past.push(before);
            self.future.clear();
        }
    }

    /// Changes the edit as one undo step.
    pub fn apply(&mut self, edit: Edit) {
        let before = std::mem::replace(&mut self.current, edit);
        self.commit(before);
    }

    /// Goes one step back.
    pub fn undo(&mut self) {
        if let Some(edit) = self.past.pop() {
            self.future.push(std::mem::replace(&mut self.current, edit));
        }
    }

    /// Repeats the step that was undone last.
    pub fn redo(&mut self) {
        if let Some(edit) = self.future.pop() {
            self.past.push(std::mem::replace(&mut self.current, edit));
        }
    }

    /// Whether [`History::undo`] has an effect.
    #[must_use]
    pub const fn can_undo(&self) -> bool {
        !self.past.is_empty()
    }

    /// Whether [`History::redo`] has an effect.
    #[must_use]
    pub const fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(left: [f32; 2], right: [f32; 2]) -> bool {
        left.iter().zip(right).all(|(a, b)| (a - b).abs() < 1e-5)
    }

    #[test]
    fn mapping_should_be_the_identity_by_default() {
        let mapping = Edit::default().mapping(Size::new(300, 200));
        assert!(close(mapping.at(0.3, 0.8), [0.3, 0.8]), "{mapping:?}");
    }

    #[test]
    fn four_turns_should_restore_the_edit() {
        let edit = Edit {
            crop: Crop {
                x: 0.1,
                y: 0.2,
                width: 0.5,
                height: 0.25,
            },
            mirrored: true,
            ..Edit::default()
        };
        let turned = edit.turned_right().turned_left();
        assert!(
            turned.turns == edit.turns && (turned.crop.x - edit.crop.x).abs() < 1e-6,
            "turning right and left cancels out: {turned:?}"
        );
    }

    #[test]
    fn turning_should_keep_the_cropped_content() {
        let edit = Edit {
            crop: Crop {
                x: 0.0,
                y: 0.0,
                width: 0.25,
                height: 0.5,
            },
            ..Edit::default()
        };
        let size = Size::new(400, 200);
        let before = edit.mapping(size).at(0.0, 0.0);
        let after = edit.turned_right().mapping(size).at(1.0, 0.0);
        assert!(
            close(before, after),
            "the top left corner moves to the top right: {before:?} {after:?}"
        );
    }

    #[test]
    fn flipping_vertically_should_only_swap_top_and_bottom() {
        let mapping = Edit::default()
            .flipped_vertically()
            .mapping(Size::new(30, 20));
        assert!(close(mapping.at(0.2, 0.1), [0.2, 0.9]), "{mapping:?}");
    }

    #[test]
    fn straightening_should_never_show_empty_corners() {
        let edit = Edit {
            straighten: 17.0,
            ..Edit::default()
        };
        let mapping = edit.mapping(Size::new(1600, 900));
        let inside = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
            .iter()
            .flat_map(|(x, y)| mapping.at(*x, *y))
            .all(|value| (-1e-4..=1.0001).contains(&value));
        assert!(inside, "every corner stays within the photo: {mapping:?}");
    }

    #[test]
    fn output_size_should_follow_turns_crop_and_limit() {
        let edit = Edit {
            turns: 1,
            crop: Crop::centered(Size::new(3000, 4000), 1.0),
            longest_edge: Some(1000),
            ..Edit::default()
        };
        assert_eq!(
            edit.output_size(Size::new(4000, 3000)),
            Size::new(1000, 1000),
            "a square cut from the turned photo"
        );
    }

    #[test]
    fn tone_should_keep_black_and_white() {
        let tone = Tone {
            brightness: 0.8,
            contrast: 0.5,
            ..Tone::default()
        };
        assert_eq!(
            (tone.apply([0.0; 3]), tone.apply([1.0; 3])),
            ([0.0; 3], [1.0; 3]),
            "brightening does not clip"
        );
    }

    #[test]
    fn tone_should_remove_all_colour_at_the_lowest_saturation() {
        let tone = Tone {
            saturation: -1.0,
            ..Tone::default()
        };
        let [red, green, blue] = tone.apply([0.9, 0.2, 0.4]);
        assert!(
            (red - green).abs() < 1e-6 && (green - blue).abs() < 1e-6,
            "black and white"
        );
    }

    #[test]
    fn history_should_undo_and_redo_whole_gestures() {
        let mut history = History::default();
        let start = history.current();
        for turns in 1..=3 {
            history.preview(Edit { turns, ..start });
        }
        history.commit(start);
        history.undo();
        let undone = history.current();
        history.redo();
        assert_eq!(
            (undone, history.current().turns, history.can_undo()),
            (start, 3, true),
            "a slider movement is one step"
        );
    }
}
