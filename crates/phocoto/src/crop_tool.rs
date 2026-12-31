//! Lets the user drag a frame over the photo to choose what to keep.

use std::cell::Cell;

use iced::advanced::mouse;
use iced::widget::canvas::{self, Action, Geometry, Path, Stroke};
use iced::{Color, Event, Point, Rectangle, Renderer, Size as Extent, Theme, Vector};
use phocoto_core::Size;
use phocoto_core::edit::Crop;

use crate::geometry::{Camera, Rect, position, real};

/// Smallest width and height of the frame as a share of the photo.
const SMALLEST: f32 = 0.04;
/// Space around the photo, so that the frame can be grabbed from outside too.
pub(crate) const MARGIN: f32 = 24.0;
/// Distance at which a corner can be grabbed, in logical pixels.
const REACH: f32 = 22.0;

/// A part of the frame. The numbers are -1, 0 or 1 for each direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Grip {
    x: i8,
    y: i8,
}

impl Grip {
    const INSIDE: Self = Self { x: 0, y: 0 };
}

/// Whether the shape of the frame may change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    Free,
    Locked,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Message {
    Changed(Crop),
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CacheKey {
    crop: [u32; 4],
    size: Size,
    bounds: [u32; 2],
    scale: u32,
    accent: [u32; 4],
}

/// Keeps the crop overlay geometry between frames when nothing changed.
#[derive(Debug, Default)]
pub(crate) struct CropCache {
    geometry: canvas::Cache,
    key: Cell<Option<CacheKey>>,
}

/// The overlay for a photo of the given size.
#[derive(Debug)]
pub(crate) struct CropTool<'a> {
    pub(crate) crop: Crop,
    pub(crate) size: Size,
    pub(crate) shape: Shape,
    pub(crate) scale_factor: f32,
    pub(crate) cache: &'a CropCache,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Drag {
    grip: Grip,
    origin: Point,
    start: Crop,
}

impl CropTool<'_> {
    /// Where the photo is drawn, in logical pixels.
    fn place(&self, bounds: Rectangle) -> Rect {
        let view = [bounds.width, bounds.height]
            .map(|length| (length - 2.0 * MARGIN).max(1.0) * self.scale_factor);
        let place = Camera::default().placement(self.size, view);
        Rect {
            x: MARGIN + place.x / self.scale_factor,
            y: MARGIN + place.y / self.scale_factor,
            width: place.width / self.scale_factor,
            height: place.height / self.scale_factor,
        }
    }

    fn frame(&self, bounds: Rectangle) -> Rectangle {
        let place = self.place(bounds);
        Rectangle {
            x: place.x + self.crop.x * place.width,
            y: place.y + self.crop.y * place.height,
            width: self.crop.width * place.width,
            height: self.crop.height * place.height,
        }
    }

    fn grip(&self, bounds: Rectangle, at: Point) -> Option<Grip> {
        let frame = self.frame(bounds);
        let near = |value: f32, start: f32, length: f32| {
            let reach = REACH.min(length / 3.0);
            match value - start {
                distance if distance.abs() <= reach => -1,
                distance if (distance - length).abs() <= reach => 1,
                _ => 0,
            }
        };
        let grip = Grip {
            x: near(at.x, frame.x, frame.width),
            y: near(at.y, frame.y, frame.height),
        };
        let side = (grip.x == 0) != (grip.y == 0);
        let grip = if side && self.shape == Shape::Locked {
            Grip::INSIDE
        } else {
            grip
        };
        let around = frame.expand(REACH);
        (around.contains(at) && (grip != Grip::INSIDE || frame.contains(at))).then_some(grip)
    }
}

/// Moves or resizes the frame by a distance given as shares of the photo.
///
/// Rounding can make a frame a little larger than the photo, and frames of
/// panoramas can be narrower than [`SMALLEST`], so no limit may cross another.
fn dragged(start: Crop, grip: Grip, distance: [f32; 2], shape: Shape) -> Crop {
    if grip == Grip::INSIDE {
        return Crop {
            x: (start.x + distance[0]).clamp(0.0, (1.0 - start.width).max(0.0)),
            y: (start.y + distance[1]).clamp(0.0, (1.0 - start.height).max(0.0)),
            ..start
        };
    }
    let stretch = |from: f32, length: f32, side: i8, distance: f32| {
        let end = from + length;
        match side {
            -1 => ((from + distance).clamp(0.0, (end - SMALLEST).max(0.0)), end),
            1 => (
                from,
                (end + distance).clamp((from + SMALLEST).min(1.0), 1.0),
            ),
            _ => (from, end),
        }
    };
    let (left, right) = stretch(start.x, start.width, grip.x, distance[0]);
    let (top, bottom) = stretch(start.y, start.height, grip.y, distance[1]);
    if shape == Shape::Free {
        return Crop {
            x: left,
            y: top,
            width: right - left,
            height: bottom - top,
        };
    }
    let ratio = start.width / start.height.max(f32::EPSILON);
    let (end_x, end_y) = (start.x + start.width, start.y + start.height);
    let room = [
        if grip.x < 0 { end_x } else { 1.0 - start.x },
        if grip.y < 0 { end_y } else { 1.0 - start.y },
    ];
    let min_width = if ratio >= 1.0 {
        SMALLEST
    } else {
        SMALLEST * ratio
    };
    let max_width = room[0].min(room[1] * ratio);
    let horizontal = start.width + f32::from(grip.x) * distance[0];
    let vertical = (start.height + f32::from(grip.y) * distance[1]) * ratio;
    let wanted = if (horizontal - start.width).abs() >= (vertical - start.width).abs() {
        horizontal
    } else {
        vertical
    };
    let width = wanted.clamp(min_width.min(max_width), max_width);
    let height = (width / ratio).min(room[1]);
    Crop {
        x: if grip.x < 0 { end_x - width } else { start.x },
        y: if grip.y < 0 { end_y - height } else { start.y },
        width,
        height,
    }
}

impl canvas::Program<Message> for CropTool<'_> {
    type State = Option<Drag>;

    fn update(
        &self,
        state: &mut Self::State,
        event: &Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<Action<Message>> {
        if let Event::Window(iced::window::Event::Unfocused) = event {
            return state.take().map(|_| Action::publish(Message::Done));
        }
        let Event::Mouse(event) = event else {
            return None;
        };
        match event {
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let at = cursor.position_in(bounds)?;
                *state = Some(Drag {
                    grip: self.grip(bounds, at)?,
                    origin: cursor.position()?,
                    start: self.crop,
                });
                Some(Action::capture())
            }
            mouse::Event::CursorMoved { position } => {
                let drag = (*state)?;
                let place = self.place(bounds);
                let distance = [
                    (position.x - drag.origin.x) / place.width,
                    (position.y - drag.origin.y) / place.height,
                ];
                let crop = dragged(drag.start, drag.grip, distance, self.shape);
                Some(Action::publish(Message::Changed(crop)).and_capture())
            }
            mouse::Event::ButtonReleased(mouse::Button::Left) => state
                .take()
                .map(|_| Action::publish(Message::Done).and_capture()),
            _ => None,
        }
    }

    fn draw(
        &self,
        _state: &Self::State,
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let accent = theme.palette().primary;
        let key = CacheKey {
            crop: [
                self.crop.x.to_bits(),
                self.crop.y.to_bits(),
                self.crop.width.to_bits(),
                self.crop.height.to_bits(),
            ],
            size: self.size,
            bounds: [bounds.width.to_bits(), bounds.height.to_bits()],
            scale: self.scale_factor.to_bits(),
            accent: [
                accent.r.to_bits(),
                accent.g.to_bits(),
                accent.b.to_bits(),
                accent.a.to_bits(),
            ],
        };
        if self.cache.key.get() != Some(key) {
            self.cache.geometry.clear();
            self.cache.key.set(Some(key));
        }
        let geometry = self.cache.geometry.draw(renderer, bounds.size(), |canvas| {
            let place = self.place(bounds);
            let frame = self.frame(bounds);
            let shade = Color::from_rgba(0.0, 0.0, 0.0, 0.55);
            let (right, bottom) = (place.x + place.width, place.y + place.height);
            for (x, y, width, height) in [
                (place.x, place.y, place.width, frame.y - place.y),
                (
                    place.x,
                    frame.y + frame.height,
                    place.width,
                    bottom - frame.y - frame.height,
                ),
                (place.x, frame.y, frame.x - place.x, frame.height),
                (
                    frame.x + frame.width,
                    frame.y,
                    right - frame.x - frame.width,
                    frame.height,
                ),
            ] {
                let area = Extent::new(width.max(0.0), height.max(0.0));
                canvas.fill_rectangle(Point::new(x, y), area, shade);
            }

            let thin = Stroke::default()
                .with_color(Color::from_rgba(1.0, 1.0, 1.0, 0.45))
                .with_width(1.0);
            for third in 1..3 {
                let part = position(third) / 3.0;
                let (x, y) = (frame.x + frame.width * part, frame.y + frame.height * part);
                canvas.stroke(
                    &Path::line(
                        Point::new(x, frame.y),
                        Point::new(x, frame.y + frame.height),
                    ),
                    thin,
                );
                canvas.stroke(
                    &Path::line(Point::new(frame.x, y), Point::new(frame.x + frame.width, y)),
                    thin,
                );
            }
            let line = Stroke::default().with_color(accent).with_width(1.5);
            canvas.stroke_rectangle(frame.position(), frame.size(), line);

            let thick = Stroke::default().with_color(accent).with_width(5.0);
            let arm = 20.0_f32.min(frame.width / 3.0).min(frame.height / 3.0);
            for (x, across) in [(frame.x, arm), (frame.x + frame.width, -arm)] {
                for (y, down) in [(frame.y, arm), (frame.y + frame.height, -arm)] {
                    let corner = Point::new(x, y);
                    let path = Path::new(|builder| {
                        builder.move_to(corner + Vector::new(across, 0.0));
                        builder.line_to(corner);
                        builder.line_to(corner + Vector::new(0.0, down));
                    });
                    canvas.stroke(&path, thick);
                }
            }
        });
        vec![geometry]
    }

    fn mouse_interaction(
        &self,
        state: &Self::State,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> mouse::Interaction {
        let grip = state
            .map(|drag| drag.grip)
            .or_else(|| self.grip(bounds, cursor.position_in(bounds)?));
        match grip {
            None => mouse::Interaction::default(),
            Some(Grip::INSIDE) if state.is_some() => mouse::Interaction::Grabbing,
            Some(Grip::INSIDE) => mouse::Interaction::Grab,
            Some(Grip { x: 0, .. }) => mouse::Interaction::ResizingVertically,
            Some(Grip { y: 0, .. }) => mouse::Interaction::ResizingHorizontally,
            Some(Grip { x, y }) if x == y => mouse::Interaction::ResizingDiagonallyDown,
            Some(_) => mouse::Interaction::ResizingDiagonallyUp,
        }
    }
}

/// Ratio of width to height of a photo.
pub(crate) fn ratio(size: Size) -> f32 {
    real(size.width.max(1)) / real(size.height.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: Crop = Crop {
        x: 0.2,
        y: 0.2,
        width: 0.4,
        height: 0.2,
    };

    fn is_inside(crop: Crop) -> bool {
        crop.x >= -1e-5
            && crop.y >= -1e-5
            && crop.x + crop.width <= 1.0 + 1e-5
            && crop.y + crop.height <= 1.0 + 1e-5
    }

    #[test]
    fn a_corner_should_be_easy_to_grab_from_outside() {
        let cache = CropCache::default();
        let tool = CropTool {
            crop: Crop::FULL,
            size: Size::new(400, 200),
            shape: Shape::Free,
            scale_factor: 1.0,
            cache: &cache,
        };
        let bounds = Rectangle::with_size(Extent::new(448.0, 248.0));
        let grips = [(14.0, 16.0), (434.0, 232.0), (224.0, 124.0), (224.0, 12.0)]
            .map(|(x, y)| tool.grip(bounds, Point::new(x, y)));
        assert_eq!(
            grips,
            [
                Some(Grip { x: -1, y: -1 }),
                Some(Grip { x: 1, y: 1 }),
                Some(Grip::INSIDE),
                Some(Grip { x: 0, y: -1 }),
            ],
            "corners and sides include the margin"
        );
    }

    #[test]
    fn dragging_the_inside_should_move_the_frame_within_the_photo() {
        let moved = dragged(START, Grip::INSIDE, [5.0, -5.0], Shape::Free);
        assert_eq!(
            moved,
            Crop {
                x: 0.6,
                y: 0.0,
                ..START
            },
            "same size, in the top right corner"
        );
    }

    #[test]
    fn dragging_a_corner_should_leave_the_opposite_corner() {
        let crop = dragged(START, Grip { x: -1, y: -1 }, [0.1, 0.1], Shape::Free);
        assert!(
            (crop.x + crop.width - 0.6).abs() < 1e-6 && (crop.y + crop.height - 0.4).abs() < 1e-6,
            "{crop:?}"
        );
    }

    #[test]
    fn a_locked_frame_should_keep_its_shape_at_every_corner() {
        for x in [-1, 1] {
            for y in [-1, 1] {
                for distance in [[2.0, 0.1], [-2.0, 0.3], [0.1, -2.0], [0.05, 2.0]] {
                    let crop = dragged(START, Grip { x, y }, distance, Shape::Locked);
                    assert!(
                        (crop.width / crop.height - 2.0).abs() < 1e-3 && is_inside(crop),
                        "{x} {y} {distance:?}: {crop:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_frame_should_never_collapse() {
        let crop = dragged(START, Grip { x: 1, y: 1 }, [-3.0, -3.0], Shape::Free);
        assert!(
            crop.width >= SMALLEST * 0.99 && crop.height >= SMALLEST * 0.99,
            "{crop:?}"
        );
    }

    #[test]
    fn any_sequence_of_drags_should_stay_inside_the_photo() {
        let mut state = 1_u32;
        let mut random = move |span: f32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (real(state >> 16) / 65_535.0 - 0.5) * span
        };
        let frames = [(3000, 2000), (1080, 1920), (20_000, 500), (400, 12_000)];
        for (width, height) in frames {
            let frame = Size::new(width, height);
            for ratio in [1.0, 4.0 / 3.0, 3.0 / 4.0, 16.0 / 9.0, 9.0 / 16.0] {
                for shape in [Shape::Free, Shape::Locked] {
                    let mut crop = Crop::centered(frame, ratio);
                    for step in 0..4000_u32 {
                        let side = |number: u32| i8::try_from(number % 3).expect("small") - 1;
                        let grip = Grip {
                            x: side(step),
                            y: side(step / 3),
                        };
                        if shape == Shape::Locked && (grip.x == 0) != (grip.y == 0) {
                            continue;
                        }
                        crop = dragged(crop, grip, [random(2.4), random(2.4)], shape);
                        assert!(is_inside(crop), "{frame:?} {ratio} {shape:?}: {crop:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_locked_frame_should_resize_on_panoramas_and_single_axis_inward_drags() {
        let start = Crop::centered(Size::new(4000, 100), 1.0);
        let shrunk = dragged(start, Grip { x: 1, y: 1 }, [0.0, -0.5], Shape::Locked);
        let grown = dragged(shrunk, Grip { x: 1, y: 1 }, [0.0, 0.4], Shape::Locked);
        let inward = dragged(START, Grip { x: 1, y: 1 }, [-0.15, 0.0], Shape::Locked);
        assert!(
            shrunk.height < 0.7
                && shrunk.width < start.width
                && grown.height > shrunk.height
                && inward.width < START.width - 0.1
                && (inward.width / inward.height - 2.0).abs() < 1e-3,
            "panorama: {start:?} -> {shrunk:?} -> {grown:?}, inward: {inward:?}"
        );
    }
}
