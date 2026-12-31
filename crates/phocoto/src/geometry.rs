//! Places a photo on the screen. All lengths are physical pixels.

use phocoto_core::Size;

/// Largest magnification.
const MAX_ZOOM: f32 = 16.0;

/// Converts an image dimension for geometry.
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "image dimensions are far below 2^24, where f32 is exact"
)]
pub(crate) const fn real(value: u32) -> f32 {
    value as f32
}

/// Rounds a length to whole pixels, never below zero.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "float to integer casts saturate, which is the wanted behaviour"
)]
pub(crate) fn whole(value: f32) -> u32 {
    value.round().max(0.0) as u32
}

/// Rounds a count down for list positions.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "float to integer casts saturate, which is the wanted behaviour"
)]
pub(crate) fn count(value: f32) -> usize {
    value.floor().max(0.0) as usize
}

/// Converts a list position for geometry.
pub(crate) fn position(value: usize) -> f32 {
    real(u32::try_from(value).unwrap_or(u32::MAX))
}

/// A rectangle relative to the area that shows the photo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Rect {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) width: f32,
    pub(crate) height: f32,
}

/// How a photo is magnified.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) enum Zoom {
    /// The whole photo is visible, small photos are not enlarged.
    #[default]
    Fit,
    /// Screen pixels per photo pixel.
    Scale(f32),
}

/// The visible part of a photo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Camera {
    pub(crate) zoom: Zoom,
    /// Point of the photo in the middle of the screen, from 0 to 1.
    center: [f32; 2],
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            zoom: Zoom::Fit,
            center: [0.5; 2],
        }
    }
}

/// Magnification that makes the whole photo visible.
fn fit(photo: Size, view: [f32; 2]) -> f32 {
    let horizontal = view[0] / real(photo.width.max(1));
    let vertical = view[1] / real(photo.height.max(1));
    horizontal.min(vertical).clamp(1e-4, 1.0)
}

impl Camera {
    /// Current screen pixels per photo pixel.
    pub(crate) fn scale(self, photo: Size, view: [f32; 2]) -> f32 {
        match self.zoom {
            Zoom::Fit => fit(photo, view),
            Zoom::Scale(scale) => scale,
        }
    }

    /// Where the photo is drawn. Sharp because it starts on a whole pixel.
    pub(crate) fn placement(self, photo: Size, view: [f32; 2]) -> Rect {
        let scale = self.scale(photo, view);
        let size = [real(photo.width) * scale, real(photo.height) * scale].map(f32::round);
        let start = |axis: usize| {
            if size[axis] <= view[axis] {
                (view[axis] - size[axis]) / 2.0
            } else {
                (view[axis] / 2.0 - self.center[axis] * size[axis])
                    .clamp(view[axis] - size[axis], 0.0)
            }
        };
        Rect {
            x: start(0).round(),
            y: start(1).round(),
            width: size[0].max(1.0),
            height: size[1].max(1.0),
        }
    }

    /// Magnifies while the point under the cursor stays in place.
    pub(crate) fn zoomed(self, photo: Size, view: [f32; 2], cursor: [f32; 2], factor: f32) -> Self {
        let smallest = fit(photo, view);
        let scale = self.scale(photo, view) * factor;
        if scale <= smallest * 1.001 {
            return Self::default();
        }
        let scale = scale.min(MAX_ZOOM);
        let before = self.placement(photo, view);
        let under_cursor = [
            (cursor[0] - before.x) / before.width,
            (cursor[1] - before.y) / before.height,
        ];
        let size = [real(photo.width) * scale, real(photo.height) * scale];
        let center = std::array::from_fn(|axis| {
            under_cursor[axis].clamp(0.0, 1.0) + (view[axis] / 2.0 - cursor[axis]) / size[axis]
        });
        Self {
            zoom: Zoom::Scale(scale),
            center,
        }
        .limited(photo, view)
    }

    /// Moves the photo by a distance on the screen.
    pub(crate) fn moved(self, photo: Size, view: [f32; 2], distance: [f32; 2]) -> Self {
        let place = self.placement(photo, view);
        Self {
            center: [
                self.center[0] - distance[0] / place.width,
                self.center[1] - distance[1] / place.height,
            ],
            ..self
        }
        .limited(photo, view)
    }

    /// Prevents moving further than the edges of the photo.
    fn limited(self, photo: Size, view: [f32; 2]) -> Self {
        let place = self.placement(photo, view);
        let size = [place.width, place.height];
        let center = std::array::from_fn(|axis| {
            let half = view[axis] / 2.0 / size[axis];
            if half >= 0.5 {
                0.5
            } else {
                self.center[axis].clamp(half, 1.0 - half)
            }
        });
        Self { center, ..self }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHOTO: Size = Size::new(4000, 2000);
    const VIEW: [f32; 2] = [1000.0, 1000.0];

    #[test]
    fn placement_should_center_the_whole_photo() {
        assert_eq!(
            Camera::default().placement(PHOTO, VIEW),
            Rect {
                x: 0.0,
                y: 250.0,
                width: 1000.0,
                height: 500.0
            },
            "bars above and below"
        );
    }

    #[test]
    fn placement_should_not_enlarge_small_photos() {
        let place = Camera::default().placement(Size::new(100, 50), VIEW);
        assert_eq!((place.width, place.height), (100.0, 50.0), "actual size");
    }

    #[test]
    fn zoomed_should_keep_the_point_under_the_cursor() {
        let cursor = [300.0, 400.0];
        let share = |camera: Camera| {
            let place = camera.placement(PHOTO, VIEW);
            [
                (cursor[0] - place.x) / place.width,
                (cursor[1] - place.y) / place.height,
            ]
        };
        let camera = Camera::default().zoomed(PHOTO, VIEW, cursor, 4.0);
        let (before, after) = (share(Camera::default()), share(camera));
        assert!(
            before.iter().zip(after).all(|(a, b)| (a - b).abs() < 0.002),
            "{before:?} {after:?}"
        );
    }

    #[test]
    fn zooming_out_should_end_at_fit() {
        let camera = Camera::default()
            .zoomed(PHOTO, VIEW, [0.0; 2], 3.0)
            .zoomed(PHOTO, VIEW, [0.0; 2], 0.1);
        assert_eq!(camera, Camera::default(), "never smaller than the window");
    }

    #[test]
    fn moved_should_stop_at_the_edge() {
        let camera = Camera::default()
            .zoomed(PHOTO, VIEW, [500.0; 2], 4.0)
            .moved(PHOTO, VIEW, [1e6, 0.0]);
        assert!(
            camera.placement(PHOTO, VIEW).x.abs() < 1.0,
            "the left edge stays at the left of the window"
        );
    }
}
