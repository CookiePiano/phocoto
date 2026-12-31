use std::sync::atomic::{AtomicU8, Ordering};

use fast_image_resize as fir;
use image::RgbaImage;
use image::metadata::Orientation;
use rayon::prelude::*;

use crate::cast::{index, pixels};
use crate::{Error, Result};

/// Edge of the square L1-cache tile used for 90°/270° transposes.
const TURNED_TILE: usize = 32;
const OPACITY_UNKNOWN: u8 = 0;
const OPACITY_OPAQUE: u8 = 1;
const OPACITY_TRANSPARENT: u8 = 2;

/// Width and height in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Size {
    /// Horizontal extent.
    pub width: u32,
    /// Vertical extent.
    pub height: u32,
}

impl Size {
    /// Creates a size.
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Exchanges width and height.
    #[must_use]
    pub const fn transposed(self) -> Self {
        Self::new(self.height, self.width)
    }

    /// Number of pixels.
    #[must_use]
    pub fn area(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// Shrinks to fit into `bounds` while keeping the aspect ratio. Never grows.
    #[must_use]
    pub fn fit_within(self, bounds: Self) -> Self {
        if self.area() == 0 || bounds.area() == 0 {
            return Self::new(0, 0);
        }
        let scale = self.scale_to_fit(bounds).min(1.0);
        Self::new(
            pixels(f64::from(self.width) * scale).max(1),
            pixels(f64::from(self.height) * scale).max(1),
        )
    }

    /// Factor that makes this size just fit into `bounds`.
    #[must_use]
    pub fn scale_to_fit(self, bounds: Self) -> f64 {
        let horizontal = f64::from(bounds.width) / f64::from(self.width.max(1));
        let vertical = f64::from(bounds.height) / f64::from(self.height.max(1));
        horizontal.min(vertical)
    }
}

/// An 8-bit sRGB picture with straight alpha.
pub struct Pixels {
    size: Size,
    rgba: Vec<u8>,
    opacity: AtomicU8,
}

impl Clone for Pixels {
    fn clone(&self) -> Self {
        Self {
            size: self.size,
            rgba: self.rgba.clone(),
            opacity: AtomicU8::new(self.opacity.load(Ordering::Relaxed)),
        }
    }
}

impl PartialEq for Pixels {
    fn eq(&self, other: &Self) -> bool {
        self.size == other.size && self.rgba == other.rgba
    }
}

impl Eq for Pixels {}

impl std::fmt::Debug for Pixels {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Pixels")
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

fn checked_byte_len(size: Size) -> Option<usize> {
    index(size.width)
        .checked_mul(index(size.height))?
        .checked_mul(4)
}

impl Pixels {
    /// Wraps interleaved RGBA bytes. Returns `None` when the length is wrong.
    #[must_use]
    pub fn new(size: Size, rgba: Vec<u8>) -> Option<Self> {
        (checked_byte_len(size) == Some(rgba.len())).then(|| Self {
            size,
            rgba,
            opacity: AtomicU8::new(if size.area() == 0 {
                OPACITY_OPAQUE
            } else {
                OPACITY_UNKNOWN
            }),
        })
    }

    pub(crate) fn new_opaque(size: Size, rgba: Vec<u8>) -> Option<Self> {
        (checked_byte_len(size) == Some(rgba.len())).then(|| Self {
            size,
            rgba,
            opacity: AtomicU8::new(OPACITY_OPAQUE),
        })
    }

    /// Creates a picture filled with one colour.
    ///
    /// # Panics
    ///
    /// Panics when `size.width * size.height * 4` overflows `usize`.
    #[must_use]
    pub fn filled(size: Size, color: [u8; 4]) -> Self {
        let len = checked_byte_len(size).expect("image byte length overflows usize");
        let rgba = if color == [color[0]; 4] {
            vec![color[0]; len]
        } else {
            color.repeat(len / 4)
        };
        let opacity = if size.area() == 0 || color[3] == u8::MAX {
            OPACITY_OPAQUE
        } else {
            OPACITY_TRANSPARENT
        };
        Self {
            size,
            rgba,
            opacity: AtomicU8::new(opacity),
        }
    }

    /// Dimensions of the picture.
    #[must_use]
    pub const fn size(&self) -> Size {
        self.size
    }

    /// Interleaved RGBA bytes, row by row.
    #[must_use]
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// Mutable access to the interleaved RGBA bytes.
    pub fn rgba_mut(&mut self) -> &mut [u8] {
        self.opacity.store(OPACITY_UNKNOWN, Ordering::Relaxed);
        &mut self.rgba
    }

    pub(crate) fn rgba_mut_preserving_opacity(&mut self) -> &mut [u8] {
        &mut self.rgba
    }

    /// Gives up the buffer.
    #[must_use]
    pub fn into_rgba(self) -> Vec<u8> {
        self.rgba
    }

    /// Bytes of memory held by the pixels.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.rgba.len()
    }

    /// Whether every pixel is fully opaque.
    #[must_use]
    pub fn is_opaque(&self) -> bool {
        match self.opacity.load(Ordering::Relaxed) {
            OPACITY_OPAQUE => return true,
            OPACITY_TRANSPARENT => return false,
            _ => {}
        }
        let opaque = if self.rgba.len() >= 262_144 {
            self.rgba.par_chunks(16_384).all(|chunk| {
                chunk
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|pixel| pixel[3] == u8::MAX)
            })
        } else {
            self.rgba
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[3] == u8::MAX)
        };
        self.opacity.store(
            if opaque {
                OPACITY_OPAQUE
            } else {
                OPACITY_TRANSPARENT
            },
            Ordering::Relaxed,
        );
        opaque
    }

    /// Colour at a position inside the picture.
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.size.width || y >= self.size.height {
            return None;
        }
        let position = index(y) * index(self.size.width) + index(x);
        self.rgba.as_chunks::<4>().0.get(position).copied()
    }

    /// Resamples to exactly `size`.
    ///
    /// # Errors
    ///
    /// Fails only when either size is empty.
    pub fn resized(&self, size: Size) -> Result<Self> {
        if self.size.area() == 0 || size.area() == 0 {
            return Err(Error::Damaged("the picture is empty".to_owned()));
        }
        if size == self.size {
            return Ok(self.clone());
        }
        let whole = [self.size.width, self.size.height].map(f64::from);
        self.resized_part([0.0, 0.0, whole[0], whole[1]], size)
    }

    /// Resamples the rectangle `[left, top, width, height]` of the picture.
    ///
    /// # Errors
    ///
    /// Fails when the rectangle or `size` is empty, or when the rectangle
    /// reaches out of the picture.
    pub(crate) fn resized_part(
        &self,
        [left, top, width, height]: [f64; 4],
        size: Size,
    ) -> Result<Self> {
        let damaged = |error: &dyn std::error::Error| Error::Damaged(error.to_string());
        let source = fir::images::ImageRef::new(
            self.size.width,
            self.size.height,
            &self.rgba,
            fir::PixelType::U8x4,
        )
        .map_err(|error| damaged(&error))?;
        let mut target = fir::images::Image::new(size.width, size.height, fir::PixelType::U8x4);
        let is_opaque = self.is_opaque();
        let options = fir::ResizeOptions::new()
            .resize_alg(fir::ResizeAlg::Convolution(fir::FilterType::CatmullRom))
            .use_alpha(!is_opaque)
            .crop(left, top, width, height);
        fir::Resizer::new()
            .resize(&source, &mut target, &options)
            .map_err(|error| damaged(&error))?;
        Ok(Self {
            size,
            rgba: target.into_vec(),
            opacity: AtomicU8::new(if is_opaque {
                OPACITY_OPAQUE
            } else {
                OPACITY_UNKNOWN
            }),
        })
    }

    /// Resamples to a centred `edge x edge` square in one pass.
    ///
    /// # Errors
    ///
    /// Fails only when the picture or `edge` is empty.
    pub fn square_thumbnail(&self, edge: u32) -> Result<Self> {
        if self.size.area() == 0 || edge == 0 {
            return Err(Error::Damaged("the picture is empty".to_owned()));
        }
        let size = Size::new(edge, edge);
        if size == self.size {
            return Ok(self.clone());
        }
        let damaged = |error: &dyn std::error::Error| Error::Damaged(error.to_string());
        let source = fir::images::ImageRef::new(
            self.size.width,
            self.size.height,
            &self.rgba,
            fir::PixelType::U8x4,
        )
        .map_err(|error| damaged(&error))?;
        let mut target = fir::images::Image::new(edge, edge, fir::PixelType::U8x4);
        let is_opaque = self.is_opaque();
        let options = fir::ResizeOptions::new()
            .resize_alg(fir::ResizeAlg::Convolution(fir::FilterType::CatmullRom))
            .fit_into_destination(None)
            .use_alpha(!is_opaque);
        fir::Resizer::new()
            .resize(&source, &mut target, &options)
            .map_err(|error| damaged(&error))?;
        Ok(Self {
            size,
            rgba: target.into_vec(),
            opacity: AtomicU8::new(if is_opaque {
                OPACITY_OPAQUE
            } else {
                OPACITY_UNKNOWN
            }),
        })
    }

    /// Resamples to exactly `size` and releases the original.
    pub(crate) fn resized_owned(self, size: Size) -> Result<Self> {
        if self.size.area() == 0 || size.area() == 0 {
            return Err(Error::Damaged("the picture is empty".to_owned()));
        }
        if size == self.size {
            Ok(self)
        } else {
            self.resized(size)
        }
    }

    /// Shrinks to fit into `bounds`; smaller pictures are returned unchanged.
    ///
    /// # Errors
    ///
    /// Fails only when the picture or the bounds are empty.
    pub fn fitted(self, bounds: Size) -> Result<Self> {
        if self.size.area() == 0 || bounds.area() == 0 {
            return Err(Error::Damaged("the picture is empty".to_owned()));
        }
        let target = self.size.fit_within(bounds);
        self.resized_owned(target)
    }

    /// Applies the orientation stored by a camera.
    #[must_use]
    pub fn oriented(mut self, orientation: Orientation) -> Self {
        let (from_right, from_bottom, transposed) = match orientation {
            Orientation::NoTransforms => return self,
            Orientation::Rotate90 => (false, true, true),
            Orientation::Rotate180 => (true, true, false),
            Orientation::Rotate270 => (true, false, true),
            Orientation::FlipHorizontal => (true, false, false),
            Orientation::FlipVertical => (false, true, false),
            Orientation::Rotate90FlipH => (false, false, true),
            Orientation::Rotate270FlipH => (true, true, true),
        };
        let opacity = self.opacity.load(Ordering::Relaxed);
        if self.size.area() == 0 {
            return Self {
                size: if transposed {
                    self.size.transposed()
                } else {
                    self.size
                },
                rgba: self.rgba,
                opacity: AtomicU8::new(opacity),
            };
        }
        let (width, height) = (index(self.size.width), index(self.size.height));
        if !transposed {
            let target = self.rgba.as_chunks_mut::<4>().0;
            if from_bottom {
                let half = height / 2;
                let (top, rest) = target.split_at_mut(half * width);
                let (middle, bottom) = rest.split_at_mut((height % 2) * width);
                if from_right {
                    middle.reverse();
                    top.par_chunks_exact_mut(width)
                        .zip(bottom.par_chunks_exact_mut(width).rev())
                        .for_each(|(upper, lower)| {
                            for (a, b) in upper.iter_mut().zip(lower.iter_mut().rev()) {
                                std::mem::swap(a, b);
                            }
                        });
                } else {
                    top.par_chunks_exact_mut(width)
                        .zip(bottom.par_chunks_exact_mut(width).rev())
                        .for_each(|(upper, lower)| upper.swap_with_slice(lower));
                }
            } else {
                target
                    .par_chunks_exact_mut(width)
                    .for_each(<[[u8; 4]]>::reverse);
            }
            return Self {
                size: self.size,
                rgba: self.rgba,
                opacity: AtomicU8::new(opacity),
            };
        }
        let source = self.rgba.as_chunks::<4>().0;
        let mut rgba = vec![0; self.rgba.len()];
        let target = rgba.as_chunks_mut::<4>().0;
        let mirrored = |position: usize, length: usize, flip: bool| {
            if flip {
                length - 1 - position
            } else {
                position
            }
        };
        target
            .par_chunks_mut(TURNED_TILE * height)
            .enumerate()
            .for_each(|(block, rows)| {
                let y0 = block * TURNED_TILE;
                let bh = rows.len() / height;
                let mut tile = [[[0_u8; 4]; TURNED_TILE]; TURNED_TILE];
                for x0 in (0..height).step_by(TURNED_TILE) {
                    let bw = (height - x0).min(TURNED_TILE);
                    for dx in 0..bw {
                        let src_y = mirrored(x0 + dx, height, from_bottom);
                        let line = &source[src_y * width..][..width];
                        for (dy, tile_row) in tile[..bh].iter_mut().enumerate() {
                            tile_row[dx] = line[mirrored(y0 + dy, width, from_right)];
                        }
                    }
                    for (dy, tile_row) in tile[..bh].iter().enumerate() {
                        rows[dy * height + x0..][..bw].copy_from_slice(&tile_row[..bw]);
                    }
                }
            });
        Self {
            size: self.size.transposed(),
            rgba,
            opacity: AtomicU8::new(opacity),
        }
    }

    pub(crate) fn from_image(image: RgbaImage) -> Self {
        let size = Size::new(image.width(), image.height());
        Self {
            size,
            rgba: image.into_raw(),
            opacity: AtomicU8::new(if size.area() == 0 {
                OPACITY_OPAQUE
            } else {
                OPACITY_UNKNOWN
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_should_reject_a_buffer_of_the_wrong_length() {
        assert!(
            Pixels::new(Size::new(2, 2), vec![0; 15]).is_none(),
            "2x2 RGBA needs 16 bytes"
        );
    }

    #[test]
    fn fit_within_should_keep_the_aspect_ratio() {
        assert_eq!(
            Size::new(6000, 4000).fit_within(Size::new(1200, 1200)),
            Size::new(1200, 800),
            "the longer side decides"
        );
    }

    #[test]
    fn fit_within_should_never_enlarge() {
        let small = Size::new(30, 20);
        assert_eq!(small.fit_within(Size::new(1000, 1000)), small, "unchanged");
    }

    #[test]
    fn fit_within_should_never_become_empty() {
        assert_eq!(
            Size::new(10_000, 1).fit_within(Size::new(100, 100)),
            Size::new(100, 1),
            "extreme panoramas keep at least one row"
        );
    }

    #[test]
    fn oriented_should_rotate_clockwise() {
        let red = [255, 0, 0, 255];
        let blue = [0, 0, 255, 255];
        let row = Pixels::new(Size::new(2, 1), [red, blue].concat()).expect("valid");
        let turned = row.oriented(Orientation::Rotate90);
        assert_eq!(
            (turned.size(), turned.pixel(0, 0), turned.pixel(0, 1)),
            (Size::new(1, 2), Some(red), Some(blue)),
            "the left pixel moves to the top"
        );
    }

    #[test]
    fn resized_should_not_bleed_hidden_colours() {
        let picture = Pixels::new(
            Size::new(2, 1),
            [[255, 255, 255, 255], [255, 0, 0, 0]].concat(),
        )
        .expect("valid");
        let merged = picture.resized(Size::new(1, 1)).expect("resizable");
        let [red, green, blue, _] = merged.pixel(0, 0).expect("one pixel");
        assert!(
            red == green && green == blue,
            "the invisible red pixel must not tint the result: {merged:?}"
        );
    }

    #[test]
    fn new_should_reject_overflowing_dimensions() {
        assert!(
            Pixels::new(Size::new(0x8000_0000, 0x8000_0000), Vec::new()).is_none(),
            "wrapping usize byte length must be rejected"
        );
    }

    #[test]
    fn resized_should_reject_empty_pictures() {
        let empty = Pixels::new(Size::new(0, 0), Vec::new()).expect("empty");
        assert!(
            empty.resized(Size::new(0, 0)).is_err(),
            "empty pictures cannot be resized"
        );
    }

    #[test]
    fn square_thumbnail_should_center_crop_and_resize() {
        let mut rgba = Vec::with_capacity(6 * 2 * 4);
        for _ in 0..2 {
            for x in 0..6_u8 {
                let color = if (2..4).contains(&x) {
                    [200, 100, 50, 255]
                } else {
                    [0, 0, 0, 255]
                };
                rgba.extend_from_slice(&color);
            }
        }
        let picture = Pixels::new(Size::new(6, 2), rgba).expect("valid");
        let thumb = picture.square_thumbnail(2).expect("resizes");
        assert!(
            thumb.size() == Size::new(2, 2)
                && thumb.pixel(0, 0) == Some([200, 100, 50, 255])
                && picture.square_thumbnail(0).is_err(),
            "center 2x2 is preserved and zero edge is rejected: {thumb:?}"
        );
    }

    #[test]
    fn oriented_should_match_the_image_crate() {
        for size in [
            Size::new(37, 21),
            Size::new(16, 33),
            Size::new(65, 35),
            Size::new(1, 5),
            Size::new(5, 1),
        ] {
            let rgba = (0..size.area() * 4)
                .map(|value| u8::try_from(value * 7 % 251).expect("small"))
                .collect();
            let source = Pixels::new(size, rgba).expect("right length");
            for number in 1..=8 {
                let orientation = Orientation::from_exif(number).expect("valid");
                let image = RgbaImage::from_raw(size.width, size.height, source.rgba().to_vec())
                    .expect("right length");
                let mut expected = image::DynamicImage::ImageRgba8(image);
                expected.apply_orientation(orientation);
                assert!(
                    source.clone().oriented(orientation)
                        == Pixels::from_image(expected.into_rgba8()),
                    "{size:?} {orientation:?}"
                );
            }
        }
    }

    #[test]
    fn pixel_should_reject_y_at_or_past_height() {
        let picture = Pixels::filled(Size::new(2, 2), [1, 2, 3, 255]);
        assert_eq!(
            (
                picture.pixel(0, 2),
                picture.pixel(2, 0),
                picture.pixel(1, 1)
            ),
            (None, None, Some([1, 2, 3, 255])),
            "both x and y bounds are enforced"
        );
    }

    #[test]
    fn fit_within_and_fitted_should_handle_empty_sizes() {
        let empty_source = Size::new(0, 10).fit_within(Size::new(5, 5));
        let empty_bounds = Size::new(10, 10).fit_within(Size::new(0, 5));
        let picture = Pixels::filled(Size::new(4, 4), [9, 9, 9, 255]);
        assert!(
            empty_source == Size::new(0, 0)
                && empty_bounds == Size::new(0, 0)
                && matches!(picture.fitted(Size::new(0, 10)), Err(Error::Damaged(_))),
            "empty dimensions stay empty and fitted rejects empty bounds"
        );
    }

    #[test]
    fn is_opaque_should_cache_and_invalidate_on_rgba_mut() {
        let mut picture = Pixels::filled(Size::new(4, 4), [10, 20, 30, 255]);
        let before = picture.is_opaque();
        picture.rgba_mut()[3] = 0;
        let after = picture.is_opaque();
        assert_eq!(
            (before, after),
            (true, false),
            "mutating pixels invalidates cached opacity"
        );
    }
}
