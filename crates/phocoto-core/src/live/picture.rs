//! Turns decoded video pictures into sRGB pixels.

use std::sync::LazyLock;

use fast_image_resize::images::{Image, ImageRef, TypedImage, TypedImageRef};
use fast_image_resize::pixels::U16;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use rayon::prelude::*;

use crate::cast::{byte, index, step};
use crate::{Error, Pixels, Result, Size};

/// Sample storage for one plane of a decoded video frame.
#[derive(Debug, Clone)]
#[cfg_attr(
    all(not(feature = "heif"), not(test)),
    expect(dead_code, reason = "video decoders require the heif feature")
)]
pub(super) enum PlaneSamples {
    U8(Vec<u8>),
    U16(Vec<U16>),
}

/// One of the three components of a picture.
#[derive(Debug, Clone)]
pub(super) struct Plane {
    pub(super) size: Size,
    pub(super) samples: PlaneSamples,
}

/// Which numbers stand for black and white.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Range {
    Full,
    Limited,
}

impl From<bool> for Range {
    fn from(is_full: bool) -> Self {
        if is_full { Self::Full } else { Self::Limited }
    }
}

/// A decoded picture: brightness and two colour differences.
#[derive(Debug, Clone)]
pub(super) struct Planes {
    pub(super) parts: [Plane; 3],
    /// Bits per sample.
    pub(super) depth: u8,
    pub(super) range: Range,
    /// How colours became differences, with the numbers of ITU-T H.273.
    pub(super) matrix: u16,
}

type Mix = [[f32; 3]; 3];

/// Linear Display P3 to linear sRGB.
const FROM_DISPLAY_P3: Mix = [
    [1.224_94, -0.224_94, 0.0],
    [-0.042_057, 1.042_057, 0.0],
    [-0.019_638, -0.078_636, 1.098_274],
];
/// Linear BT.2020 to linear sRGB.
const FROM_BT2020: Mix = [
    [1.660_491, -0.587_641, -0.072_85],
    [-0.124_55, 1.132_9, -0.008_35],
    [-0.018_151, -0.100_579, 1.118_73],
];

/// The amount of light for evenly spaced sRGB values.
static LINEAR_SRGB: LazyLock<[f32; 1024]> = LazyLock::new(|| {
    // Phones label movies with the curve of BT.709, but the photo next to
    // them only looks the same when both are read with the curve of sRGB.
    std::array::from_fn(|position| {
        let value = f32::from(u16::try_from(position).unwrap_or(1023)) / 1023.0;
        if value <= 0.040_45 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    })
});

/// The sRGB value for evenly spaced amounts of light.
static ENCODED_SRGB: LazyLock<[u8; 8192]> = LazyLock::new(|| {
    std::array::from_fn(|position| {
        let light = f32::from(u16::try_from(position).unwrap_or(8191)) / 8191.0;
        byte(if light <= 0.003_130_8 {
            light * 12.92 * 255.0
        } else {
            (1.055 * light.powf(1.0 / 2.4) - 0.055) * 255.0
        })
    })
});

/// Converts colours to sRGB.
#[derive(Debug)]
pub(super) struct Look {
    mix: Option<Mix>,
}

impl Look {
    /// Prepares the conversion from the colour space with this number in
    /// ITU-T H.273.
    pub(super) const fn new(primaries: u16) -> Self {
        Self {
            mix: match primaries {
                9 => Some(FROM_BT2020),
                11 | 12 => Some(FROM_DISPLAY_P3),
                _ => None,
            },
        }
    }

    /// Resamples a picture to `size`, cutting off what does not fit its shape.
    pub(super) fn apply(&self, picture: &Planes, size: Size) -> Result<Pixels> {
        let [brightness, blue, red] = &picture.parts;
        let ((brightness, blue), red) = rayon::join(
            || rayon::join(|| brightness.resized(size), || blue.resized(size)),
            || red.resized(size),
        );
        let (brightness, blue, red) = (brightness?, blue?, red?);
        let width = index(size.width);
        let byte_len = width
            .checked_mul(index(size.height))
            .and_then(|count| count.checked_mul(4))
            .ok_or_else(|| Error::Damaged("invalid frame size".to_owned()))?;
        let mut rgba = vec![0_u8; byte_len];
        let decode = picture.decoding();
        match (brightness.as_slice(), blue.as_slice(), red.as_slice()) {
            (PlaneSlice::U8(ys), PlaneSlice::U8(us), PlaneSlice::U8(vs)) => {
                rgba.par_chunks_exact_mut(width * 4)
                    .zip(ys.par_chunks_exact(width))
                    .zip(us.par_chunks_exact(width))
                    .zip(vs.par_chunks_exact(width))
                    .for_each(|(((out, y_row), u_row), v_row)| {
                        let samples = y_row.iter().zip(u_row).zip(v_row);
                        for (out, ((&y, &u), &v)) in
                            out.as_chunks_mut::<4>().0.iter_mut().zip(samples)
                        {
                            let color = decode.color([f32::from(y), f32::from(u), f32::from(v)]);
                            let [red, green, blue] = self.convert(color);
                            *out = [red, green, blue, 255];
                        }
                    });
            }
            (PlaneSlice::U16(ys), PlaneSlice::U16(us), PlaneSlice::U16(vs)) => {
                rgba.par_chunks_exact_mut(width * 4)
                    .zip(ys.par_chunks_exact(width))
                    .zip(us.par_chunks_exact(width))
                    .zip(vs.par_chunks_exact(width))
                    .for_each(|(((out, y_row), u_row), v_row)| {
                        let samples = y_row.iter().zip(u_row).zip(v_row);
                        for (out, ((y, u), v)) in out.as_chunks_mut::<4>().0.iter_mut().zip(samples)
                        {
                            let color = decode.color([y.0, u.0, v.0].map(f32::from));
                            let [red, green, blue] = self.convert(color);
                            *out = [red, green, blue, 255];
                        }
                    });
            }
            (ys, us, vs) => {
                rgba.par_chunks_exact_mut(width * 4)
                    .enumerate()
                    .for_each(|(row_index, out)| {
                        let start = row_index * width;
                        for (x, pixel) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                            let pos = start + x;
                            let color = decode.color([ys.at(pos), us.at(pos), vs.at(pos)]);
                            let [red, green, blue] = self.convert(color);
                            *pixel = [red, green, blue, 255];
                        }
                    });
            }
        }
        Pixels::new_opaque(size, rgba)
            .ok_or_else(|| Error::Damaged("invalid frame size".to_owned()))
    }

    /// Converts a colour whose parts go from 0 to 1.
    fn convert(&self, color: [f32; 3]) -> [u8; 3] {
        let Some(mix) = &self.mix else {
            return color.map(|value| byte(value * 255.0));
        };
        let linear = &*LINEAR_SRGB;
        let encoded = &*ENCODED_SRGB;
        let light = color.map(|value| linear[step(value, 1023)]);
        mix.map(|row| {
            let light = row[0] * light[0] + row[1] * light[1] + row[2] * light[2];
            encoded[step(light, 8191)]
        })
    }
}

enum ResizedPlane<'a> {
    BorrowedU8(&'a [u8]),
    OwnedU8(Image<'static>),
    BorrowedU16(&'a [U16]),
    OwnedU16(TypedImage<'static, U16>),
}

#[derive(Clone, Copy)]
enum PlaneSlice<'a> {
    U8(&'a [u8]),
    U16(&'a [U16]),
}

impl PlaneSlice<'_> {
    fn at(self, position: usize) -> f32 {
        match self {
            Self::U8(values) => f32::from(values[position]),
            Self::U16(values) => f32::from(values[position].0),
        }
    }
}

impl ResizedPlane<'_> {
    fn as_slice(&self) -> PlaneSlice<'_> {
        match self {
            Self::BorrowedU8(values) => PlaneSlice::U8(values),
            Self::OwnedU8(image) => PlaneSlice::U8(image.buffer()),
            Self::BorrowedU16(values) => PlaneSlice::U16(values),
            Self::OwnedU16(image) => PlaneSlice::U16(image.pixels()),
        }
    }
}

impl Plane {
    fn resized(&self, size: Size) -> Result<ResizedPlane<'_>> {
        let damaged = |error: &dyn std::error::Error| Error::Damaged(error.to_string());
        if size.area() == 0 {
            return Err(Error::Damaged("the picture is empty".to_owned()));
        }
        let expected = usize::try_from(size.area())
            .map_err(|_| Error::Damaged("invalid frame size".to_owned()))?;
        match &self.samples {
            PlaneSamples::U8(samples) => {
                if self.size == size && samples.len() == expected {
                    return Ok(ResizedPlane::BorrowedU8(samples));
                }
                let source =
                    ImageRef::new(self.size.width, self.size.height, samples, PixelType::U8)
                        .map_err(|error| damaged(&error))?;
                let mut target = Image::new(size.width, size.height, PixelType::U8);
                let options = ResizeOptions::new()
                    .resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom))
                    .fit_into_destination(None);
                Resizer::new()
                    .resize(&source, &mut target, &options)
                    .map_err(|error| damaged(&error))?;
                Ok(ResizedPlane::OwnedU8(target))
            }
            PlaneSamples::U16(samples) => {
                if self.size == size && samples.len() == expected {
                    return Ok(ResizedPlane::BorrowedU16(samples));
                }
                let source = TypedImageRef::new(self.size.width, self.size.height, samples)
                    .map_err(|error| damaged(&error))?;
                let mut target = TypedImage::new(size.width, size.height);
                let options = ResizeOptions::new()
                    .resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom))
                    .fit_into_destination(None);
                Resizer::new()
                    .resize_typed(&source, &mut target, &options)
                    .map_err(|error| damaged(&error))?;
                Ok(ResizedPlane::OwnedU16(target))
            }
        }
    }
}

/// How samples become red, green and blue.
#[derive(Debug, Clone, Copy)]
struct Decoding {
    black: f32,
    brightness: f32,
    middle: f32,
    difference: f32,
    /// Share of red and blue in the brightness.
    shares: [f32; 2],
}

impl Planes {
    fn decoding(&self) -> Decoding {
        let unit = f32::from(1_u16 << self.depth.clamp(8, 15).saturating_sub(8));
        let largest = 256.0 * unit - 1.0;
        let (black, brightness, difference) = match self.range {
            Range::Full => (0.0, largest, largest),
            Range::Limited => (16.0 * unit, 219.0 * unit, 224.0 * unit),
        };
        Decoding {
            black,
            brightness: brightness.recip(),
            middle: 128.0 * unit,
            difference: difference.recip(),
            shares: match self.matrix {
                5 | 6 => [0.299, 0.114],
                9 | 10 => [0.262_7, 0.059_3],
                _ => [0.212_6, 0.072_2],
            },
        }
    }
}

impl Decoding {
    fn color(&self, [y, u, v]: [f32; 3]) -> [f32; 3] {
        let [red_share, blue_share] = self.shares;
        let y = (y - self.black) * self.brightness;
        let blue = y + (u - self.middle) * self.difference * 2.0 * (1.0 - blue_share);
        let red = y + (v - self.middle) * self.difference * 2.0 * (1.0 - red_share);
        let green = (y - red_share * red - blue_share * blue) / (1.0 - red_share - blue_share);
        [red, green, blue]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BT709: u16 = 1;
    const DISPLAY_P3: u16 = 12;

    fn plain([y, u, v]: [u16; 3], depth: u8, range: Range) -> Planes {
        let plane = |value, width, height| {
            let count = usize::try_from(Size::new(width, height).area()).expect("small");
            Plane {
                size: Size::new(width, height),
                samples: PlaneSamples::U16(vec![U16::new(value); count]),
            }
        };
        Planes {
            parts: [plane(y, 8, 8), plane(u, 4, 4), plane(v, 4, 4)],
            depth,
            range,
            matrix: 1,
        }
    }

    fn color(primaries: u16, picture: &Planes) -> [u8; 4] {
        Look::new(primaries)
            .apply(picture, Size::new(8, 8))
            .expect("converts")
            .pixel(3, 3)
            .expect("inside")
    }

    #[test]
    fn apply_should_keep_full_range_grey() {
        let grey = plain([100, 128, 128], 8, Range::Full);
        assert_eq!(color(BT709, &grey), [100, 100, 100, 255], "nothing to do");
    }

    #[test]
    fn apply_should_read_eight_bit_planes_directly() {
        let plane = |value: u8, width, height| {
            let count = usize::try_from(Size::new(width, height).area()).expect("small");
            Plane {
                size: Size::new(width, height),
                samples: PlaneSamples::U8(vec![value; count]),
            }
        };
        let picture = Planes {
            parts: [plane(100, 8, 8), plane(128, 4, 4), plane(128, 4, 4)],
            depth: 8,
            range: Range::Full,
            matrix: 1,
        };
        assert_eq!(
            color(BT709, &picture),
            [100, 100, 100, 255],
            "8-bit U8 planes match 16-bit path"
        );
    }

    #[test]
    fn apply_should_stretch_limited_range() {
        let ends =
            [16, 235, 0, 255].map(|y| color(BT709, &plain([y, 128, 128], 8, Range::Limited)));
        assert_eq!(
            ends.map(|[red, ..]| red),
            [0, 255, 0, 255],
            "16 is black, 235 is white and nothing overflows"
        );
    }

    #[test]
    fn apply_should_read_ten_bits() {
        let grey = plain([64 + 440, 512, 512], 10, Range::Limited);
        assert_eq!(color(BT709, &grey)[0], 128, "half way between the ends");
    }

    #[test]
    fn apply_should_restore_colours() {
        // Pure red, green and blue after BT.709 conversion.
        let colors = [[54, 99, 255], [182, 30, 12], [18, 255, 116]]
            .map(|sample| color(BT709, &plain(sample, 8, Range::Full)));
        let expected = [[255, 0, 0], [0, 255, 0], [0, 0, 255]];
        for (color, wanted) in colors.iter().zip(expected) {
            assert!(
                color
                    .iter()
                    .zip(wanted)
                    .all(|(value, wanted)| value.abs_diff(wanted) <= 2),
                "{color:?} instead of {wanted:?}"
            );
        }
    }

    #[test]
    fn apply_should_widen_display_p3_but_keep_grey() {
        let grey = color(DISPLAY_P3, &plain([100, 128, 128], 8, Range::Full));
        let skin = plain([124, 104, 160], 8, Range::Full);
        let [plain_red, _, plain_blue, _] = color(BT709, &skin);
        let [red, _, blue, _] = color(DISPLAY_P3, &skin);
        assert!(
            grey.iter().take(3).all(|value| value.abs_diff(100) <= 1)
                && red > plain_red
                && blue < plain_blue,
            "{grey:?}, {plain_red} -> {red}, {plain_blue} -> {blue}"
        );
    }

    #[test]
    fn apply_should_cut_to_another_shape() {
        let mut picture = plain([100, 128, 128], 8, Range::Full);
        if let PlaneSamples::U16(samples) = &mut picture.parts[0].samples {
            for row in samples.as_chunks_mut::<8>().0 {
                row[0] = U16::new(255);
                row[7] = U16::new(255);
            }
        }
        let narrow = Look::new(BT709)
            .apply(&picture, Size::new(4, 8))
            .expect("converts");
        let edge = narrow.pixel(0, 4).expect("inside");
        assert_eq!(
            (narrow.size(), edge),
            (Size::new(4, 8), [100, 100, 100, 255]),
            "the bright sides are gone instead of squeezed"
        );
    }
}
