//! Opens photos of any supported format as sRGB pixels.

mod jpeg;
mod openexr;
mod psd;
mod raw;
mod special;

use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::LazyLock;

use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, Rgb32FImage};
use rayon::prelude::*;

use crate::cast::{byte, whole_step};
use crate::color::{convert_float_to_srgb, convert_to_srgb};
use crate::format::{Format, HEADER_LEN};
use crate::memory::{FILES, PICTURES, Patience, Reservation};
use crate::{Cancel, Error, Pixels, Result, Size};

/// Largest picture that is decoded at full resolution.
const MAX_PIXELS: u64 = 500_000_000;
pub(crate) const MAX_DECODER_MEMORY: u64 = 4 * 1024 * 1024 * 1024;
/// Memory of one finished pixel. Turning or shrinking needs it twice.
const RGBA_BYTES: u64 = 4;
/// Measured per pixel: JPEG XL keeps several copies of all colours as floats.
const JXL_BYTES: u64 = 36;

/// A decoded photo.
#[derive(Debug, Clone)]
pub struct Photo {
    /// The pixels, possibly smaller than the original.
    pub pixels: Pixels,
    /// Dimensions of the original after applying its orientation.
    pub full_size: Size,
    /// Detected file format.
    pub format: Format,
}

impl Photo {
    /// Whether the pixels are smaller than the original.
    #[must_use]
    pub fn is_reduced(&self) -> bool {
        self.pixels.size().width < self.full_size.width
            || self.pixels.size().height < self.full_size.height
    }
}

/// Reads the format of a file from its first bytes.
///
/// # Errors
///
/// Fails when the file is unreadable or not a supported picture.
pub fn detect(path: &Path) -> Result<Format> {
    let mut header = Vec::new();
    File::open(path)?
        .take(HEADER_LEN)
        .read_to_end(&mut header)?;
    Format::detect(&header, path).ok_or(Error::Unsupported)
}

/// Decodes a photo.
///
/// With `bounds` the result is shrunk to fit, and decoders that can skip detail
/// do so, which is several times faster and needs a fraction of the memory.
///
/// # Errors
///
/// Fails when the file is unreadable, unsupported, damaged or too large, or
/// when `cancel` was triggered.
pub fn decode(path: &Path, bounds: Option<Size>, cancel: &Cancel) -> Result<Photo> {
    decode_with(path, bounds, Patience::Wait, cancel)
}

pub(crate) fn decode_with(
    path: &Path,
    bounds: Option<Size>,
    patience: Patience,
    cancel: &Cancel,
) -> Result<Photo> {
    cancel.check()?;
    let length = std::fs::metadata(path)?.len();
    let _file = FILES.run(patience, cancel, || FILES.reserve(length))?;
    let bytes = std::fs::read(path)?;
    cancel.check()?;
    let format = Format::detect(&bytes, path).ok_or(Error::Unsupported)?;
    PICTURES.run(patience, cancel, || {
        decode_bytes_now(&bytes, format, bounds, cancel)
    })
}

/// Decodes a photo as soon as there is enough memory.
pub(crate) fn decode_from_bytes(
    bytes: &[u8],
    format: Format,
    bounds: Option<Size>,
    cancel: &Cancel,
) -> Result<Photo> {
    PICTURES.run(Patience::Wait, cancel, || {
        decode_bytes_now(bytes, format, bounds, cancel)
    })
}

fn decode_bytes_now(
    bytes: &[u8],
    format: Format,
    bounds: Option<Size>,
    cancel: &Cancel,
) -> Result<Photo> {
    let decoded = match format {
        Format::Jpeg => jpeg::decode(bytes, bounds, cancel)?,
        Format::Raw => raw::decode(bytes, bounds, cancel)?,
        Format::Heif | Format::Avif => special::heif(bytes, bounds, cancel)?,
        Format::Svg => special::svg(bytes, bounds)?,
        Format::Psd => psd::decode(bytes)?,
        Format::Exr => openexr::decode(bytes)?,
        Format::Jxl => {
            let decoder = jxl_oxide::integration::JxlDecoder::new(Cursor::new(bytes))?;
            with_decoder(decoder, format)?
        }
        other => {
            let decoder = ImageReader::with_format(Cursor::new(bytes), image_format(other)?)
                .into_decoder()?;
            with_decoder(decoder, format)?
        }
    };
    cancel.check()?;
    decoded.finish(format, bounds)
}

/// Output of a format specific decoder before the shared last steps.
struct Decoded {
    pixels: Pixels,
    /// Dimensions as stored in the file, before orientation.
    stored_size: Size,
    orientation: Orientation,
    profile: Option<Vec<u8>>,
    /// Held until the last steps are done.
    memory: Reservation<'static>,
}

impl Decoded {
    /// For decoders that already return upright sRGB pixels.
    fn upright(pixels: Pixels, stored_size: Size, memory: Reservation<'static>) -> Self {
        Self {
            pixels,
            stored_size,
            orientation: Orientation::NoTransforms,
            profile: None,
            memory,
        }
    }

    /// Shrinks first so that colour conversion and rotation touch fewer pixels.
    fn finish(self, format: Format, bounds: Option<Size>) -> Result<Photo> {
        let transposed = is_transposed(self.orientation);
        let mut pixels = match bounds {
            Some(bounds) if transposed => self.pixels.fitted(bounds.transposed())?,
            Some(bounds) => self.pixels.fitted(bounds)?,
            None => self.pixels,
        };
        if let Some(profile) = &self.profile {
            convert_to_srgb(&mut pixels, profile);
        }
        let pixels = pixels.oriented(self.orientation);
        drop(self.memory);
        Ok(Photo {
            pixels,
            full_size: if transposed {
                self.stored_size.transposed()
            } else {
                self.stored_size
            },
            format,
        })
    }
}

/// Whether the orientation exchanges width and height.
pub(crate) fn is_transposed(orientation: Orientation) -> bool {
    matches!(
        orientation,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    )
}

pub(crate) fn check_size(size: Size) -> Result<()> {
    if size.area() == 0 {
        return Err(Error::Damaged("the picture is empty".to_owned()));
    }
    if size.area() > MAX_PIXELS {
        return Err(Error::TooLarge {
            width: size.width,
            height: size.height,
        });
    }
    Ok(())
}

/// Checks the size of a picture and reserves the memory to decode it.
fn claim(size: Size, bytes_per_pixel: u64) -> Result<Reservation<'static>> {
    check_size(size)?;
    PICTURES.reserve(size.area().saturating_mul(bytes_per_pixel))
}

fn with_decoder(mut decoder: impl ImageDecoder, format: Format) -> Result<Decoded> {
    let (width, height) = decoder.dimensions();
    let stored_size = Size::new(width, height);
    let bytes_per_pixel = if format == Format::Jxl {
        JXL_BYTES
    } else {
        // The decoded colours exist next to their conversion to RGBA.
        u64::from(decoder.color_type().bytes_per_pixel()).max(RGBA_BYTES) + RGBA_BYTES
    };
    let memory = claim(stored_size, bytes_per_pixel)?;
    let mut limits = Limits::no_limits();
    limits.max_alloc = Some(MAX_DECODER_MEMORY);
    decoder.set_limits(limits)?;

    let mut profile = decoder.icc_profile().unwrap_or(None);
    // `jxl_oxide` already applies codestream orientation and its EXIF getter panics on truncated brob boxes.
    let orientation = if format == Format::Jxl {
        Orientation::NoTransforms
    } else {
        decoder.orientation().unwrap_or(Orientation::NoTransforms)
    };
    let mut picture = DynamicImage::from_decoder(decoder)?;
    let pixels = if format == Format::Hdr {
        encode_linear_light(&picture.into_rgb32f())
    } else {
        if format == Format::Jxl
            && let Some(icc) = &profile
            && convert_float_to_srgb(&mut picture, icc)
        {
            profile = None;
        }
        Pixels::from_image(picture.into_rgba8())
    };
    Ok(Decoded {
        pixels,
        stored_size,
        orientation,
        profile,
        memory,
    })
}

/// Applies the sRGB curve to scene linear values.
fn encode_linear_light(picture: &Rgb32FImage) -> Pixels {
    let size = Size::new(picture.width(), picture.height());
    let light = picture.as_raw();
    let mut rgba = vec![0_u8; light.len() / 3 * 4];
    rgba.par_chunks_mut(4 * 1024)
        .zip(light.par_chunks(3 * 1024))
        .for_each(|(rgba, light)| {
            for (out, light) in rgba
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(light.as_chunks::<3>().0)
            {
                let [red, green, blue] = light.map(light_to_srgb);
                *out = [red, green, blue, u8::MAX];
            }
        });
    Pixels::new(size, rgba).unwrap_or_else(|| Pixels::filled(size, [0; 4]))
}

/// Applies the sRGB curve. Comparing with the start of each byte gives the same
/// result as calculating the curve, which is slow, for every pixel.
fn light_to_srgb(value: f32) -> u8 {
    static CURVE: LazyLock<Curve> = LazyLock::new(Curve::new);
    CURVE.byte(value)
}

struct Curve {
    /// Least light of every byte.
    starts: [f32; 256],
    /// Byte at the lower end of equal steps of light.
    steps: [u8; 4097],
}

impl Curve {
    const LAST_STEP: u16 = 4096;

    fn new() -> Self {
        let starts = std::array::from_fn(|byte| {
            let (mut below, mut above) = (0_u32, 1.0_f32.to_bits());
            while below < above {
                let middle = below.midpoint(above);
                if usize::from(encoded(f32::from_bits(middle))) < byte {
                    below = middle + 1;
                } else {
                    above = middle;
                }
            }
            f32::from_bits(below)
        });
        let steps = std::array::from_fn(|step| {
            let step = u16::try_from(step).unwrap_or(Self::LAST_STEP);
            encoded(f32::from(step) / f32::from(Self::LAST_STEP))
        });
        Self { starts, steps }
    }

    fn byte(&self, value: f32) -> u8 {
        let light = value.clamp(0.0, 1.0);
        let mut byte = self.steps[whole_step(light, Self::LAST_STEP)];
        while byte < u8::MAX && light >= self.starts[usize::from(byte) + 1] {
            byte += 1;
        }
        byte
    }
}

fn encoded(light: f32) -> u8 {
    let encoded = if light <= 0.003_130_8 {
        light * 12.92
    } else {
        1.055 * light.powf(1.0 / 2.4) - 0.055
    };
    byte(encoded * 255.0)
}

fn image_format(format: Format) -> Result<ImageFormat> {
    Ok(match format {
        Format::Png => ImageFormat::Png,
        Format::Gif => ImageFormat::Gif,
        Format::WebP => ImageFormat::WebP,
        Format::Tiff => ImageFormat::Tiff,
        Format::Bmp => ImageFormat::Bmp,
        Format::Ico => ImageFormat::Ico,
        Format::Tga => ImageFormat::Tga,
        Format::Qoi => ImageFormat::Qoi,
        Format::Pnm => ImageFormat::Pnm,
        Format::Dds => ImageFormat::Dds,
        Format::Hdr => ImageFormat::Hdr,
        _ => return Err(Error::Unsupported),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;

    /// Left half red, right half blue.
    fn sample(width: u32, height: u32) -> RgbImage {
        RgbImage::from_fn(width, height, |x, _| {
            image::Rgb(if x < width / 2 {
                [220, 30, 30]
            } else {
                [30, 30, 220]
            })
        })
    }

    fn encode(picture: &DynamicImage, format: ImageFormat) -> Vec<u8> {
        let mut bytes = Cursor::new(Vec::new());
        picture.write_to(&mut bytes, format).expect("encodes");
        bytes.into_inner()
    }

    fn open(bytes: &[u8], format: Format, bounds: Option<Size>) -> Result<Photo> {
        decode_from_bytes(bytes, format, bounds, &Cancel::default())
    }

    fn is_reddish(pixel: Option<[u8; 4]>) -> bool {
        pixel.is_some_and(|[red, _, blue, alpha]| red > 150 && blue < 100 && alpha == 255)
    }

    #[test]
    fn decode_should_open_every_plain_format() {
        let picture = DynamicImage::ImageRgb8(sample(64, 32));
        for (container, format) in [
            (ImageFormat::Jpeg, Format::Jpeg),
            (ImageFormat::Png, Format::Png),
            (ImageFormat::Gif, Format::Gif),
            (ImageFormat::WebP, Format::WebP),
            (ImageFormat::Tiff, Format::Tiff),
            (ImageFormat::Bmp, Format::Bmp),
            (ImageFormat::Ico, Format::Ico),
            (ImageFormat::Tga, Format::Tga),
            (ImageFormat::Qoi, Format::Qoi),
            (ImageFormat::Pnm, Format::Pnm),
        ] {
            // Pictures inside icon files must have an alpha channel.
            let picture = if format == Format::Ico {
                DynamicImage::ImageRgba8(picture.to_rgba8())
            } else {
                picture.clone()
            };
            let photo = open(&encode(&picture, container), format, None)
                .unwrap_or_else(|error| panic!("{format:?}: {error}"));
            assert!(
                photo.full_size == Size::new(64, 32) && is_reddish(photo.pixels.pixel(4, 4)),
                "{format:?} keeps size and colours"
            );
        }
    }

    #[test]
    fn light_to_srgb_should_equal_the_calculated_curve() {
        let values = (0..=1.0_f32.to_bits())
            .step_by(997)
            .map(f32::from_bits)
            .chain([-1.0, 2.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        let wrong: Vec<f32> = values
            .filter(|&light| light_to_srgb(light) != encoded(light.clamp(0.0, 1.0)))
            .collect();
        assert!(wrong.is_empty(), "differs for {wrong:?}");
    }

    #[test]
    fn decode_should_brighten_linear_light() {
        let grey = image::Rgb32FImage::from_pixel(4, 4, image::Rgb([0.2140, 0.2140, 0.2140]));
        let bytes = encode(&DynamicImage::ImageRgb32F(grey), ImageFormat::OpenExr);
        let photo = open(&bytes, Format::Exr, None).expect("decodes");
        let [red, ..] = photo.pixels.pixel(0, 0).expect("inside");
        assert!(
            (126..=129).contains(&red),
            "21.4% light is middle grey: {red}"
        );
    }

    #[test]
    fn decode_should_shrink_to_the_bounds_and_report_the_full_size() {
        let bytes = encode(
            &DynamicImage::ImageRgb8(sample(800, 400)),
            ImageFormat::Jpeg,
        );
        let photo = open(&bytes, Format::Jpeg, Some(Size::new(130, 130))).expect("decodes");
        assert_eq!(
            (photo.pixels.size(), photo.full_size, photo.is_reduced()),
            (Size::new(130, 65), Size::new(800, 400), true),
            "fits the bounds exactly"
        );
    }

    #[test]
    fn decode_should_report_truncated_files() {
        let bytes = encode(&DynamicImage::ImageRgb8(sample(64, 64)), ImageFormat::Png);
        assert!(
            matches!(
                open(&bytes[..bytes.len() / 2], Format::Png, None),
                Err(Error::Damaged(_))
            ),
            "half a PNG is damaged"
        );
    }

    #[test]
    fn decode_should_show_the_readable_part_of_a_jpeg() {
        let bytes = encode(
            &DynamicImage::ImageRgb8(sample(640, 640)),
            ImageFormat::Jpeg,
        );
        let half = &bytes[..bytes.len() / 2];
        for bounds in [None, Some(Size::new(160, 160))] {
            let photo = open(half, Format::Jpeg, bounds).expect("shows the first half");
            assert!(
                photo.pixels.is_opaque(),
                "missing rows are grey, not see-through, with {bounds:?}"
            );
        }
    }

    #[test]
    fn decode_should_report_a_jpeg_without_any_picture() {
        let bytes = encode(
            &DynamicImage::ImageRgb8(sample(640, 640)),
            ImageFormat::Jpeg,
        );
        let start = bytes
            .windows(2)
            .position(|marker| marker == [0xFF, 0xDA])
            .expect("start of the picture data");
        assert!(
            matches!(
                open(&bytes[..start + 20], Format::Jpeg, None),
                Err(Error::Damaged(_))
            ),
            "a header alone is not a photo"
        );
    }

    #[test]
    fn decode_should_stop_when_cancelled() {
        let cancel = Cancel::default();
        cancel.cancel();
        let result = decode(Path::new("/nonexistent"), None, &cancel);
        assert!(
            matches!(result, Err(Error::Cancelled)),
            "cancelling wins over touching the disk"
        );
    }

    #[cfg(feature = "heif")]
    #[test]
    fn decode_should_open_heic() {
        let picture = DynamicImage::ImageRgb8(sample(128, 64)).into_rgba8();
        let options = heifer::EncodeOptions::default();
        let bytes = heifer::encode_rgba8(128, 64, &picture, &options).expect("encodes");
        assert_eq!(
            Format::detect(&bytes, Path::new("x")),
            Some(Format::Heif),
            "recognised by content"
        );
        for (bounds, expected) in [
            (None, Size::new(128, 64)),
            (Some(Size::new(32, 32)), Size::new(32, 16)),
        ] {
            let photo = open(&bytes, Format::Heif, bounds).expect("decodes");
            assert!(
                photo.pixels.size() == expected
                    && photo.full_size == Size::new(128, 64)
                    && is_reddish(photo.pixels.pixel(4, 4)),
                "size {:?} for bounds {bounds:?}",
                photo.pixels.size()
            );
        }
    }

    #[test]
    fn decode_should_render_svg_sharply_at_the_requested_size() {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10">
            <rect width="10" height="10" fill="#dc1e1e"/></svg>"##;
        let photo = open(svg, Format::Svg, Some(Size::new(200, 200))).expect("renders");
        assert!(
            photo.pixels.size() == Size::new(200, 100)
                && !photo.is_reduced()
                && is_reddish(photo.pixels.pixel(98, 50))
                && photo.pixels.pixel(102, 50) == Some([0, 0, 0, 0]),
            "vector edges stay sharp when enlarged and are not marked reduced"
        );
    }

    /// Small files whose headers promise 8200 x 8200 pixels.
    fn gigantic() -> Vec<(Format, Vec<u8>)> {
        const EDGE: u16 = 8200;
        let small = DynamicImage::ImageRgb8(sample(16, 16));
        let patched = |container, format, offset: usize, edge: &[u8]| {
            let mut bytes = encode(&small, container);
            bytes[offset..offset + edge.len()].copy_from_slice(edge);
            (format, bytes)
        };
        let twice = |edge: &[u8]| [edge, edge].concat();
        let wide = u32::from(EDGE);

        let jpeg = encode(&small, ImageFormat::Jpeg);
        let frame = memchr::memmem::find(&jpeg, &[0xFF, 0xC0]).expect("has a frame") + 5;
        let mut light = encode(
            &DynamicImage::ImageRgb32F(small.to_rgb32f()),
            ImageFormat::OpenExr,
        );
        // The name and type are followed by the length and the upper left corner.
        let window = memchr::memmem::find(&light, b"displayWindow\0box2i\0").expect("has a window");
        light[window + 32..window + 40].copy_from_slice(&twice(&(wide - 1).to_le_bytes()));
        let mut psd = b"8BPS\0\x01\0\0\0\0\0\0\0\x03".to_vec();
        psd.extend(twice(&wide.to_be_bytes()));
        psd.extend(b"\0\x08\0\x03");
        psd.extend([0; 14]);

        vec![
            patched(
                ImageFormat::Jpeg,
                Format::Jpeg,
                frame,
                &twice(&EDGE.to_be_bytes()),
            ),
            patched(
                ImageFormat::Gif,
                Format::Gif,
                6,
                &twice(&EDGE.to_le_bytes()),
            ),
            patched(
                ImageFormat::Bmp,
                Format::Bmp,
                18,
                &twice(&wide.to_le_bytes()),
            ),
            patched(
                ImageFormat::Qoi,
                Format::Qoi,
                4,
                &twice(&wide.to_be_bytes()),
            ),
            (Format::Exr, light),
            (Format::Pnm, format!("P6 {EDGE} {EDGE} 255\n").into_bytes()),
            (
                Format::Hdr,
                format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {EDGE} +X {EDGE}\n").into_bytes(),
            ),
            (
                Format::Svg,
                format!(
                    r#"<svg xmlns="http://www.w3.org/2000/svg" width="{EDGE}" height="{EDGE}"/>"#
                )
                .into_bytes(),
            ),
            (Format::Psd, psd),
        ]
    }

    #[test]
    fn decode_should_ask_for_memory_before_it_opens_a_gigantic_picture() {
        let _running = PICTURES
            .reserve(PICTURES.shared() + 1)
            .expect("nothing else runs");
        let now = |bytes: &[u8], format| decode_bytes_now(bytes, format, None, &Cancel::default());
        for (format, bytes) in gigantic() {
            let result = now(&bytes, format).map(|photo| photo.full_size);
            assert!(matches!(result, Err(Error::Busy)), "{format:?}: {result:?}");
        }
        let bytes = encode(&DynamicImage::ImageRgb8(sample(64, 32)), ImageFormat::Png);
        assert!(
            now(&bytes, Format::Png).is_ok(),
            "usual photos open at the same time"
        );
    }

    #[test]
    fn decode_should_not_open_files_that_an_svg_points_to() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let secret = folder.path().join("secret.png");
        sample(20, 10).save(&secret).expect("writable");
        let image = |link: &str| {
            format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10"><image width="20" height="10" href="{link}"/></svg>"#
            )
        };
        let direct = image(&secret.display().to_string());
        let nested = image(&format!(
            "data:image/svg+xml;utf8,{}",
            direct
                .replace('"', "'")
                .replace('<', "%3C")
                .replace('>', "%3E")
        ));
        for svg in [direct, nested] {
            let photo = open(svg.as_bytes(), Format::Svg, None).expect("renders the rest");
            assert_eq!(
                photo.pixels.pixel(4, 5),
                Some([0; 4]),
                "nothing outside of the drawing is read: {svg}"
            );
        }
    }

    #[test]
    fn decode_should_show_pictures_inside_an_svg() {
        let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10"><image width="20" height="10" href="data:image/svg+xml;utf8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='20' height='10'%3E%3Crect width='20' height='10' fill='%23dc1e1e'/%3E%3C/svg%3E"/></svg>"#;
        let photo = open(svg, Format::Svg, None).expect("renders");
        assert!(
            is_reddish(photo.pixels.pixel(4, 5)),
            "embedded pictures need no other file"
        );
    }

    #[test]
    fn decode_should_make_a_mid_row_truncated_jpeg_fully_opaque() {
        let bytes = encode(
            &DynamicImage::ImageRgb8(sample(640, 640)),
            ImageFormat::Jpeg,
        );
        for fraction in [3_usize, 5, 7] {
            let cut = bytes.len() * fraction / 10;
            let photo = open(&bytes[..cut], Format::Jpeg, None).expect("shows partial jpeg");
            assert!(
                photo
                    .pixels
                    .rgba()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|pixel| pixel[3] == 255),
                "every pixel including a half-filled row must be opaque at cut {cut}"
            );
        }
    }
}
