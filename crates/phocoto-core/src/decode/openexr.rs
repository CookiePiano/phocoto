//! `OpenEXR` pictures, converted to sRGB while they are read.
//!
//! The `image` crate collects all pixels as floats first and copies them twice,
//! which takes seven times the memory of the finished picture.

use std::io::Cursor;

use exr::image::read::read;
use exr::math::Vec2;
use exr::meta::attribute::Text;
use exr::meta::header::Header;
use exr::prelude::{ReadChannels as _, ReadLayers as _};

use super::{Decoded, RGBA_BYTES, claim, light_to_srgb};
use crate::cast::byte;
use crate::{Error, Pixels, Result, Size};

pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
    let error = |error| match error {
        exr::error::Error::NotSupported(_) => Error::Unsupported,
        other => Error::Damaged(other.to_string()),
    };
    let file = exr::block::read(Cursor::new(bytes), false).map_err(error)?;
    let header = file
        .headers()
        .iter()
        .find(|header| !header.deep && ["R", "G", "B"].iter().all(|name| has(header, name)))
        .ok_or(Error::Unsupported)?;
    let window = header.shared_attributes.display_window;
    let offset = header.own_attributes.layer_position - window.position;
    let dimension =
        |length| u32::try_from(length).map_err(|_| Error::Damaged("invalid EXR size".to_owned()));
    let size = Size::new(
        dimension(window.size.width())?,
        dimension(window.size.height())?,
    );
    let memory = claim(size, 2 * RGBA_BYTES)?;

    let background = if has(header, "A") {
        [0; 4]
    } else {
        [0, 0, 0, u8::MAX]
    };
    let picture = read()
        .no_deep_data()
        .largest_resolution_level()
        .rgba_channels(
            move |_, _| background.repeat(window.size.area()),
            move |rgba: &mut Vec<u8>, position, (red, green, blue, alpha): (f32, f32, f32, f32)| {
                let Some(start) = offset_in(window.size, position, offset) else {
                    return;
                };
                if let Some(pixel) = rgba.get_mut(start..start + 4) {
                    pixel.copy_from_slice(&[
                        light_to_srgb(red),
                        light_to_srgb(green),
                        light_to_srgb(blue),
                        byte(alpha.clamp(0.0, 1.0) * 255.0),
                    ]);
                }
            },
        )
        .first_valid_layer()
        .all_attributes()
        .from_chunks(file)
        .map_err(error)?;
    let pixels = Pixels::new(size, picture.layer_data.channel_data.pixels)
        .ok_or_else(|| Error::Damaged("unexpected EXR size".to_owned()))?;
    Ok(Decoded::upright(pixels, size, memory))
}

fn has(header: &Header, channel: &str) -> bool {
    header
        .channels
        .find_index_of_channel(&Text::from(channel))
        .is_some()
}

/// Finds the first byte of a pixel. Files may store pixels outside of the
/// visible window, which have none.
fn offset_in(window: Vec2<usize>, position: Vec2<usize>, offset: Vec2<i32>) -> Option<usize> {
    let shifted = |position: usize, offset: i32, length: usize| {
        position
            .checked_add_signed(isize::try_from(offset).ok()?)
            .filter(|position| *position < length)
    };
    let x = shifted(position.x(), offset.x(), window.width())?;
    let y = shifted(position.y(), offset.y(), window.height())?;
    Some((y * window.width() + x) * 4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use exr::prelude::{
        Encoding, Image, IntegerBounds, Layer, LayerAttributes, SpecificChannels,
        WritableImage as _,
    };
    use image::{DynamicImage, ImageFormat, Rgba, Rgba32FImage};

    fn encode(picture: Rgba32FImage) -> Vec<u8> {
        let mut bytes = Cursor::new(Vec::new());
        DynamicImage::ImageRgba32F(picture)
            .write_to(&mut bytes, ImageFormat::OpenExr)
            .expect("encodes");
        bytes.into_inner()
    }

    #[test]
    fn decode_should_keep_transparency_and_limit_bright_light() {
        let mut picture = Rgba32FImage::from_pixel(3, 2, Rgba([0.0, 0.0, 0.0, 0.0]));
        picture.put_pixel(2, 1, Rgba([9.0, 0.2140, -1.0, 0.5]));
        let decoded = decode(&encode(picture)).expect("decodes");
        assert_eq!(
            (decoded.pixels.pixel(0, 0), decoded.pixels.pixel(2, 1)),
            (Some([0; 4]), Some([255, 127, 0, 128])),
            "values outside of the visible range are cut off"
        );
    }

    #[test]
    fn decode_should_place_the_stored_part_in_the_visible_window() {
        let channels = SpecificChannels::rgb(|_: Vec2<usize>| (1.0_f32, 1.0_f32, 1.0_f32));
        let attributes = LayerAttributes::named("part").with_position(Vec2(-1, 1));
        let layer = Layer::new((3, 4), attributes, Encoding::UNCOMPRESSED, channels);
        let mut image = Image::from_layer(layer);
        image.attributes.display_window = IntegerBounds::new((0, 0), (4, 3));
        let mut bytes = Cursor::new(Vec::new());
        image
            .write()
            .to_buffered(&mut bytes)
            .expect("writes to memory");
        let decoded = decode(bytes.get_ref()).expect("decodes");
        let white: Vec<(u32, u32)> = (0..3)
            .flat_map(|y| (0..4).map(move |x| (x, y)))
            .filter(|&(x, y)| decoded.pixels.pixel(x, y) == Some([255; 4]))
            .collect();
        assert_eq!(
            (decoded.stored_size, white, decoded.pixels.pixel(3, 0)),
            (
                Size::new(4, 3),
                vec![(0, 1), (1, 1), (0, 2), (1, 2)],
                Some([0, 0, 0, 255])
            ),
            "the rest of the window is black"
        );
    }

    #[test]
    fn decode_should_report_incomplete_files() {
        let bytes = encode(Rgba32FImage::new(40, 40));
        assert!(
            matches!(decode(&bytes[..bytes.len() / 2]), Err(Error::Damaged(_))),
            "half of the pixels are missing"
        );
    }
}
