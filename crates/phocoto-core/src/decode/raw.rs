//! Shows camera raw files through the preview that every camera embeds.

use image::metadata::Orientation;

use super::{Decoded, jpeg};
use crate::{Cancel, Error, Result, Size};

const START_OF_IMAGE: &[u8] = &[0xFF, 0xD8, 0xFF];

pub(super) fn decode(bytes: &[u8], bounds: Option<Size>, cancel: &Cancel) -> Result<Decoded> {
    let preview = largest_preview(bytes).ok_or(Error::Unsupported)?;
    let mut decoded = jpeg::decode(preview, bounds, cancel)?;
    if decoded.orientation == Orientation::NoTransforms {
        decoded.orientation = crate::metadata::orientation(bytes);
    }
    Ok(decoded)
}

/// Finds the embedded JPEG with the most pixels.
///
/// Searching for the signature works for every manufacturer, unlike following
/// their private directory structures.
fn largest_preview(bytes: &[u8]) -> Option<&[u8]> {
    memchr::memmem::find_iter(bytes, START_OF_IMAGE)
        .filter_map(|start| {
            let candidate = &bytes[start..];
            dimensions(candidate).map(|size| (size.area(), candidate))
        })
        .max_by_key(|(area, _)| *area)
        .map(|(_, candidate)| candidate)
}

/// Reads the size from the frame header. Returns `None` for lossless JPEG data,
/// which holds undeveloped sensor values rather than a picture.
fn dimensions(jpeg: &[u8]) -> Option<Size> {
    let mut rest = jpeg.get(2..)?;
    loop {
        if *rest.first()? != 0xFF {
            return None;
        }
        let skip = rest.iter().position(|&byte| byte != 0xFF)?;
        rest = &rest[skip..];
        let [marker, high, low, ..] = *rest else {
            return None;
        };
        let length = usize::from(u16::from_be_bytes([high, low]));
        if length < 2 {
            return None;
        }
        match marker {
            0xC0..=0xC2 => {
                if length < 8 {
                    return None;
                }
                let [
                    _,
                    height_high,
                    height_low,
                    width_high,
                    width_low,
                    components,
                ] = *rest.get(3..)?.first_chunk::<6>()?;
                let height = u16::from_be_bytes([height_high, height_low]);
                let width = u16::from_be_bytes([width_high, width_low]);
                let plausible = width > 0 && height > 0 && matches!(components, 1 | 3);
                return plausible.then(|| Size::new(u32::from(width), u32::from(height)));
            }
            0xC4 | 0xDB | 0xDD | 0xE0..=0xEF | 0xFE => rest = rest.get(1 + length..)?,
            _ => return None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageFormat, RgbImage};
    use std::io::Cursor;

    fn jpeg(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(RgbImage::new(width, height))
            .write_to(&mut bytes, ImageFormat::Jpeg)
            .expect("encodes");
        bytes.into_inner()
    }

    #[test]
    fn decode_should_pick_the_largest_embedded_preview() {
        let mut file = b"II*\0 camera data ".to_vec();
        file.extend(jpeg(16, 8));
        file.extend([0xFF, 0xD8, 0xFF, 0x00, 1, 2, 3]);
        file.extend(jpeg(64, 48));
        file.extend(jpeg(32, 24));
        let decoded = decode(&file, None, &Cancel::default()).expect("has previews");
        assert_eq!(decoded.stored_size, Size::new(64, 48), "best preview wins");
    }

    #[test]
    fn decode_should_reject_raw_files_without_a_preview() {
        assert!(
            matches!(
                decode(b"II*\0 sensor data only", None, &Cancel::default()),
                Err(Error::Unsupported)
            ),
            "undeveloped data cannot be shown"
        );
    }
}
