use image::metadata::Orientation;
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::{DecoderOptions, JpegScale};
use zune_jpeg::JpegDecoder;
use zune_jpeg::errors::DecodeErrors;

use super::{Decoded, RGBA_BYTES, check_size, is_transposed};
use crate::memory::PICTURES;
use crate::{Cancel, Error, Pixels, Result, Size};

/// Scales the decoder supports, smallest first, as eighths.
const SCALES: [(u32, JpegScale); 7] = [
    (1, JpegScale::Eighth),
    (2, JpegScale::Quarter),
    (3, JpegScale::ThreeEighths),
    (4, JpegScale::Half),
    (5, JpegScale::FiveEighths),
    (6, JpegScale::ThreeQuarters),
    (7, JpegScale::SevenEighths),
];

pub(super) fn decode(bytes: &[u8], bounds: Option<Size>, cancel: &Cancel) -> Result<Decoded> {
    let options = DecoderOptions::default()
        .set_max_width(usize::from(u16::MAX))
        .set_max_height(usize::from(u16::MAX))
        .jpeg_set_out_colorspace(ColorSpace::RGBA);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(error)?;
    let info = decoder
        .info()
        .ok_or_else(|| Error::Damaged("missing JPEG header".to_owned()))?;
    let stored_size = Size::new(u32::from(info.width), u32::from(info.height));
    let orientation = decoder
        .exif()
        .and_then(|exif| Orientation::from_exif_chunk(exif))
        .unwrap_or(Orientation::NoTransforms);
    let profile = decoder.icc_profile();

    let flag = cancel.clone();
    decoder.set_cancel(move || flag.is_cancelled());

    let bounds = bounds.map(|bounds| {
        if is_transposed(orientation) {
            bounds.transposed()
        } else {
            bounds
        }
    });
    let missing = || Error::Damaged("unexpected JPEG size".to_owned());
    // Progressive files need all coefficients at once, however small the result.
    let coefficients = if info.sof.is_progressive() {
        stored_size.area() * 2 * u64::from(info.components)
    } else {
        0
    };
    let claim = |size: Size| {
        check_size(size)?;
        PICTURES.reserve(size.area() * 2 * RGBA_BYTES + coefficients)
    };
    let scale = bounds.and_then(|bounds| smallest_scale(stored_size, bounds));
    let (pixels, memory) = if let Some(scale) = scale {
        let (width, height) = decoder.scaled_dimensions(scale).ok_or_else(missing)?;
        let dimension = |value| u32::try_from(value).map_err(|_| missing());
        let scaled_size = Size::new(dimension(width)?, dimension(height)?);
        let memory = claim(scaled_size)?;
        let length = decoder
            .scaled_output_buffer_size(scale)
            .ok_or_else(missing)?;
        let mut rgba = vec![0; length];
        decoder
            .decode_scaled_into(scale, &mut rgba)
            .map_err(error)?;
        make_opaque(&mut rgba, width)?;
        (Pixels::new_opaque(scaled_size, rgba), memory)
    } else {
        let memory = claim(stored_size)?;
        let mut rgba = decoder.decode().map_err(error)?;
        make_opaque(&mut rgba, usize::from(info.width))?;
        (Pixels::new_opaque(stored_size, rgba), memory)
    };
    Ok(Decoded {
        pixels: pixels.ok_or_else(missing)?,
        stored_size,
        orientation,
        profile,
        memory,
    })
}

/// Fills in the rows of an incomplete file, which the decoder leaves see-through.
fn make_opaque(rgba: &mut [u8], width: usize) -> Result<()> {
    if rgba.get(3) != Some(&u8::MAX) {
        return Err(Error::Damaged("the picture data is missing".to_owned()));
    }
    if rgba.last() == Some(&u8::MAX) {
        return Ok(());
    }
    for row in rgba.chunks_exact_mut((width * 4).max(4)) {
        if row.last() != Some(&u8::MAX) {
            for pixel in row.as_chunks_mut::<4>().0 {
                pixel[3] = u8::MAX;
            }
        }
    }
    Ok(())
}

/// Finds the cheapest scale that still has enough detail for `bounds`.
fn smallest_scale(size: Size, bounds: Size) -> Option<JpegScale> {
    let target = size.fit_within(bounds);
    SCALES
        .iter()
        .find(|(eighths, _)| {
            (size.width * eighths).div_ceil(8) >= target.width
                && (size.height * eighths).div_ceil(8) >= target.height
        })
        .map(|(_, scale)| *scale)
}

fn error(error: DecodeErrors) -> Error {
    match error {
        DecodeErrors::Cancelled => Error::Cancelled,
        other => Error::Damaged(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smallest_scale_should_never_drop_below_the_target() {
        let size = Size::new(6000, 4000);
        let chosen = |edge| smallest_scale(size, Size::new(edge, edge));
        assert_eq!(
            [chosen(256), chosen(751), chosen(3000), chosen(5900)],
            [
                Some(JpegScale::Eighth),
                Some(JpegScale::Quarter),
                Some(JpegScale::Half),
                None
            ],
            "the full decode is used when nothing smaller is enough"
        );
    }
}
