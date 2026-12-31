//! Converts embedded colour profiles to sRGB.

use moxcms::{
    CicpColorPrimaries, ColorProfile, DataColorSpace, Layout, TransferCharacteristics,
    TransformOptions,
};
use rayon::prelude::*;

use crate::Pixels;
use crate::cast::index;

/// Converts `picture` from the colour space of `profile` to sRGB in place.
///
/// Broken or unusual profiles are ignored: showing slightly wrong colours is
/// better than not showing the photo.
pub fn convert_to_srgb(picture: &mut Pixels, profile: &[u8]) {
    let Ok(source) = ColorProfile::new_from_slice(profile) else {
        return;
    };
    if source.color_space != DataColorSpace::Rgb {
        return;
    }
    let srgb = ColorProfile::new_srgb();
    if is_standard_srgb(&source, &srgb) {
        return;
    }
    let Ok(transform) = source.create_transform_8bit(
        Layout::Rgba,
        &srgb,
        Layout::Rgba,
        TransformOptions::default(),
    ) else {
        return;
    };
    let row = index(picture.size().width) * 4;
    if row == 0 {
        return;
    }
    picture
        .rgba_mut_preserving_opacity()
        .par_chunks_exact_mut(row)
        .for_each_init(
            || vec![0_u8; row],
            |converted, pixels| {
                if transform.transform(pixels, converted).is_ok() {
                    pixels.copy_from_slice(converted);
                }
            },
        );
}

/// Converts a floating-point decoded image to sRGB in place before 8-bit quantisation.
pub(crate) fn convert_float_to_srgb(picture: &mut image::DynamicImage, profile: &[u8]) -> bool {
    let (layout, width, channels, samples) = match picture {
        image::DynamicImage::ImageRgb32F(buffer) => (
            Layout::Rgb,
            buffer.width(),
            3,
            buffer.as_flat_samples_mut().samples,
        ),
        image::DynamicImage::ImageRgba32F(buffer) => (
            Layout::Rgba,
            buffer.width(),
            4,
            buffer.as_flat_samples_mut().samples,
        ),
        _ => return false,
    };
    let Ok(source) = ColorProfile::new_from_slice(profile) else {
        return false;
    };
    if source.color_space != DataColorSpace::Rgb {
        return false;
    }
    let srgb = ColorProfile::new_srgb();
    if is_standard_srgb(&source, &srgb) {
        return true;
    }
    let Ok(transform) =
        source.create_transform_f32(layout, &srgb, layout, TransformOptions::default())
    else {
        return false;
    };
    let row = index(width) * channels;
    if row == 0 {
        return true;
    }
    samples.par_chunks_exact_mut(row).for_each_init(
        || vec![0.0_f32; row],
        |converted, pixels| {
            if transform.transform(pixels, converted).is_ok() {
                pixels.copy_from_slice(converted);
            }
        },
    );
    true
}

fn is_standard_srgb(source: &ColorProfile, srgb: &ColorProfile) -> bool {
    if let Some(cicp) = source.cicp {
        return cicp.color_primaries == CicpColorPrimaries::Bt709
            && cicp.transfer_characteristics == TransferCharacteristics::Srgb
            && cicp.full_range;
    }
    if !source.is_matrix_shaper() {
        return false;
    }
    let matrix = source.transform_matrix(srgb);
    for (row_index, row) in matrix.v.iter().enumerate() {
        for (col_index, &value) in row.iter().enumerate() {
            let target = if row_index == col_index { 1.0 } else { 0.0 };
            if !value.is_finite() || (value - target).abs() >= 1e-2 {
                return false;
            }
        }
    }
    let Ok(expected) = srgb.build_8bit_lin_table(&srgb.red_trc) else {
        return false;
    };
    [&source.red_trc, &source.green_trc, &source.blue_trc]
        .into_iter()
        .all(|trc| {
            source.build_8bit_lin_table(trc).is_ok_and(|table| {
                table
                    .iter()
                    .zip(expected.iter())
                    .all(|(actual, want)| (actual - want).abs() < 5e-3)
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Size;

    #[test]
    fn convert_to_srgb_should_widen_display_p3() {
        let profile = ColorProfile::new_display_p3().encode().expect("encodes");
        let mut picture = Pixels::filled(Size::new(2, 2), [200, 100, 50, 128]);
        convert_to_srgb(&mut picture, &profile);
        let [red, green, _, alpha] = picture.pixel(1, 1).expect("inside");
        assert!(
            red > 205 && green < 100 && alpha == 128,
            "P3 colours are more saturated in sRGB numbers: {red} {green} {alpha}"
        );
    }

    #[test]
    fn convert_to_srgb_should_ignore_a_broken_profile() {
        let mut picture = Pixels::filled(Size::new(1, 1), [1, 2, 3, 4]);
        convert_to_srgb(&mut picture, b"garbage");
        assert_eq!(picture.pixel(0, 0), Some([1, 2, 3, 4]), "left untouched");
    }

    #[test]
    fn convert_to_srgb_should_convert_linear_srgb_profiles() {
        let mut linear = ColorProfile::new_srgb();
        linear.description = Some(moxcms::ProfileText::PlainString("Linear sRGB".to_owned()));
        let curve = Some(moxcms::ToneReprCurve::Lut(vec![0, u16::MAX]));
        linear.red_trc = curve.clone();
        linear.green_trc = curve.clone();
        linear.blue_trc = curve;
        linear.cicp = None;
        let profile = linear.encode().expect("encodes");
        let mut picture = Pixels::filled(Size::new(2, 2), [128, 128, 128, 255]);
        convert_to_srgb(&mut picture, &profile);
        let pixel @ [red, green, blue, alpha] = picture.pixel(0, 0).expect("inside");
        assert!(
            red > 180 && red == green && green == blue && alpha == 255,
            "linear sRGB must be gamma-encoded instead of skipped: {pixel:?}"
        );
    }
}
