//! Formats with their own libraries: HEIC, AVIF and SVG.

use std::sync::LazyLock;

use resvg::{tiny_skia, usvg};

use super::{Decoded, RGBA_BYTES, claim};
use crate::cast::pixels;
#[cfg(feature = "heif")]
use crate::memory::PICTURES;
use crate::{Cancel, Error, Pixels, Result, Size};

static FONTS: LazyLock<usvg::FontdbResolver> = LazyLock::new(usvg::FontdbResolver::system);

/// Three planes with up to 16 bits and the finished pixels.
#[cfg(feature = "heif")]
const HEIF_BYTES: u64 = 3 * 2 + RGBA_BYTES;

#[cfg(feature = "heif")]
pub(super) fn heif(bytes: &[u8], bounds: Option<Size>, cancel: &Cancel) -> Result<Decoded> {
    let error = |error| match error {
        heifer::Error::Cancelled => Error::Cancelled,
        heifer::Error::Unsupported(_) => Error::Unsupported,
        other => Error::Damaged(other.to_string()),
    };
    let info = heifer::read_info(bytes).map_err(error)?;
    let size = Size::new(info.width, info.height);
    let memory = PICTURES.reserve(size.area().saturating_mul(HEIF_BYTES))?;
    let options = heifer::Options::new().with_max_pixels(super::MAX_PIXELS);

    let control = heifer::DecodeControl::new();
    let (handle, flag) = (control.clone(), cancel.clone());
    let control = control.with_progress(move |_| {
        if flag.is_cancelled() {
            handle.cancel();
        }
    });
    let picture = match bounds {
        Some(bounds) if size.fit_within(bounds) != size => {
            let target = size.fit_within(bounds);
            let preview = heifer::PreviewOptions::new(target.width, target.height)
                .with_decode_options(options)
                .with_to_srgb(true);
            heifer::decode_preview_rgba8_with_control(bytes, &preview, &control)
        }
        _ => {
            super::check_size(size)?;
            heifer::decode_srgb_rgba8_with_control(bytes, &options, &control)
        }
    }
    .map_err(error)?;
    let pixels = Pixels::new(Size::new(picture.width, picture.height), picture.data)
        .ok_or_else(|| Error::Damaged("unexpected HEIF size".to_owned()))?;
    let reduced = bounds.is_some_and(|bounds| size.fit_within(bounds) != size);
    let full_size = if reduced { size } else { pixels.size() };
    Ok(Decoded::upright(pixels, full_size, memory))
}

#[cfg(not(feature = "heif"))]
pub(super) fn heif(_bytes: &[u8], _bounds: Option<Size>, _cancel: &Cancel) -> Result<Decoded> {
    Err(Error::Unsupported)
}

/// Vector graphics are rendered at the requested size instead of being scaled.
pub(super) fn svg(bytes: &[u8], bounds: Option<Size>) -> Result<Decoded> {
    let resolvers = usvg::Resolvers {
        font: &*FONTS,
        // The default opens any local path, so a drawing from the internet
        // could show private files or read endlessly from a device.
        image_href: usvg::ImageHrefResolver {
            resolve_data: usvg::ImageHrefResolver::default_data_resolver(),
            resolve_string: Box::new(|_, _, _| None),
        },
    };
    let tree = usvg::Tree::from_data(bytes, &usvg::Options::default(), &resolvers)
        .map_err(|error| Error::Damaged(error.to_string()))?;
    let (width, height) = (tree.size().width(), tree.size().height());
    let natural = Size::new(
        pixels(f64::from(width)).max(1),
        pixels(f64::from(height)).max(1),
    );
    let scale = bounds.map_or(1.0, |bounds| natural.scale_to_fit(bounds));
    let size = Size::new(
        pixels(f64::from(natural.width) * scale).max(1),
        pixels(f64::from(natural.height) * scale).max(1),
    );
    let memory = claim(size, 2 * RGBA_BYTES)?;

    let mut canvas = tiny_skia::Pixmap::new(size.width, size.height)
        .ok_or_else(|| Error::Damaged("invalid SVG size".to_owned()))?;
    let transform = tiny_skia::Transform::from_scale(
        canvas_ratio(size.width, width),
        canvas_ratio(size.height, height),
    );
    resvg::render(&tree, transform, &mut canvas.as_mut());
    let pixels = Pixels::new(size, canvas.take_demultiplied())
        .ok_or_else(|| Error::Damaged("invalid SVG size".to_owned()))?;
    Ok(Decoded::upright(pixels, natural, memory))
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "canvas sizes are far below 2^24"
)]
fn canvas_ratio(target: u32, source: f32) -> f32 {
    target as f32 / source
}
