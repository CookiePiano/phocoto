//! Numeric conversions used by pixel code, in one place so that each cast is
//! justified once.

/// Widens an image dimension for indexing.
pub(crate) fn index(value: u32) -> usize {
    usize::try_from(value).expect("usize has at least 32 bits on supported platforms")
}

/// Rounds a colour value to the nearest byte.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is clamped to the range of u8 first"
)]
pub(crate) fn byte(value: f32) -> u8 {
    value.round().clamp(0.0, 255.0) as u8
}

/// Rounds a length to whole pixels, never below zero.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "float to integer casts saturate, which is the wanted behaviour"
)]
pub(crate) fn pixels(value: f64) -> u32 {
    value.round().max(0.0) as u32
}

/// Converts an image dimension or coordinate for geometry.
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "image dimensions are far below 2^24, where f32 is exact"
)]
pub(crate) fn real(value: u32) -> f32 {
    value as f32
}

/// Splits a coordinate into its whole and fractional part, starting at zero.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is not negative and float to integer casts saturate"
)]
pub(crate) fn split(value: f32) -> (u32, f32) {
    let value = value.max(0.0);
    (value as u32, value.fract())
}

/// Finds the entry for a value between 0 and 1 in a table that ends at `last`.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is clamped to the range of the table first"
)]
pub(crate) fn step(value: f32, last: u16) -> usize {
    (value.clamp(0.0, 1.0) * f32::from(last) + 0.5) as usize
}

/// Finds the last entry at or below a value between 0 and 1 in a table that
/// ends at `last`.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is clamped to the range of the table first"
)]
pub(crate) fn whole_step(value: f32, last: u16) -> usize {
    (value.clamp(0.0, 1.0) * f32::from(last)) as usize
}
