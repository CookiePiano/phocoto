//! Bilinear sampling for deformable convolutions.
#![expect(
    clippy::extra_unused_type_parameters,
    clippy::inline_always,
    reason = "`with_simd` selects the instruction set by type and must inline everything"
)]

use macerator::Simd;

use super::math::to_f32;

/// Writes the samples of every kernel tap for consecutive output positions, starting
/// at position `first` of a channels-last map of `[height, width, channels]`.
///
/// Every row of `fields` holds a vertical and a horizontal offset per tap, followed
/// by one gain per tap.
#[macerator::with_simd]
pub(super) fn sample<S: Simd>(
    pixels: &[f32],
    shape: [usize; 3],
    size: usize,
    first: usize,
    fields: &[f32],
    samples: &mut [f32],
) {
    let [height, width, channels] = shape;
    let taps = size * size;
    let padding = to_f32(size / 2);
    let pixel =
        |row: usize, column: usize| &pixels[(row * width + column) * channels..][..channels];

    let positions = fields
        .chunks_exact(3 * taps)
        .zip(samples.chunks_exact_mut(taps * channels));
    for (index, (field, samples)) in positions.enumerate() {
        let position = first + index;
        let origin_y = to_f32(position / width) - padding;
        let origin_x = to_f32(position % width) - padding;
        let (offsets, gains) = field.split_at(2 * taps);

        let taps = samples
            .chunks_exact_mut(channels)
            .zip(gains)
            .zip(offsets.as_chunks::<2>().0);
        for (tap, ((sample, &gain), [offset_y, offset_x])) in taps.enumerate() {
            let y = origin_y + to_f32(tap / size) + offset_y;
            let x = origin_x + to_f32(tap % size) + offset_x;
            let (top, left) = (y.floor(), x.floor());
            let (down, right) = (y - top, x - left);
            let rows = [index_below(top, height), index_below(top + 1.0, height)];
            let columns = [index_below(left, width), index_below(left + 1.0, width)];
            let shares = [
                (1.0 - down) * (1.0 - right) * gain,
                (1.0 - down) * right * gain,
                down * (1.0 - right) * gain,
                down * right * gain,
            ];
            if let ([Some(r0), Some(r1)], [Some(c0), Some(c1)]) = (rows, columns) {
                let corners = pixel(r0, c0)
                    .iter()
                    .zip(pixel(r0, c1))
                    .zip(pixel(r1, c0))
                    .zip(pixel(r1, c1));
                for (sample, (((p00, p01), p10), p11)) in sample.iter_mut().zip(corners) {
                    *sample = shares[0] * p00 + shares[1] * p01 + shares[2] * p10 + shares[3] * p11;
                }
                continue;
            }
            sample.fill(0.0);
            for (corner, share) in shares.into_iter().enumerate() {
                if let (Some(row), Some(column)) = (rows[corner / 2], columns[corner % 2]) {
                    for (sample, value) in sample.iter_mut().zip(pixel(row, column)) {
                        *sample += share * value;
                    }
                }
            }
        }
    }
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is checked to be a non-negative whole number below the limit"
)]
#[inline(always)]
fn index_below(value: f32, limit: usize) -> Option<usize> {
    (value >= 0.0 && value < to_f32(limit)).then_some(value as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::host::{Values, into_tensor};
    use burn::tensor::ops::DeformConvOptions;
    use burn::tensor::{Device, Distribution, Tensor, Tolerance};

    fn random(shape: [usize; 4], spread: f64) -> Tensor<4> {
        Tensor::random(shape, Distribution::Normal(0.0, spread), &Device::flex())
    }

    #[test]
    fn sample_should_match_the_burn_operator() {
        const SHAPE: [usize; 3] = [9, 11, 5];
        let [height, width, channels] = SHAPE;
        for size in [1, 3, 7] {
            let taps = size * size;
            let x = random([1, channels, height, width], 1.0);
            // Offsets this large often leave the map.
            let offset = random([1, 2 * taps, height, width], 3.0);
            let gain = random([1, taps, height, width], 1.0);
            // Passes every channel of every tap on, so that the operator returns samples.
            let weight = Tensor::<2>::eye(taps * channels, &Device::flex())
                .reshape([taps * channels, size, size, channels])
                .permute([0, 3, 1, 2]);
            let expected = burn::tensor::module::deform_conv2d(
                x.clone(),
                offset.clone(),
                weight,
                Some(gain.clone()),
                None,
                DeformConvOptions::new([1, 1], [size / 2, size / 2], [1, 1], 1, 1),
            );
            let channels_last = |x: Tensor<4>| Values::new(x.permute([0, 2, 3, 1]));
            let pixels = channels_last(x);
            let fields = channels_last(Tensor::cat(vec![offset, gain], 1));
            let mut samples = vec![f32::NAN; height * width * taps * channels];
            sample(&pixels, SHAPE, size, 0, &fields, &mut samples);
            into_tensor(samples, [height, width])
                .into_data()
                .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::absolute(1e-4));
        }
    }
}
