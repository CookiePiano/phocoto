//! Element-wise functions, compiled for every supported instruction set.
//!
//! The loops are plain Rust that the compiler vectorizes. `with_simd` builds one
//! version per instruction set and picks the best one at run time.
#![expect(
    clippy::extra_unused_type_parameters,
    clippy::inline_always,
    reason = "`with_simd` selects the instruction set by type and must inline everything"
)]

use macerator::Simd;

const LANES: usize = 16;

/// `e^x` with a relative error below 1e-7. Results stay above the subnormal range.
#[inline(always)]
fn exp(x: f32) -> f32 {
    // Adding this constant rounds to a whole number and leaves that number plus
    // the exponent bias in the lowest bits.
    const ROUND: f32 = 12_583_039.0;
    const LN_2_HIGH: f32 = 355.0 / 512.0;
    const LN_2_LOW: f32 = -2.121_944_4e-4;

    let x = x.clamp(-87.3, 88.0);
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let whole = shifted - ROUND;
    let rest = x - whole * LN_2_HIGH - whole * LN_2_LOW;
    let tail = 0.001_381_461;
    let tail = tail * rest + 0.008_368_71;
    let tail = tail * rest + 0.041_668_39;
    let tail = tail * rest + 0.166_665_21;
    let tail = tail * rest + 0.499_999_94;
    let power_of_two = f32::from_bits(shifted.to_bits() << 23);
    (tail * rest * rest + rest + 1.0) * power_of_two
}

/// Error function with an absolute error below 1e-7.
#[inline(always)]
fn erf(x: f32) -> f32 {
    let size = x.abs().min(4.0);
    let square = size * size;

    let near = 7.854_025e-5;
    let near = near * square - 0.000_801_024_7;
    let near = near * square + 0.005_188_334_3;
    let near = near * square - 0.026_853_817;
    let near = near * square + 0.112_835_854;
    let near = near * square - 0.376_126_26;
    let near = near * square + std::f32::consts::FRAC_2_SQRT_PI;

    let far = 3.557_007_2e-6;
    let far = far * size - 2.843_538e-5;
    let far = far * size - 0.000_138_749_63;
    let far = far * size + 0.003_182_015_4;
    let far = far * size - 0.023_091_642;
    let far = far * size + 0.105_669_06;
    let far = far * size + 0.635_410_13;
    let far = far * size + 1.128_599_6;

    let result = if size < 1.0 {
        near * size
    } else {
        1.0 - exp(-far * size)
    };
    result.copysign(x)
}

#[macerator::with_simd]
pub(super) fn gelu<S: Simd>(values: &mut [f32]) {
    for value in values {
        *value = 0.5 * *value * (1.0 + erf(*value * std::f32::consts::FRAC_1_SQRT_2));
    }
}

#[macerator::with_simd]
pub(super) fn relu<S: Simd>(values: &mut [f32]) {
    for value in values {
        *value = value.max(0.0);
    }
}

#[macerator::with_simd]
pub(super) fn sigmoid<S: Simd>(values: &mut [f32]) {
    for value in values {
        *value = 1.0 / (1.0 + exp(-*value));
    }
}

#[macerator::with_simd]
pub(super) fn add<S: Simd>(values: &mut [f32], other: &[f32]) {
    for (value, other) in values.iter_mut().zip(other) {
        *value += other;
    }
}

/// Adds the same `row` to the start of all rows, which begin `stride` values apart.
#[macerator::with_simd]
pub(super) fn add_to_rows<S: Simd>(values: &mut [f32], stride: usize, row: &[f32]) {
    for values in values.chunks_mut(stride) {
        for (value, other) in values.iter_mut().zip(row) {
            *value += other;
        }
    }
}

/// Adds `other * factor`.
#[macerator::with_simd]
pub(super) fn add_scaled<S: Simd>(values: &mut [f32], other: &[f32], factor: f32) {
    for (value, other) in values.iter_mut().zip(other) {
        *value += other * factor;
    }
}

/// Reduces a slice with one accumulator per vector lane.
#[inline(always)]
fn fold_lanes(values: &[f32], start: f32, step: impl Fn(f32, f32) -> f32) -> [f32; LANES] {
    let (chunks, rest) = values.as_chunks::<LANES>();
    let mut lanes = [start; LANES];
    for chunk in chunks {
        for (lane, value) in lanes.iter_mut().zip(chunk) {
            *lane = step(*lane, *value);
        }
    }
    for (lane, value) in lanes.iter_mut().zip(rest) {
        *lane = step(*lane, *value);
    }
    lanes
}

/// Turns every row of `width` scores into weights that add up to one.
#[macerator::with_simd]
pub(super) fn softmax_rows<S: Simd>(scores: &mut [f32], width: usize) {
    for row in scores.chunks_exact_mut(width) {
        let highest = fold_lanes(row, f32::NEG_INFINITY, f32::max)
            .into_iter()
            .fold(f32::NEG_INFINITY, f32::max);
        for score in row.iter_mut() {
            *score = exp(*score - highest);
        }
        let total: f32 = fold_lanes(row, 0.0, |sum, value| sum + value).iter().sum();
        let scale = 1.0 / total;
        for score in row.iter_mut() {
            *score *= scale;
        }
    }
}

/// Normalizes every row to zero mean and unit variance, then scales and shifts it.
#[macerator::with_simd]
pub(super) fn normalize_rows<S: Simd>(
    values: &mut [f32],
    gamma: &[f32],
    beta: &[f32],
    epsilon: f32,
    inverse_width: f32,
) {
    for row in values.chunks_exact_mut(gamma.len()) {
        let sum: f32 = fold_lanes(row, 0.0, |sum, value| sum + value).iter().sum();
        let mean = sum * inverse_width;
        let squares: f32 = fold_lanes(row, 0.0, |sum, value| {
            let centered = value - mean;
            sum + centered * centered
        })
        .iter()
        .sum();
        let scale = 1.0 / (squares * inverse_width + epsilon).sqrt();
        for ((value, gamma), beta) in row.iter_mut().zip(gamma).zip(beta) {
            *value = (*value - mean) * scale * gamma + beta;
        }
    }
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "sizes and coordinates are far below 2^24 and convert exactly"
)]
#[inline(always)]
pub(super) fn to_f32(value: usize) -> f32 {
    value as f32
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "rounding to the precision of the network is intended"
)]
pub(super) fn narrow(value: f64) -> f32 {
    value as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::host::Values;
    use burn::nn::LayerNormConfig;
    use burn::tensor::{Device, Distribution, Tensor, TensorData, Tolerance, activation};

    /// Covers the interesting range of every function, including both tails.
    fn samples() -> Vec<f32> {
        (-6000_i16..6000)
            .map(|step| f32::from(step) / 500.0)
            .collect()
    }

    fn assert_matches(
        kernel: impl Fn(&mut [f32]),
        operator: impl Fn(Tensor<1>) -> Tensor<1>,
        tolerance: f32,
    ) {
        let mut actual = samples();
        let count = actual.len();
        let input = Tensor::<1>::from_data(TensorData::from(actual.as_slice()), &Device::flex());
        kernel(&mut actual);
        TensorData::new(actual, [count])
            .assert_approx_eq::<f32>(&operator(input).into_data(), Tolerance::absolute(tolerance));
    }

    #[test]
    fn gelu_should_match_the_burn_operator() {
        assert_matches(gelu, activation::gelu, 1e-6);
    }

    #[test]
    fn sigmoid_should_match_the_burn_operator() {
        assert_matches(sigmoid, activation::sigmoid, 2e-7);
    }

    #[test]
    fn softmax_rows_should_match_the_burn_operator() {
        assert_matches(
            |values| softmax_rows(values, 48),
            |x| activation::softmax(x.reshape([250, 48]), 1).reshape([12_000]),
            1e-6,
        );
    }

    #[test]
    fn normalize_rows_should_match_the_burn_module() {
        let device = Device::flex();
        let mut norm = LayerNormConfig::new(50).init(&device);
        let state = || Tensor::random([50], Distribution::Uniform(0.5, 2.0), &device);
        norm.gamma = norm.gamma.map(|_| state());
        norm.beta = norm.beta.map(|beta| beta.map(|_| state()));
        let beta = norm.beta.as_ref().expect("has a bias").val();
        let x = Tensor::<2>::random([20, 50], Distribution::Normal(0.5, 2.0), &device);

        let mut actual = Values::new(x.clone()).to_vec();
        let gamma = Values::new(norm.gamma.val());
        normalize_rows(&mut actual, &gamma, &Values::new(beta), 1e-5, 1.0 / 50.0);
        TensorData::new(actual, [20, 50])
            .assert_approx_eq::<f32>(&norm.forward(x).into_data(), Tolerance::absolute(1e-5));
    }

    #[test]
    fn exp_should_stay_accurate_over_the_whole_range() {
        let worst = (-870_i16..880)
            .map(|step| f32::from(step) / 10.0)
            .map(|x| (f64::from(exp(x)) / f64::from(x).exp() - 1.0).abs())
            .fold(0.0, f64::max);
        assert!(worst < 2e-7, "relative error {worst}");
    }
}
