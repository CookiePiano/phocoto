//! Convolutions with stride 1 and zero padding that keep the size of a map.

use burn::module::Param;
use burn::nn::BatchNorm;
use burn::nn::conv::{Conv2d, DeformConv2d};
use burn::tensor::Tensor;
use rayon::prelude::*;

use super::math::{add_to_rows, narrow, relu};
use super::matrix::{Matrix, Previous, multiply};
use super::tiles::{fill_tiles, tile_rows, with_scratch};
use super::{Grid, Values};

/// Positions that are computed together. Their patches fit into the cache of one core.
pub(super) const TILE: usize = 32;
/// Maximum number of floats gathered per tile so large-channel patches stay in L2 cache.
const MAX_PATCH_FLOATS: usize = 64 * 1024;

/// What follows a convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Activation {
    Linear,
    Relu,
}

/// Convolution weights, ordered so that a product with a patch needs no copies.
#[derive(Debug, Clone)]
pub(crate) struct Kernel {
    size: usize,
    inputs: usize,
    outputs: usize,
    /// `[size, size, inputs, outputs]`
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Kernel {
    pub(crate) fn new(conv: &Conv2d) -> Self {
        Self::from_parameters(conv.weight.val(), conv.bias.as_ref().map(Param::val))
    }

    pub(crate) fn deformable(conv: &DeformConv2d) -> Self {
        Self::from_parameters(conv.weight.val(), conv.bias.as_ref().map(Param::val))
    }

    /// Weighted sum of all channels.
    pub(super) fn projection(weight: &[f32]) -> Self {
        Self {
            size: 1,
            inputs: weight.len(),
            outputs: 1,
            weight: weight.to_vec(),
            bias: vec![0.0],
        }
    }

    fn from_parameters(weight: Tensor<4>, bias: Option<Tensor<1>>) -> Self {
        let [outputs, inputs, size, _] = weight.dims();
        let taps = size * size;
        let source = Values::new(weight);
        let mut weight = vec![0.0; source.len()];
        weight
            .par_chunks_exact_mut(outputs)
            .enumerate()
            .for_each(|(index, row)| {
                let (tap, input) = (index / inputs, index % inputs);
                for (output, value) in row.iter_mut().enumerate() {
                    *value = source[(output * inputs + input) * taps + tap];
                }
            });
        Self {
            size,
            inputs,
            outputs,
            weight,
            bias: bias.map_or_else(|| vec![0.0; outputs], |bias| Values::new(bias).to_vec()),
        }
    }

    /// Merges the batch normalization that follows the convolution into it.
    pub(crate) fn with_norm(mut self, norm: &BatchNorm) -> Self {
        let [gamma, beta] = [&norm.gamma, &norm.beta].map(|values| Values::new(values.val()));
        let [mean, variance] =
            [&norm.running_mean, &norm.running_var].map(|state| Values::new(state.value()));
        let scale: Vec<f64> = gamma
            .iter()
            .zip(variance.iter())
            .map(|(gamma, variance)| {
                f64::from(*gamma) / (f64::from(*variance) + norm.epsilon).sqrt()
            })
            .collect();
        for row in self.weight.chunks_exact_mut(self.outputs) {
            for (weight, scale) in row.iter_mut().zip(&scale) {
                *weight = narrow(f64::from(*weight) * scale);
            }
        }
        for (output, bias) in self.bias.iter_mut().enumerate() {
            let centered = f64::from(*bias) - f64::from(mean[output]);
            *bias = narrow(centered * scale[output] + f64::from(beta[output]));
        }
        self
    }

    /// Computes the outputs of two convolutions of the same input at once.
    pub(crate) fn joined(&self, other: &Self) -> Self {
        assert_eq!(
            (self.size, self.inputs),
            (other.size, other.inputs),
            "both convolutions must read the same patches"
        );
        let weight = self
            .weight
            .chunks_exact(self.outputs)
            .zip(other.weight.chunks_exact(other.outputs))
            .flat_map(|(first, second)| first.iter().chain(second))
            .copied()
            .collect();
        Self {
            outputs: self.outputs + other.outputs,
            weight,
            bias: [self.bias.as_slice(), &other.bias].concat(),
            ..*self
        }
    }

    pub(super) const fn size(&self) -> usize {
        self.size
    }

    pub(super) const fn inputs(&self) -> usize {
        self.inputs
    }

    pub(super) const fn outputs(&self) -> usize {
        self.outputs
    }

    pub(super) fn bias(&self) -> &[f32] {
        &self.bias
    }

    /// Weight of one output for one input at one kernel position.
    pub(super) fn weight(&self, [y, x]: [usize; 2], input: usize, output: usize) -> f32 {
        self.weight[((y * self.size + x) * self.inputs + input) * self.outputs + output]
    }

    /// Number of values in the patch around one position.
    pub(super) const fn patch(&self) -> usize {
        self.size * self.size * self.inputs
    }

    /// Multiplies patches with the weights. The results start `stride` values apart.
    pub(super) fn project(&self, patches: &[f32], out: &mut [f32], stride: usize) {
        multiply(
            out,
            stride,
            Matrix::dense(patches, self.patch()),
            Matrix::dense(&self.weight, self.outputs),
            1.0,
            Previous::Discard,
        );
        add_to_rows(out, stride, &self.bias);
    }

    /// Convolves a whole map.
    pub(super) fn apply(&self, x: Grid<'_>, activation: Activation) -> Vec<f32> {
        assert_eq!(x.channels, self.inputs, "the map must fit the weights");
        let mut out = vec![0.0; x.positions() * self.outputs];
        let max_rows = (MAX_PATCH_FLOATS / self.patch().max(1)).clamp(1, TILE);
        let rows = tile_rows(x.positions(), max_rows);
        fill_tiles(&mut out, self.outputs, rows, |first, tile| {
            let count = tile.len() / self.outputs;
            with_patches(x, self.size, first, count, |patches| {
                self.project(patches, tile, self.outputs);
            });
            if activation == Activation::Relu {
                relu(tile);
            }
        });
        out
    }
}

/// Lends the patches around `count` consecutive positions, one patch per row.
fn with_patches(x: Grid<'_>, size: usize, first: usize, count: usize, work: impl FnOnce(&[f32])) {
    if size == 1 {
        return work(&x.values[first * x.channels..][..count * x.channels]);
    }
    with_scratch([count * size * size * x.channels], |[patches]| {
        gather(x, size, first, patches);
        work(patches);
    });
}

/// Copies the patches around consecutive positions, with zeros outside of the map.
pub(super) fn gather(x: Grid<'_>, size: usize, first: usize, patches: &mut [f32]) {
    let padding = size / 2;
    let line = size * x.channels;
    for (index, patch) in patches.chunks_exact_mut(size * line).enumerate() {
        let position = first + index;
        let (y, column) = (position / x.width, position % x.width);
        let missing_left = padding.saturating_sub(column);
        let missing_right = (column + padding + 1).saturating_sub(x.width);
        let start = (column + missing_left - padding) * x.channels;
        for (step, line) in patch.chunks_exact_mut(line).enumerate() {
            let Some(row) = (y + step)
                .checked_sub(padding)
                .filter(|row| *row < x.height)
            else {
                line.fill(0.0);
                continue;
            };
            let end = line.len() - missing_right * x.channels;
            let (left, rest) = line.split_at_mut(missing_left * x.channels);
            let (inside, right) = rest.split_at_mut(end - left.len());
            left.fill(0.0);
            inside.copy_from_slice(&x.row(row)[start..][..inside.len()]);
            right.fill(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Map, into_tensor};
    use super::*;
    use burn::nn::conv::Conv2dConfig;
    use burn::nn::{BatchNormConfig, PaddingConfig2d};
    use burn::tensor::{Device, Distribution, Tolerance, activation};

    #[test]
    fn apply_should_match_the_burn_operators() {
        let device = Device::flex();
        for (size, [height, width]) in [(1, [5, 9]), (3, [9, 7]), (7, [6, 11])] {
            let padding = size / 2;
            let conv = Conv2dConfig::new([4, 6], [size, size])
                .with_padding(PaddingConfig2d::Explicit(
                    padding, padding, padding, padding,
                ))
                .init(&device);
            let mut norm = BatchNormConfig::new(6).init(&device);
            let state = || Tensor::random([6], Distribution::Uniform(0.5, 2.0), &device);
            norm.gamma = norm.gamma.map(|_| state());
            norm.beta = norm.beta.map(|_| state());
            norm.running_mean.update(state());
            norm.running_var.update(state());

            let x = Tensor::random(
                [1, 4, height, width],
                Distribution::Normal(0.0, 1.0),
                &device,
            );
            let expected = activation::relu(norm.forward(conv.forward(x.clone())));
            let actual = Kernel::new(&conv)
                .with_norm(&norm)
                .apply(Map::new(x).grid(), Activation::Relu);
            into_tensor(actual, [height, width])
                .into_data()
                .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::absolute(1e-5));
        }
    }
}
