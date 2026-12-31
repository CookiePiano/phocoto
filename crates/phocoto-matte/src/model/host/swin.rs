//! Transformer blocks of the backbone.

use burn::nn::{LayerNorm, Linear};

use super::Values;
use super::math::{add, add_to_rows, gelu, normalize_rows, softmax_rows, to_f32};
use super::matrix::{Matrix, Previous, multiply};
use super::tiles::{fill_tiles, tile_rows, with_scratch};

/// Tokens that are computed together. Their hidden features fit into the cache of
/// one core.
const TILE: usize = 64;
/// Default of both `PyTorch` and Burn, which do not store it with the weights.
const EPSILON: f32 = 1e-5;

/// Layer normalization that shares the weights of a Burn module.
#[derive(Debug, Clone)]
pub(crate) struct Norm {
    gamma: Values,
    beta: Values,
}

impl Norm {
    pub(crate) fn new(norm: &LayerNorm) -> Self {
        let beta = norm.beta.as_ref().expect("the backbone uses a bias");
        Self {
            gamma: Values::new(norm.gamma.val()),
            beta: Values::new(beta.val()),
        }
    }

    fn apply(&self, tokens: &mut [f32]) {
        let inverse_width = 1.0 / to_f32(self.gamma.len());
        normalize_rows(tokens, &self.gamma, &self.beta, EPSILON, inverse_width);
    }
}

/// Dense layer that shares the weights of a Burn module.
#[derive(Debug, Clone)]
pub(crate) struct Dense {
    weight: Values,
    bias: Values,
}

impl Dense {
    pub(crate) fn new(linear: &Linear) -> Self {
        let bias = linear.bias.as_ref().expect("the blocks use a bias");
        Self {
            weight: Values::new(linear.weight.val()),
            bias: Values::new(bias.val()),
        }
    }

    fn outputs(&self) -> usize {
        self.bias.len()
    }

    fn apply(&self, tokens: &[f32], out: &mut [f32], previous: Previous) {
        let inputs = self.weight.len() / self.outputs();
        multiply(
            out,
            self.outputs(),
            Matrix::dense(tokens, inputs),
            Matrix::dense(&self.weight, self.outputs()),
            1.0,
            previous,
        );
        add_to_rows(out, self.outputs(), &self.bias);
    }
}

/// Weights and layout of one block.
#[derive(Debug, Clone)]
pub(crate) struct SwinBlock {
    pub(crate) norm1: Norm,
    pub(crate) qkv: Dense,
    pub(crate) proj: Dense,
    pub(crate) norm2: Norm,
    pub(crate) fc1: Dense,
    pub(crate) fc2: Dense,
    pub(crate) heads: usize,
    /// Edge of the square attention windows.
    pub(crate) window: usize,
    /// Distance by which the windows are shifted.
    pub(crate) shift: usize,
    /// Position bias for every head, query and key.
    pub(crate) bias: Vec<f32>,
}

impl SwinBlock {
    /// Updates channels-last tokens in place.
    pub(crate) fn apply(
        &self,
        tokens: &mut [f32],
        attended: &mut [f32],
        [height, width]: [usize; 2],
        masks: &[f32],
    ) {
        let channels = tokens.len() / (height * width);
        let windows = Windows {
            size: [height, width],
            grid: [height.div_ceil(self.window), width.div_ceil(self.window)],
            window: self.window,
            shift: self.shift,
        };
        let area = self.window * self.window;
        let attended = &mut attended[..windows.count() * area * channels];
        let source = &*tokens;
        let count = tile_rows(windows.count(), 4);
        fill_tiles(attended, area * channels, count, |first, out| {
            self.attend(source, windows, first, out, masks);
        });

        let rows = tile_rows(height * width, TILE);
        fill_tiles(tokens, channels, rows, |first, tokens| {
            for (index, token) in tokens.chunks_exact_mut(channels).enumerate() {
                let slot = windows.slot(first + index);
                add(token, &attended[slot * channels..][..channels]);
            }
            self.expand(tokens);
        });
    }

    /// Computes the attention of consecutive windows.
    fn attend(
        &self,
        tokens: &[f32],
        windows: Windows,
        first: usize,
        out: &mut [f32],
        masks: &[f32],
    ) {
        let area = self.window * self.window;
        let channels = self.proj.outputs();
        let head = channels / self.heads;
        let scale = to_f32(head).sqrt().recip();
        let lengths = [out.len(), 3 * out.len(), area * area];
        with_scratch(lengths, |[inputs, qkv, scores]| {
            let slots = first * area..;
            for (token, slot) in inputs.chunks_exact_mut(channels).zip(slots.clone()) {
                match windows.source(slot) {
                    Some(position) => {
                        token.copy_from_slice(&tokens[position * channels..][..channels]);
                    }
                    None => token.fill(0.0),
                }
            }
            self.norm1.apply(inputs);
            for (token, slot) in inputs.chunks_exact_mut(channels).zip(slots) {
                if windows.source(slot).is_none() {
                    token.fill(0.0);
                }
            }
            self.qkv.apply(inputs, qkv, Previous::Discard);

            let mixed = inputs;
            let pairs = mixed
                .chunks_exact_mut(area * channels)
                .zip(qkv.chunks_exact(3 * area * channels));
            for (index, (mixed, qkv)) in pairs.enumerate() {
                let wrap = windows.wrap(first + index);
                let mask = (self.shift > 0 && wrap > 0)
                    .then(|| &masks[wrap * area * area..][..area * area]);
                for (position, bias) in self.bias.chunks_exact(area * area).enumerate() {
                    let part = |index: usize| {
                        let start = index * channels + position * head;
                        Matrix::spread(&qkv[start..], [area, head], 3 * channels)
                    };
                    let [query, key, value] = [part(0), part(1), part(2)];
                    let discard = Previous::Discard;
                    multiply(scores, area, query, key.transposed(), scale, discard);
                    add(scores, bias);
                    if let Some(mask) = mask {
                        add(scores, mask);
                    }
                    softmax_rows(scores, area);
                    let mixed = &mut mixed[position * head..];
                    let weights = Matrix::dense(scores, area);
                    multiply(mixed, channels, weights, value, 1.0, discard);
                }
            }
            self.proj.apply(mixed, out, Previous::Discard);
        });
    }

    /// Adds the results of the two dense layers.
    fn expand(&self, tokens: &mut [f32]) {
        let hidden = tokens.len() / self.fc2.outputs() * self.fc1.outputs();
        with_scratch([tokens.len(), hidden], |[inputs, hidden]| {
            inputs.copy_from_slice(tokens);
            self.norm2.apply(inputs);
            self.fc1.apply(inputs, hidden, Previous::Discard);
            gelu(hidden);
            self.fc2.apply(hidden, tokens, Previous::Keep);
        });
    }
}

/// How the tokens of a map are distributed over attention windows.
///
/// The map is padded to whole windows and rolled by `shift` before it is cut. A slot
/// is the place of a token in the list of all tokens of all windows.
#[derive(Debug, Clone, Copy)]
struct Windows {
    size: [usize; 2],
    grid: [usize; 2],
    window: usize,
    shift: usize,
}

impl Windows {
    fn count(&self) -> usize {
        self.grid[0] * self.grid[1]
    }

    /// Position of the token in a slot, or `None` for padding.
    fn source(&self, slot: usize) -> Option<usize> {
        let area = self.window * self.window;
        let (window, token) = (slot / area, slot % area);
        let place = [
            window / self.grid[1] * self.window + token / self.window,
            window % self.grid[1] * self.window + token % self.window,
        ];
        let [y, x] = std::array::from_fn(|axis| {
            (place[axis] + self.shift) % (self.grid[axis] * self.window)
        });
        (y < self.size[0] && x < self.size[1]).then_some(y * self.size[1] + x)
    }

    /// Slot of the token at a position of the map.
    fn slot(&self, position: usize) -> usize {
        let place = [position / self.size[1], position % self.size[1]];
        let [y, x] = std::array::from_fn(|axis| {
            let length = self.grid[axis] * self.window;
            (place[axis] + length - self.shift) % length
        });
        let window = y / self.window * self.grid[1] + x / self.window;
        window * self.window * self.window + y % self.window * self.window + x % self.window
    }

    /// Index of the attention mask of a window.
    fn wrap(&self, window: usize) -> usize {
        let (row, column) = (window / self.grid[1], window % self.grid[1]);
        usize::from(row + 1 == self.grid[0]) * 2 + usize::from(column + 1 == self.grid[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_should_find_every_token_again() {
        let windows = Windows {
            size: [10, 16],
            grid: [2, 3],
            window: 7,
            shift: 3,
        };
        let found: Vec<Option<usize>> = (0..160)
            .map(|position| windows.source(windows.slot(position)))
            .collect();
        let expected: Vec<Option<usize>> = (0..160).map(Some).collect();
        assert_eq!(found, expected, "both directions describe the same layout");
    }
}
