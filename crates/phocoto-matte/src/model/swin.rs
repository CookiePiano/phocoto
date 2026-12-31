//! Swin Transformer (tiny) backbone.
//!
//! Ported from the MIT licensed reference by Microsoft that `BiRefNet` embeds.

use std::collections::HashMap;
use std::sync::OnceLock;

use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::softmax;
use burn::tensor::{Device, Int, Tensor, TensorData};

use super::host::{self, Dense, Norm, SwinBlock, Values};
use crate::INPUT_SIZE;

const EMBED_DIM: usize = 96;
const PATCH_SIZE: usize = 4;
const WINDOW: usize = 7;
const SHIFT: usize = WINDOW / 2;
const WINDOW_AREA: usize = WINDOW * WINDOW;
const RELATIVE_SPAN: usize = 2 * WINDOW - 1;
const MLP_RATIO: usize = 4;
const DEPTHS: [usize; 4] = [2, 2, 6, 2];
const HEADS: [usize; 4] = [3, 6, 12, 24];
/// Large enough to zero a softmax weight, small enough for half precision.
const MASKED: f32 = -100.0;

/// Feature maps of the four stages, from fine to coarse.
pub(crate) type Pyramid = [Tensor<4>; 4];

#[derive(Module, Debug)]
pub(crate) struct SwinTransformer {
    patch_embed: PatchEmbed,
    layers: Vec<Stage>,
    norm0: LayerNorm,
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
}

impl SwinTransformer {
    pub(crate) fn new(device: &Device) -> Self {
        let dim = |stage: usize| EMBED_DIM << stage;
        let norm = |stage: usize| LayerNormConfig::new(dim(stage)).init(device);
        let index = Tensor::from_data(
            TensorData::new(relative_position_index(), [WINDOW_AREA * WINDOW_AREA]),
            device,
        );
        let stage_padded = |input: usize, stage: usize| {
            let mut edge = input / PATCH_SIZE;
            for _ in 0..stage {
                edge = edge.div_ceil(2);
            }
            let padded = edge.next_multiple_of(WINDOW);
            [padded, padded]
        };
        let mut cached_masks: HashMap<[usize; 2], Tensor<4>> = HashMap::new();
        // The kernels for the processor build their own, much smaller masks.
        let sizes: &[usize] = if *device == Device::flex() {
            &[]
        } else {
            &[INPUT_SIZE, INPUT_SIZE / 2]
        };
        let mut mask_for = |padded: [usize; 2]| {
            cached_masks
                .entry(padded)
                .or_insert_with(|| mask_tensor(padded, device))
                .clone()
        };
        Self {
            patch_embed: PatchEmbed::new(device),
            layers: (0..DEPTHS.len())
                .map(|stage| {
                    let masks = sizes
                        .iter()
                        .map(|size| stage_padded(*size, stage))
                        .map(|padded| (padded, mask_for(padded)))
                        .collect();
                    Stage {
                        blocks: (0..DEPTHS[stage])
                            .map(|_| Block::new(dim(stage), HEADS[stage], device))
                            .collect(),
                        downsample: (stage + 1 < DEPTHS.len())
                            .then(|| PatchMerging::new(dim(stage), device)),
                        cache: StageCache {
                            index: index.clone(),
                            masks,
                        },
                        host_cache: OnceLock::new(),
                    }
                })
                .collect(),
            norm0: norm(0),
            norm1: norm(1),
            norm2: norm(2),
            norm3: norm(3),
        }
    }

    /// Runs the backbone on a `[1, 3, height, width]` image.
    pub(crate) fn forward(&self, image: Tensor<4>) -> Pyramid {
        let mut tokens = Some(self.patch_embed.forward(image));
        let norms = [&self.norm0, &self.norm1, &self.norm2, &self.norm3];
        std::array::from_fn(|stage| {
            let layer = &self.layers[stage];
            let output = layer.forward(tokens.take().expect("every stage but the last sets it"));
            tokens = layer
                .downsample
                .as_ref()
                .map(|downsample| downsample.forward(output.clone()));
            norms[stage].forward(output).permute([0, 3, 1, 2])
        })
    }
}

#[derive(Module, Debug)]
struct PatchEmbed {
    proj: Conv2d,
    norm: LayerNorm,
}

impl PatchEmbed {
    fn new(device: &Device) -> Self {
        Self {
            proj: Conv2dConfig::new([3, EMBED_DIM], [PATCH_SIZE, PATCH_SIZE])
                .with_stride([PATCH_SIZE, PATCH_SIZE])
                .init(device),
            norm: LayerNormConfig::new(EMBED_DIM).init(device),
        }
    }

    /// Returns channels-last tokens: `[1, height / 4, width / 4, channels]`.
    fn forward(&self, image: Tensor<4>) -> Tensor<4> {
        self.norm
            .forward(self.proj.forward(image).permute([0, 2, 3, 1]))
    }
}

#[derive(Debug, Clone)]
struct StageCache {
    index: Tensor<1, Int>,
    masks: Vec<([usize; 2], Tensor<4>)>,
}

fn mask_tensor(padded: [usize; 2], device: &Device) -> Tensor<4> {
    let windows = padded[0] / WINDOW * (padded[1] / WINDOW);
    Tensor::from_data(
        TensorData::new(
            shifted_window_mask(padded),
            [windows, 1, WINDOW_AREA, WINDOW_AREA],
        ),
        device,
    )
}

#[derive(Debug, Clone)]
struct HostStage {
    masks: Vec<f32>,
    blocks: Vec<SwinBlock>,
}

#[derive(Module, Debug)]
struct Stage {
    blocks: Vec<Block>,
    downsample: Option<PatchMerging>,
    #[module(skip)]
    cache: StageCache,
    #[module(skip)]
    host_cache: OnceLock<HostStage>,
}

impl Stage {
    fn forward(&self, tokens: Tensor<4>) -> Tensor<4> {
        if host::holds(&tokens) {
            self.forward_on_host(tokens)
        } else {
            self.forward_with_burn(tokens)
        }
    }

    fn forward_on_host(&self, tokens: Tensor<4>) -> Tensor<4> {
        let shape = tokens.dims();
        let host = self.host_cache.get_or_init(|| {
            let index = relative_position_index();
            HostStage {
                masks: shifted_window_mask([2 * WINDOW, 2 * WINDOW]),
                blocks: self
                    .blocks
                    .iter()
                    .enumerate()
                    .map(|(position, block)| {
                        let shift = if position % 2 == 1 { SHIFT } else { 0 };
                        block.on_host(shift, &index)
                    })
                    .collect(),
            }
        });
        let [_, height, width, channels] = shape;
        let windows = height.div_ceil(WINDOW) * width.div_ceil(WINDOW);
        let mut attended = vec![0.0; windows * WINDOW_AREA * channels];
        let mut tokens = tokens
            .into_data()
            .try_into_vec()
            .expect("the CPU backend computes in f32");
        for block in &host.blocks {
            block.apply(&mut tokens, &mut attended, [height, width], &host.masks);
        }
        Tensor::from_data(TensorData::new(tokens, shape), &Device::flex())
    }

    fn forward_with_burn(&self, tokens: Tensor<4>) -> Tensor<4> {
        let [_, height, width, _] = tokens.dims();
        let padded = [
            height.next_multiple_of(WINDOW),
            width.next_multiple_of(WINDOW),
        ];
        let index = self.cache.index.clone();
        let mask = self
            .cache
            .masks
            .iter()
            .find_map(|(shape, cached)| (*shape == padded).then(|| cached.clone()))
            .unwrap_or_else(|| mask_tensor(padded, &tokens.device()));
        self.blocks
            .iter()
            .enumerate()
            .fold(tokens, |tokens, (position, block)| {
                let shifted = (position % 2 == 1).then(|| mask.clone());
                block.forward(tokens, padded, index.clone(), shifted)
            })
    }
}

#[derive(Module, Debug)]
struct Block {
    norm1: LayerNorm,
    attn: WindowAttention,
    norm2: LayerNorm,
    mlp: Mlp,
}

impl Block {
    fn new(dim: usize, heads: usize, device: &Device) -> Self {
        Self {
            norm1: LayerNormConfig::new(dim).init(device),
            attn: WindowAttention::new(dim, heads, device),
            norm2: LayerNormConfig::new(dim).init(device),
            mlp: Mlp::new(dim, device),
        }
    }

    fn on_host(&self, shift: usize, index: &[i32]) -> SwinBlock {
        SwinBlock {
            norm1: Norm::new(&self.norm1),
            qkv: Dense::new(&self.attn.qkv),
            proj: Dense::new(&self.attn.proj),
            norm2: Norm::new(&self.norm2),
            fc1: Dense::new(&self.mlp.fc1),
            fc2: Dense::new(&self.mlp.fc2),
            heads: self.attn.heads,
            window: WINDOW,
            shift,
            bias: self.attn.bias_on_host(index),
        }
    }

    /// A present `mask` selects the shifted variant of the block.
    fn forward(
        &self,
        tokens: Tensor<4>,
        [padded_height, padded_width]: [usize; 2],
        index: Tensor<1, Int>,
        mask: Option<Tensor<4>>,
    ) -> Tensor<4> {
        const SHIFT_BY: i64 = 3;
        const { assert!(SHIFT == 3, "SHIFT_BY mirrors SHIFT as a signed value") };

        let [batch, height, width, channels] = tokens.dims();
        let shifted = mask.is_some();

        let mut x = pad_end(
            self.norm1.forward(tokens.clone()),
            [padded_height - height, padded_width - width],
        );
        if shifted {
            x = x.roll(&[-SHIFT_BY, -SHIFT_BY], &[1, 2]);
        }
        let windows = self.attn.forward(window_partition(x), index, mask);
        x = window_reverse(windows, [padded_height, padded_width]);
        if shifted {
            x = x.roll(&[SHIFT_BY, SHIFT_BY], &[1, 2]);
        }
        let x = tokens + x.slice([0..batch, 0..height, 0..width, 0..channels]);
        x.clone() + self.mlp.forward(self.norm2.forward(x))
    }
}

#[derive(Module, Debug)]
struct WindowAttention {
    relative_position_bias_table: Param<Tensor<2>>,
    qkv: Linear,
    proj: Linear,
    heads: usize,
    #[module(skip)]
    cached_bias: OnceLock<Tensor<4>>,
}

impl WindowAttention {
    fn new(dim: usize, heads: usize, device: &Device) -> Self {
        Self {
            relative_position_bias_table: Param::from_tensor(Tensor::zeros(
                [RELATIVE_SPAN * RELATIVE_SPAN, heads],
                device,
            )),
            qkv: LinearConfig::new(dim, dim * 3).init(device),
            proj: LinearConfig::new(dim, dim).init(device),
            heads,
            cached_bias: OnceLock::new(),
        }
    }

    /// Position bias for every head, query and key.
    fn bias_on_host(&self, index: &[i32]) -> Vec<f32> {
        let table = Values::new(self.relative_position_bias_table.val());
        (0..self.heads)
            .flat_map(|head| {
                let rows = table.chunks_exact(self.heads).map(move |row| row[head]);
                let column: Vec<f32> = rows.collect();
                index
                    .iter()
                    .map(move |row| column[usize::try_from(*row).expect("rows are positive")])
            })
            .collect()
    }

    fn forward(
        &self,
        windows: Tensor<3>,
        index: Tensor<1, Int>,
        mask: Option<Tensor<4>>,
    ) -> Tensor<3> {
        let [count, area, channels] = windows.dims();
        let head_dim = channels / self.heads;
        let [q, k, v] = self
            .qkv
            .forward(windows)
            .reshape([count, area, 3, self.heads, head_dim])
            .permute([2, 0, 3, 1, 4])
            .split(1, 0)
            .try_into()
            .map(|parts: [Tensor<5>; 3]| parts.map(|part| part.squeeze_dim::<4>(0)))
            .expect("qkv always splits into three parts");

        let scale = 1.0 / f64::from(u32::try_from(head_dim).expect("small dimension")).sqrt();
        let bias = self
            .cached_bias
            .get_or_init(|| {
                self.relative_position_bias_table
                    .val()
                    .select(0, index)
                    .reshape([area, area, self.heads])
                    .permute([2, 0, 1])
                    .unsqueeze::<4>()
            })
            .clone();
        let mut scores = (q * scale).matmul(k.swap_dims(2, 3)) + bias;
        if let Some(mask) = mask {
            scores = scores + mask;
        }
        let mixed = softmax(scores, 3).matmul(v);
        self.proj
            .forward(mixed.swap_dims(1, 2).reshape([count, area, channels]))
    }
}

#[derive(Module, Debug)]
struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    fn new(dim: usize, device: &Device) -> Self {
        Self {
            fc1: LinearConfig::new(dim, dim * MLP_RATIO).init(device),
            fc2: LinearConfig::new(dim * MLP_RATIO, dim).init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.fc2.forward(Gelu::new().forward(self.fc1.forward(x)))
    }
}

#[derive(Module, Debug)]
struct PatchMerging {
    reduction: Linear,
    norm: LayerNorm,
}

impl PatchMerging {
    fn new(dim: usize, device: &Device) -> Self {
        Self {
            reduction: LinearConfig::new(4 * dim, 2 * dim)
                .with_bias(false)
                .init(device),
            norm: LayerNormConfig::new(4 * dim).init(device),
        }
    }

    fn forward(&self, tokens: Tensor<4>) -> Tensor<4> {
        let [_, height, width, _] = tokens.dims();
        let tokens = pad_end(tokens, [height % 2, width % 2]);
        self.reduction
            .forward(self.norm.forward(merge_neighbours(tokens)))
    }
}

/// Concatenates each 2x2 neighbourhood in the reference order:
/// top-left, bottom-left, top-right, bottom-right.
fn merge_neighbours(tokens: Tensor<4>) -> Tensor<4> {
    let [batch, height, width, channels] = tokens.dims();
    tokens
        .reshape([batch, height / 2, 2, width / 2, 2, channels])
        .permute([0, 1, 3, 4, 2, 5])
        .reshape([batch, height / 2, width / 2, 4 * channels])
}

/// Zero-pads the bottom and right edges of channels-last tokens.
fn pad_end(tokens: Tensor<4>, [bottom, right]: [usize; 2]) -> Tensor<4> {
    if bottom == 0 && right == 0 {
        return tokens;
    }
    let [batch, height, width, channels] = tokens.dims();
    let padded = Tensor::zeros(
        [batch, height + bottom, width + right, channels],
        &tokens.device(),
    );
    padded.slice_assign([0..batch, 0..height, 0..width, 0..channels], tokens)
}

fn window_partition(tokens: Tensor<4>) -> Tensor<3> {
    let [batch, height, width, channels] = tokens.dims();
    let (rows, columns) = (height / WINDOW, width / WINDOW);
    tokens
        .reshape([batch, rows, WINDOW, columns, WINDOW, channels])
        .permute([0, 1, 3, 2, 4, 5])
        .reshape([batch * rows * columns, WINDOW_AREA, channels])
}

fn window_reverse(windows: Tensor<3>, [height, width]: [usize; 2]) -> Tensor<4> {
    let [count, _, channels] = windows.dims();
    let (rows, columns) = (height / WINDOW, width / WINDOW);
    let batch = count / (rows * columns);
    windows
        .reshape([batch, rows, columns, WINDOW, WINDOW, channels])
        .permute([0, 1, 3, 2, 4, 5])
        .reshape([batch, height, width, channels])
}

/// Row of the bias table for every (query, key) pair inside one window.
fn relative_position_index() -> Vec<i32> {
    let coordinate = |token: usize| (token / WINDOW, token % WINDOW);
    (0..WINDOW_AREA)
        .flat_map(|query| (0..WINDOW_AREA).map(move |key| (query, key)))
        .map(|(query, key)| {
            let ((query_row, query_column), (key_row, key_column)) =
                (coordinate(query), coordinate(key));
            let row = query_row + WINDOW - 1 - key_row;
            let column = query_column + WINDOW - 1 - key_column;
            i32::try_from(row * RELATIVE_SPAN + column).expect("bias table index is tiny")
        })
        .collect()
}

/// Attention bias that keeps tokens from different image regions apart after
/// the cyclic shift, flattened as `[windows, area, area]`.
fn shifted_window_mask([height, width]: [usize; 2]) -> Vec<f32> {
    let band = |position: usize, length: usize| {
        usize::from(position >= length - WINDOW) + usize::from(position >= length - SHIFT)
    };
    let mut mask = Vec::with_capacity(height * width * WINDOW_AREA);
    for top in (0..height).step_by(WINDOW) {
        for left in (0..width).step_by(WINDOW) {
            let regions: [usize; WINDOW_AREA] = std::array::from_fn(|token| {
                band(top + token / WINDOW, height) * 3 + band(left + token % WINDOW, width)
            });
            for query in regions {
                mask.extend(regions.map(|key| if key == query { 0.0 } else { MASKED }));
            }
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Distribution, Tolerance};

    fn sequence(shape: [usize; 4]) -> Tensor<4> {
        let count = i64::try_from(shape.iter().product::<usize>()).expect("small");
        Tensor::<1, Int>::arange(0..count, &Device::flex())
            .float()
            .reshape(shape)
    }

    fn values(tensor: Tensor<4>) -> Vec<f32> {
        tensor.into_data().try_to_vec().expect("f32 tensor")
    }

    #[test]
    fn stage_should_match_burn_in_main_memory() {
        let device = Device::flex();
        let stage = Stage {
            blocks: (0..2).map(|_| Block::new(12, 3, &device)).collect(),
            downsample: None,
            cache: StageCache {
                index: Tensor::from_data(
                    TensorData::new(relative_position_index(), [WINDOW_AREA * WINDOW_AREA]),
                    &device,
                ),
                masks: Vec::new(),
            },
            host_cache: OnceLock::new(),
        };
        let tokens = Tensor::random([1, 16, 21, 12], Distribution::Normal(0.0, 1.0), &device);
        stage
            .forward_on_host(tokens.clone())
            .into_data()
            .assert_approx_eq::<f32>(
                &stage.forward_with_burn(tokens).into_data(),
                Tolerance::absolute(1e-4),
            );
    }

    #[test]
    fn window_reverse_should_undo_window_partition() {
        let tokens = sequence([1, 14, 21, 2]);
        let restored = window_reverse(window_partition(tokens.clone()), [14, 21]);
        assert_eq!(values(restored), values(tokens), "round trip is lossless");
    }

    #[test]
    fn merge_neighbours_should_follow_reference_channel_order() {
        let merged = merge_neighbours(sequence([1, 2, 4, 1]));
        assert_eq!(
            values(merged),
            [0.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0],
            "order is top-left, bottom-left, top-right, bottom-right"
        );
    }

    #[test]
    fn relative_position_index_should_match_reference_corners() {
        let index = relative_position_index();
        let corners = [
            index[0],
            index[WINDOW_AREA - 1],
            index[WINDOW_AREA * WINDOW_AREA - 1],
            index[WINDOW_AREA * (WINDOW_AREA - 1)],
        ];
        assert_eq!(corners, [84, 0, 84, 168], "values come from the reference");
    }

    #[test]
    fn shifted_window_mask_should_only_separate_wrapped_regions() {
        let mask = shifted_window_mask([14, 14]);
        let window = WINDOW_AREA * WINDOW_AREA;
        let blocked: Vec<usize> = mask
            .chunks(window)
            .map(|chunk| chunk.iter().filter(|value| **value < 0.0).count())
            .collect();
        assert_eq!(
            blocked,
            [0, 1176, 1176, 1776],
            "only windows touching the wrapped edge are masked"
        );
    }

    #[test]
    fn pad_end_should_append_zeros() {
        let padded = pad_end(sequence([1, 1, 2, 1]) + 1.0, [1, 1]);
        assert_eq!(
            values(padded),
            [1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            "original values stay at the top left"
        );
    }
}
