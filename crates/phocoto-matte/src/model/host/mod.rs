//! Kernels that run the network on the processor.
//!
//! Burn's CPU backend computes many operations on a single core and stores every
//! intermediate result in full. The kernels in this module replace whole groups of
//! operations instead: they work on tiles that stay in the cache of one core and
//! spread the tiles over all cores. Inputs and results are ordinary Burn tensors.
//! Dense layers share their weights with the Burn modules, while convolutions keep a
//! reordered copy.

mod conv;
mod decoder;
mod deform;
mod exit;
mod math;
mod matrix;
mod resize;
mod swin;
mod tiles;

use std::ops::Deref;

use burn::backend::Flex;
use burn::backend::tensor::FloatTensor;
use burn::tensor::{Device, Tensor, TensorData};
use rayon::prelude::*;

pub(crate) use conv::Kernel;
pub(crate) use decoder::{Aspp, Climb, DecoderBlock, Deformable, ImageBlock};
pub(crate) use exit::Exit;
pub(crate) use resize::join_scaled;
pub(crate) use swin::{Dense, Norm, SwinBlock};

/// Whether a tensor lives in main memory, where these kernels can reach it.
pub(crate) fn holds<const D: usize>(tensor: &Tensor<D>) -> bool {
    tensor.device() == Device::flex()
}

/// Read access to a tensor in main memory without copying it.
#[derive(Debug, Clone)]
pub(crate) struct Values(FloatTensor<Flex>);

impl Values {
    pub(crate) fn new<const D: usize>(tensor: Tensor<D>) -> Self {
        let tensor = tensor
            .try_into_primitive::<Flex>()
            .expect("callers check that the tensor is in main memory");
        Self(tensor.to_contiguous())
    }
}

impl Deref for Values {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        self.0.storage()
    }
}

/// Channels-last feature map that shares its memory with a tensor.
#[derive(Debug)]
pub(crate) struct Map {
    values: Values,
    height: usize,
    width: usize,
    channels: usize,
}

impl Map {
    /// Views a `[1, channels, height, width]` tensor. Tensors made by
    /// [`into_tensor`] already have the right order in memory.
    pub(crate) fn new(x: Tensor<4>) -> Self {
        let [batch, channels, height, width] = x.dims();
        assert_eq!(batch, 1, "the network processes one picture at a time");
        Self {
            values: Values::new(x.permute([0, 2, 3, 1])),
            height,
            width,
            channels,
        }
    }

    pub(crate) fn grid(&self) -> Grid<'_> {
        Grid {
            values: &self.values,
            height: self.height,
            width: self.width,
            channels: self.channels,
        }
    }
}

/// Borrowed channels-last feature map.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Grid<'a> {
    values: &'a [f32],
    height: usize,
    width: usize,
    channels: usize,
}

impl<'a> Grid<'a> {
    fn new(values: &'a [f32], [height, width]: [usize; 2]) -> Self {
        Self {
            values,
            height,
            width,
            channels: values.len() / (height * width),
        }
    }

    fn size(&self) -> [usize; 2] {
        [self.height, self.width]
    }

    fn positions(&self) -> usize {
        self.height * self.width
    }

    fn row(&self, y: usize) -> &'a [f32] {
        let length = self.width * self.channels;
        &self.values[y * length..][..length]
    }
}

/// Wraps channels-last values as a `[1, channels, height, width]` tensor.
pub(crate) fn into_tensor(values: Vec<f32>, [height, width]: [usize; 2]) -> Tensor<4> {
    let channels = values.len() / (height * width);
    Tensor::from_data(
        TensorData::new(values, [1, height, width, channels]),
        &Device::flex(),
    )
    .permute([0, 3, 1, 2])
}

/// Applies sigmoid and quantises a host tensor directly to 8-bit mask values.
pub(crate) fn sigmoid_to_bytes(logits: Tensor<4>) -> Vec<u8> {
    let values = Values::new(logits);
    let mut mask = vec![0_u8; values.len()];
    mask.par_chunks_mut(4096)
        .zip(values.par_chunks(4096))
        .for_each(|(out, chunk)| {
            let mut probs = [0.0_f32; 4096];
            let slice = &mut probs[..chunk.len()];
            slice.copy_from_slice(chunk);
            math::sigmoid(slice);
            for (dst, &prob) in out.iter_mut().zip(slice.iter()) {
                *dst = to_byte(prob * 255.0);
            }
        });
    mask
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to 0..=255 before casting"
)]
fn to_byte(value: f32) -> u8 {
    value.round().clamp(0.0, 255.0) as u8
}
