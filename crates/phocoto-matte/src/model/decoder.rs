//! Bilateral reference decoder of `BiRefNet`.
//!
//! Blocks run on the kernels of [`host`] when their input is in main memory, and as
//! Burn operations otherwise.

use std::sync::OnceLock;

use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig, DeformConv2d, DeformConv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, PaddingConfig2d};
use burn::tensor::activation::{relu, sigmoid};
use burn::tensor::module::{conv2d, interpolate};
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions};
use burn::tensor::{Device, Tensor};

use super::host::{self, Kernel};
use super::swin::Pyramid;

/// Channels of the lateral features from coarse to fine.
pub(crate) const CHANNELS: [usize; 4] = [1536, 768, 384, 192];
const INNER: usize = 64;
const ASPP: usize = 256;
const GRADIENT: usize = 16;

fn conv(channels: [usize; 2], kernel: usize, device: &Device) -> Conv2d {
    let padding = kernel / 2;
    Conv2dConfig::new(channels, [kernel, kernel])
        .with_padding(PaddingConfig2d::Explicit(
            padding, padding, padding, padding,
        ))
        .init(device)
}

fn conv_without_bias(channels: [usize; 2], device: &Device) -> Conv2d {
    Conv2dConfig::new(channels, [1, 1])
        .with_bias(false)
        .init(device)
}

/// Bilinear resize with aligned corners, as used throughout the reference.
pub(crate) fn resize(x: Tensor<4>, size: [usize; 2]) -> Tensor<4> {
    let [_, _, height, width] = x.dims();
    if [height, width] == size {
        return x;
    }
    interpolate(
        x,
        InterpolateOptions::new(InterpolateMode::Bilinear)
            .with_align_corners(true)
            .with_output_size(size),
    )
}

/// Scales all maps to `size` and stacks their channels.
pub(crate) fn join_scaled(parts: Vec<Tensor<4>>, size: [usize; 2]) -> Tensor<4> {
    if parts.iter().all(host::holds) {
        host::join_scaled(parts, size)
    } else {
        Tensor::cat(
            parts.into_iter().map(|part| resize(part, size)).collect(),
            1,
        )
    }
}

fn spatial(x: &Tensor<4>) -> [usize; 2] {
    let [_, _, height, width] = x.dims();
    [height, width]
}

/// Splits the image into a grid of tiles and stacks them along the channels so
/// that the result has the spatial `size` of a decoder feature.
fn image_to_patches(image: Tensor<4>, size: [usize; 2]) -> Tensor<4> {
    let [batch, channels, height, width] = image.dims();
    if [height, width] == size {
        return image;
    }
    let (rows, columns) = (height / size[0], width / size[1]);
    let (tile_height, tile_width) = (height / rows, width / columns);
    let patches = image
        .reshape([batch, channels, rows, tile_height, columns, tile_width])
        .permute([0, 1, 2, 4, 3, 5])
        .reshape([batch, channels * rows * columns, tile_height, tile_width]);
    resize(patches, size)
}

#[derive(Module, Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "field names mirror the parameter names of the checkpoint"
)]
struct DeformableConv {
    offset_conv: Conv2d,
    modulator_conv: Conv2d,
    regular_conv: DeformConv2d,
}

impl DeformableConv {
    fn new(channels: [usize; 2], kernel: usize, device: &Device) -> Self {
        let padding = kernel / 2;
        let area = kernel * kernel;
        Self {
            offset_conv: conv([channels[0], 2 * area], kernel, device),
            modulator_conv: conv([channels[0], area], kernel, device),
            regular_conv: DeformConv2dConfig::new(channels, [kernel, kernel])
                .with_padding(PaddingConfig2d::Explicit(
                    padding, padding, padding, padding,
                ))
                .with_bias(false)
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let offset = self.offset_conv.forward(x.clone());
        let modulator = sigmoid(self.modulator_conv.forward(x.clone())) * 2.0;
        self.regular_conv.forward(x, offset, Some(modulator))
    }
}

#[derive(Module, Debug)]
struct AsppBranch {
    atrous_conv: DeformableConv,
    bn: BatchNorm,
}

impl AsppBranch {
    fn new(kernel: usize, device: &Device) -> Self {
        Self {
            atrous_conv: DeformableConv::new([INNER, ASPP], kernel, device),
            bn: BatchNormConfig::new(ASPP).init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        relu(self.bn.forward(self.atrous_conv.forward(x)))
    }

    fn on_host(&self) -> host::Deformable {
        let conv = &self.atrous_conv;
        host::Deformable {
            field: Kernel::new(&conv.offset_conv).joined(&Kernel::new(&conv.modulator_conv)),
            regular: Kernel::deformable(&conv.regular_conv).with_norm(&self.bn),
        }
    }
}

#[derive(Module, Debug)]
struct DeformableAspp {
    aspp1: AsppBranch,
    aspp_deforms: Vec<AsppBranch>,
    global_conv: Conv2d,
    global_bn: BatchNorm,
    conv1: Conv2d,
    bn1: BatchNorm,
}

impl DeformableAspp {
    fn new(device: &Device) -> Self {
        const KERNELS: [usize; 3] = [1, 3, 7];
        Self {
            aspp1: AsppBranch::new(1, device),
            aspp_deforms: KERNELS
                .iter()
                .map(|kernel| AsppBranch::new(*kernel, device))
                .collect(),
            global_conv: conv_without_bias([INNER, ASPP], device),
            global_bn: BatchNormConfig::new(ASPP).init(device),
            conv1: conv_without_bias([ASPP * (2 + KERNELS.len()), INNER], device),
            bn1: BatchNormConfig::new(INNER).init(device),
        }
    }

    fn on_host(&self) -> host::Aspp {
        host::Aspp {
            branches: std::iter::once(&self.aspp1)
                .chain(&self.aspp_deforms)
                .map(AsppBranch::on_host)
                .collect(),
            global: Kernel::new(&self.global_conv).with_norm(&self.global_bn),
            merge: Kernel::new(&self.conv1).with_norm(&self.bn1),
        }
    }

    fn forward(&self, x: &Tensor<4>) -> Tensor<4> {
        let [batch, _, height, width] = x.dims();
        let pooled = x.clone().mean_dim(3).mean_dim(2);
        let global = relu(self.global_bn.forward(self.global_conv.forward(pooled)))
            .expand([batch, ASPP, height, width]);

        let mut branches = vec![self.aspp1.forward(x.clone())];
        branches.extend(self.aspp_deforms.iter().map(|aspp| aspp.forward(x.clone())));
        branches.push(global);
        relu(
            self.bn1
                .forward(self.conv1.forward(Tensor::cat(branches, 1))),
        )
    }
}

#[derive(Module, Debug)]
pub(crate) struct DecoderBlock {
    conv_in: Conv2d,
    bn_in: BatchNorm,
    dec_att: DeformableAspp,
    conv_out: Conv2d,
    bn_out: BatchNorm,
    #[module(skip)]
    host: OnceLock<host::DecoderBlock>,
}

impl DecoderBlock {
    pub(crate) fn new([input, output]: [usize; 2], device: &Device) -> Self {
        Self {
            conv_in: conv([input, INNER], 3, device),
            bn_in: BatchNormConfig::new(INNER).init(device),
            dec_att: DeformableAspp::new(device),
            conv_out: conv([INNER, output], 3, device),
            bn_out: BatchNormConfig::new(output).init(device),
            host: OnceLock::new(),
        }
    }

    pub(crate) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        if host::holds(&x) {
            self.host.get_or_init(|| self.on_host()).forward(x)
        } else {
            self.forward_with_burn(x)
        }
    }

    fn on_host(&self) -> host::DecoderBlock {
        host::DecoderBlock {
            conv_in: Kernel::new(&self.conv_in).with_norm(&self.bn_in),
            aspp: self.dec_att.on_host(),
            conv_out: Kernel::new(&self.conv_out).with_norm(&self.bn_out),
        }
    }

    fn forward_with_burn(&self, x: Tensor<4>) -> Tensor<4> {
        let x = relu(self.bn_in.forward(self.conv_in.forward(x)));
        let x = self.dec_att.forward(&x);
        self.bn_out.forward(self.conv_out.forward(x))
    }
}

#[derive(Module, Debug)]
struct LateralBlock {
    conv: Conv2d,
}

#[derive(Module, Debug)]
struct ImageBlock {
    conv1: Conv2d,
    conv_out: Conv2d,
    #[module(skip)]
    host: OnceLock<host::ImageBlock>,
}

impl ImageBlock {
    fn new(input: usize, output: usize, device: &Device) -> Self {
        Self {
            conv1: conv([input, INNER], 3, device),
            conv_out: conv([INNER, output], 3, device),
            host: OnceLock::new(),
        }
    }

    /// Appends the image itself, tiled to the feature size, to a feature map.
    fn append_to(&self, feature: Tensor<4>, image: &Tensor<4>) -> Tensor<4> {
        if host::holds(&feature) {
            self.host
                .get_or_init(|| host::ImageBlock {
                    first: Kernel::new(&self.conv1),
                    second: Kernel::new(&self.conv_out),
                })
                .append_to(feature, image)
        } else {
            self.append_with_burn(feature, image)
        }
    }

    fn append_with_burn(&self, feature: Tensor<4>, image: &Tensor<4>) -> Tensor<4> {
        let patches = image_to_patches(image.clone(), spatial(&feature));
        let hint = self.conv_out.forward(self.conv1.forward(patches));
        Tensor::cat(vec![feature, hint], 1)
    }
}

/// Gradient attention that sharpens a decoder feature.
#[derive(Module, Debug)]
struct GradientGate {
    conv: Conv2d,
    bn: BatchNorm,
    attn: Conv2d,
    #[module(skip)]
    host: OnceLock<host::Climb>,
}

impl GradientGate {
    fn new(channels: usize, device: &Device) -> Self {
        Self {
            conv: conv([channels, GRADIENT], 3, device),
            bn: BatchNormConfig::new(GRADIENT).init(device),
            attn: conv([GRADIENT, 1], 1, device),
            host: OnceLock::new(),
        }
    }

    /// Gates the `coarse` feature, scales it up and adds the lateral feature.
    fn climb(&self, coarse: Tensor<4>, lateral: &LateralBlock, fine: Tensor<4>) -> Tensor<4> {
        if host::holds(&fine) {
            self.host
                .get_or_init(|| host::Climb {
                    gradient: Kernel::new(&self.conv).with_norm(&self.bn),
                    attention: Kernel::new(&self.attn),
                    lateral: Kernel::new(&lateral.conv),
                })
                .forward(coarse, fine)
        } else {
            self.climb_with_burn(coarse, lateral, fine)
        }
    }

    fn climb_with_burn(
        &self,
        coarse: Tensor<4>,
        lateral: &LateralBlock,
        fine: Tensor<4>,
    ) -> Tensor<4> {
        resize(self.forward(coarse), spatial(&fine)) + lateral.conv.forward(fine)
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let gradient = relu(self.bn.forward(self.conv.forward(x.clone())));
        x * sigmoid(self.attn.forward(gradient))
    }
}

#[derive(Module, Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "field names mirror the parameter names of the checkpoint"
)]
pub(crate) struct Decoder {
    ipt_blk5: ImageBlock,
    ipt_blk4: ImageBlock,
    ipt_blk3: ImageBlock,
    ipt_blk2: ImageBlock,
    ipt_blk1: ImageBlock,
    decoder_block4: DecoderBlock,
    decoder_block3: DecoderBlock,
    decoder_block2: DecoderBlock,
    decoder_block1: DecoderBlock,
    lateral_block4: LateralBlock,
    lateral_block3: LateralBlock,
    lateral_block2: LateralBlock,
    gate4: GradientGate,
    gate3: GradientGate,
    gate2: GradientGate,
    conv_out1: Conv2d,
    #[module(skip)]
    exit: OnceLock<host::Exit>,
}

impl Decoder {
    pub(crate) fn new(device: &Device) -> Self {
        let [c4, c3, c2, c1] = CHANNELS;
        let image = |tiles: usize, output: usize| ImageBlock::new(3 * tiles, output, device);
        let lateral = |channels: usize| LateralBlock {
            conv: conv([channels, channels], 1, device),
        };
        Self {
            ipt_blk5: image(1 << 10, c4 / 8),
            ipt_blk4: image(1 << 8, c4 / 8),
            ipt_blk3: image(1 << 6, c3 / 8),
            ipt_blk2: image(1 << 4, c2 / 8),
            ipt_blk1: image(1, c1 / 8),
            decoder_block4: DecoderBlock::new([c4 + c4 / 8, c3], device),
            decoder_block3: DecoderBlock::new([c3 + c4 / 8, c2], device),
            decoder_block2: DecoderBlock::new([c2 + c3 / 8, c1], device),
            decoder_block1: DecoderBlock::new([c1 + c2 / 8, c1 / 2], device),
            lateral_block4: lateral(c3),
            lateral_block3: lateral(c2),
            lateral_block2: lateral(c1),
            gate4: GradientGate::new(c3, device),
            gate3: GradientGate::new(c2, device),
            gate2: GradientGate::new(c1, device),
            conv_out1: conv([c1 / 2 + c1 / 8, 1], 1, device),
            exit: OnceLock::new(),
        }
    }

    /// Returns the mask logits at the resolution of `image`.
    pub(crate) fn forward(&self, image: &Tensor<4>, features: Pyramid) -> Tensor<4> {
        let [x1, x2, x3, x4] = features;

        let p4 = self
            .decoder_block4
            .forward(self.ipt_blk5.append_to(x4, image));
        let p3 = self.gate4.climb(p4, &self.lateral_block4, x3);

        let p3 = self
            .decoder_block3
            .forward(self.ipt_blk4.append_to(p3, image));
        let p2 = self.gate3.climb(p3, &self.lateral_block3, x2);

        let p2 = self
            .decoder_block2
            .forward(self.ipt_blk3.append_to(p2, image));
        let p1 = self.gate2.climb(p2, &self.lateral_block2, x1);

        let p1 = self
            .decoder_block1
            .forward(self.ipt_blk2.append_to(p1, image));
        self.finish(p1, image)
    }

    fn finish(&self, feature: Tensor<4>, image: &Tensor<4>) -> Tensor<4> {
        if host::holds(&feature) {
            self.exit
                .get_or_init(|| {
                    host::Exit::new(
                        &Kernel::new(&self.ipt_blk1.conv1),
                        &Kernel::new(&self.ipt_blk1.conv_out),
                        &Kernel::new(&self.conv_out1),
                    )
                })
                .forward(feature, image)
        } else {
            self.finish_with_burn(feature, image)
        }
    }

    fn finish_with_burn(&self, feature: Tensor<4>, image: &Tensor<4>) -> Tensor<4> {
        let hint_channels = self.ipt_blk1.conv_out.weight.dims()[0];
        let split = self.conv_out1.weight.dims()[1] - hint_channels;
        let weight = self.conv_out1.weight.val();
        let options = ConvOptions::new([1, 1], [0, 0], [1, 1], 1);
        let coarse = conv2d(
            feature,
            weight.clone().narrow(1, 0, split),
            None,
            options.clone(),
        );
        let hint = self
            .ipt_blk1
            .conv_out
            .forward(self.ipt_blk1.conv1.forward(image.clone()));
        let fine = conv2d(
            hint,
            weight.narrow(1, split, hint_channels),
            self.conv_out1.bias.as_ref().map(Param::val),
            options,
        );
        resize(coarse, spatial(image)) + fine
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Distribution, Int, Tolerance};

    #[test]
    fn image_to_patches_should_stack_tiles_row_by_row() {
        let image = Tensor::<1, Int>::arange(0..16, &Device::flex())
            .float()
            .reshape([1, 1, 4, 4]);
        let patches: Vec<f32> = image_to_patches(image, [2, 2])
            .into_data()
            .try_to_vec()
            .expect("f32 tensor");
        assert_eq!(
            patches,
            [
                0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0, 8.0, 9.0, 12.0, 13.0, 10.0, 11.0, 14.0,
                15.0
            ],
            "matches einops `b c (hg h) (wg w) -> b (c hg wg) h w`"
        );
    }

    fn random<const D: usize>(shape: [usize; D]) -> Tensor<D> {
        Tensor::random(shape, Distribution::Normal(0.0, 1.0), &Device::flex())
    }

    fn assert_same(actual: Tensor<4>, expected: Tensor<4>) {
        actual
            .into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::absolute(1e-4));
    }

    #[test]
    fn decoder_block_should_match_burn_in_main_memory() {
        let block = DecoderBlock::new([8, 5], &Device::flex());
        let x = random([1, 8, 13, 10]);
        assert_same(block.forward(x.clone()), block.forward_with_burn(x));
    }

    #[test]
    fn image_block_should_match_burn_in_main_memory() {
        let block = ImageBlock::new(3 * 2 * 4, 5, &Device::flex());
        let (feature, image) = (random([1, 2, 8, 6]), random([1, 3, 16, 24]));
        assert_same(
            block.append_to(feature.clone(), &image),
            block.append_with_burn(feature, &image),
        );
    }

    #[test]
    fn climb_should_match_burn_in_main_memory() {
        let device = Device::flex();
        let gate = GradientGate::new(6, &device);
        let lateral = LateralBlock {
            conv: conv([6, 6], 1, &device),
        };
        let (coarse, fine) = (random([1, 6, 5, 4]), random([1, 6, 10, 8]));
        assert_same(
            gate.climb(coarse.clone(), &lateral, fine.clone()),
            gate.climb_with_burn(coarse, &lateral, fine),
        );
    }

    #[test]
    fn finish_should_match_burn_in_main_memory() {
        let decoder = Decoder::new(&Device::flex());
        let (feature, image) = (random([1, 96, 4, 5]), random([1, 3, 16, 20]));
        assert_same(
            decoder.finish(feature.clone(), &image),
            decoder.finish_with_burn(feature, &image),
        );
    }

    #[test]
    fn finish_with_burn_should_match_concatenated_conv_out1() {
        let decoder = Decoder::new(&Device::flex());
        let (feature, image) = (random([1, 96, 4, 5]), random([1, 3, 16, 20]));
        let joined = decoder
            .ipt_blk1
            .append_with_burn(resize(feature.clone(), spatial(&image)), &image);
        let expected = decoder.conv_out1.forward(joined);
        assert_same(decoder.finish_with_burn(feature, &image), expected);
    }

    #[test]
    fn resize_should_align_corners() {
        let device = Device::flex();
        let row = Tensor::<4>::from_floats([[[[0.0, 1.0]]]], &device);
        let resized: Vec<f32> = resize(row, [1, 3]).into_data().try_to_vec().expect("f32");
        assert_eq!(resized, [0.0, 0.5, 1.0], "edge pixels keep their value");
    }
}
