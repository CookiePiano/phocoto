//! Blocks of the decoder.

use burn::tensor::Tensor;
use rayon::prelude::*;

use super::conv::{Activation, Kernel, TILE, gather};
use super::deform::sample;
use super::math::{add, relu, sigmoid, to_f32};
use super::resize::Scaler;
use super::tiles::{fill_tiles, with_scratch};
use super::{Grid, Map, Values, into_tensor};

/// Deformable convolution including the convolutions that steer it.
#[derive(Debug, Clone)]
pub(crate) struct Deformable {
    /// Computes the offsets, followed by the gains, of every tap.
    pub(crate) field: Kernel,
    pub(crate) regular: Kernel,
}

impl Deformable {
    fn taps(&self) -> usize {
        self.regular.size() * self.regular.size()
    }

    /// Computes consecutive positions. The results start `stride` values apart.
    /// Both buffers must have room for one tile.
    fn apply(
        &self,
        x: Grid<'_>,
        first: usize,
        [patches, fields]: [&mut [f32]; 2],
        out: &mut [f32],
        stride: usize,
    ) {
        let size = self.regular.size();
        let count = fields.len() / self.field.outputs();
        if size == 1 {
            self.field.project(
                &x.values[first * x.channels..][..count * x.channels],
                fields,
                self.field.outputs(),
            );
        } else {
            gather(x, size, first, patches);
            self.field.project(patches, fields, self.field.outputs());
        }
        let taps = self.taps();
        for field in fields.chunks_exact_mut(self.field.outputs()) {
            let gains = &mut field[2 * taps..];
            sigmoid(gains);
            for gain in gains {
                *gain *= 2.0;
            }
        }
        let shape = [x.height, x.width, x.channels];
        sample(x.values, shape, size, first, fields, patches);
        self.regular.project(patches, out, stride);
    }
}

/// Deformable convolutions of several sizes and the mean of the whole map.
#[derive(Debug, Clone)]
pub(crate) struct Aspp {
    pub(crate) branches: Vec<Deformable>,
    pub(crate) global: Kernel,
    pub(crate) merge: Kernel,
}

impl Aspp {
    fn apply(&self, x: Grid<'_>) -> Vec<f32> {
        let context = self.context(x);
        let outputs = self.merge.outputs();
        let width = self.merge.inputs();
        let most = |length: fn(&Deformable) -> usize| {
            self.branches.iter().map(length).max().unwrap_or_default()
        };
        let widest_patch = most(|branch| branch.regular.patch());
        let widest_field = most(|branch| branch.field.outputs());

        let mut out = vec![0.0; x.positions() * outputs];
        fill_tiles(&mut out, outputs, TILE, |first, tile| {
            let count = tile.len() / outputs;
            let lengths = [count * widest_patch, count * widest_field, count * width];
            with_scratch(lengths, |[patches, fields, features]| {
                let mut offset = 0;
                for branch in &self.branches {
                    let buffers = [
                        &mut patches[..count * branch.regular.patch()],
                        &mut fields[..count * branch.field.outputs()],
                    ];
                    branch.apply(x, first, buffers, &mut features[offset..], width);
                    offset += branch.regular.outputs();
                }
                for row in features.chunks_exact_mut(width) {
                    row[offset..].copy_from_slice(&context);
                }
                relu(features);
                self.merge.project(features, tile, outputs);
                relu(tile);
            });
        });
        out
    }

    /// Features of the mean of the whole map.
    fn context(&self, x: Grid<'_>) -> Vec<f32> {
        let mut mean = (0..x.height)
            .into_par_iter()
            .fold(
                || vec![0.0; x.channels],
                |mut sum, y| {
                    for pixel in x.row(y).chunks_exact(x.channels) {
                        add(&mut sum, pixel);
                    }
                    sum
                },
            )
            .reduce(
                || vec![0.0; x.channels],
                |mut total, part| {
                    add(&mut total, &part);
                    total
                },
            );
        let count = to_f32(x.positions());
        for value in &mut mean {
            *value /= count;
        }
        let mut context = vec![0.0; self.global.outputs()];
        self.global
            .project(&mean, &mut context, self.global.outputs());
        context
    }
}

/// Convolution, deformable convolutions and another convolution.
#[derive(Debug, Clone)]
pub(crate) struct DecoderBlock {
    pub(crate) conv_in: Kernel,
    pub(crate) aspp: Aspp,
    pub(crate) conv_out: Kernel,
}

impl DecoderBlock {
    pub(crate) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = Map::new(x);
        let size = x.grid().size();
        let inner = self.conv_in.apply(x.grid(), Activation::Relu);
        drop(x);
        let inner = self.aspp.apply(Grid::new(&inner, size));
        let out = self
            .conv_out
            .apply(Grid::new(&inner, size), Activation::Linear);
        into_tensor(out, size)
    }
}

/// Convolutions that turn image tiles into additional features.
#[derive(Debug, Clone)]
pub(crate) struct ImageBlock {
    pub(crate) first: Kernel,
    pub(crate) second: Kernel,
}

impl ImageBlock {
    /// Appends the image itself, tiled to the feature size, to a feature map.
    pub(crate) fn append_to(&self, feature: Tensor<4>, image: &Tensor<4>) -> Tensor<4> {
        let feature = Map::new(feature);
        let feature = feature.grid();
        let size = feature.size();
        let patches = image_tiles(image, size);
        let hint = self
            .first
            .apply(Grid::new(&patches, size), Activation::Linear);
        drop(patches);
        let hint = self
            .second
            .apply(Grid::new(&hint, size), Activation::Linear);
        let hint = Grid::new(&hint, size);

        let width = feature.channels + hint.channels;
        let mut out = vec![0.0; feature.positions() * width];
        fill_tiles(&mut out, size[1] * width, 1, |y, row| {
            let pixels = feature
                .row(y)
                .chunks_exact(feature.channels)
                .zip(hint.row(y).chunks_exact(hint.channels));
            for (out, (feature, hint)) in row.chunks_exact_mut(width).zip(pixels) {
                let (left, right) = out.split_at_mut(feature.len());
                left.copy_from_slice(feature);
                right.copy_from_slice(hint);
            }
        });
        into_tensor(out, size)
    }
}

/// Cuts an image into a grid of tiles of the given size and stacks them along the
/// channels. All tiles of the first color come first.
fn image_tiles(image: &Tensor<4>, [tile_height, tile_width]: [usize; 2]) -> Vec<f32> {
    let [_, colors, height, width] = image.dims();
    assert_eq!(
        [height % tile_height, width % tile_width],
        [0, 0],
        "tiles must cover the image"
    );
    let (rows, columns) = (height / tile_height, width / tile_width);
    let planes = Values::new(image.clone());
    let depth = colors * rows * columns;
    let mut out = vec![0.0; tile_height * tile_width * depth];
    fill_tiles(&mut out, tile_width * depth, 1, |y, line| {
        for (x, pixel) in line.chunks_exact_mut(depth).enumerate() {
            for (index, tiles) in pixel.chunks_exact_mut(columns).enumerate() {
                let (color, row) = (index / rows, index % rows);
                let line = &planes[(color * height + row * tile_height + y) * width..][..width];
                for (value, tile) in tiles.iter_mut().zip(line.chunks_exact(tile_width)) {
                    *value = tile[x];
                }
            }
        }
    });
    out
}

/// Step from one level of the decoder to the next finer one.
#[derive(Debug, Clone)]
pub(crate) struct Climb {
    pub(crate) gradient: Kernel,
    pub(crate) attention: Kernel,
    pub(crate) lateral: Kernel,
}

impl Climb {
    /// Gates the coarse feature, scales it up and adds the lateral feature.
    pub(crate) fn forward(&self, coarse: Tensor<4>, fine: Tensor<4>) -> Tensor<4> {
        let (coarse, fine) = (Map::new(coarse), Map::new(fine));
        let (coarse, fine) = (coarse.grid(), fine.grid());
        let gradient = self.gradient.apply(coarse, Activation::Relu);
        let mut attention = self
            .attention
            .apply(Grid::new(&gradient, coarse.size()), Activation::Linear);
        sigmoid(&mut attention);
        let mut gated = vec![0.0; coarse.values.len()];
        fill_tiles(&mut gated, coarse.width * coarse.channels, 1, |y, row| {
            let pixels = coarse.row(y).chunks_exact(coarse.channels);
            let factors = &attention[y * coarse.width..][..coarse.width];
            let targets = row.chunks_exact_mut(coarse.channels);
            for ((out, pixel), factor) in targets.zip(pixels).zip(factors) {
                for (out, value) in out.iter_mut().zip(pixel) {
                    *out = value * factor;
                }
            }
        });

        let scaler = Scaler::new(Grid::new(&gated, coarse.size()), fine.size());
        let channels = self.lateral.outputs();
        let mut out = vec![0.0; fine.positions() * channels];
        fill_tiles(&mut out, fine.width * channels, 1, |y, row| {
            self.lateral.project(fine.row(y), row, channels);
            scaler.add_row(y, row, channels);
        });
        into_tensor(out, fine.size())
    }
}
