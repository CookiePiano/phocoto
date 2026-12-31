//! Last step of the network, which works at the full image resolution.
//!
//! The model scales a feature map up, appends features that two convolutions
//! compute from the image, and reduces everything to one channel. All of these steps
//! are linear, so their order can change without changing the result: the feature is
//! reduced to one channel before it is scaled, and the convolutions of the image
//! merge into a single one that needs no intermediate map.

use burn::tensor::Tensor;

use super::conv::{Activation, Kernel};
use super::math::{add_scaled, narrow};
use super::resize::Scaler;
use super::tiles::fill_tiles;
use super::{Grid, Map, Values, into_tensor};

const COLORS: usize = 3;
/// Edge of two merged convolutions with an edge of three.
const EDGE: usize = 5;
const REACH: usize = EDGE / 2;

#[derive(Debug, Clone)]
pub(crate) struct Exit {
    feature: Kernel,
    /// One version per position relative to the border, first by row, then by column.
    /// The second convolution sees zeros outside of the image instead of
    /// results of the first one, so pixels at the border use fewer weights.
    stencils: [[Stencil; 3]; 3],
}

#[derive(Debug, Clone)]
struct Stencil {
    weight: [[[f32; EDGE]; EDGE]; COLORS],
    bias: f32,
}

impl Exit {
    /// Merges the convolutions `first` and `second` of the image with the final
    /// projection of the scaled feature and the results of `second`.
    pub(crate) fn new(first: &Kernel, second: &Kernel, projection: &Kernel) -> Self {
        assert_eq!(
            [first.size(), second.size(), first.inputs()],
            [3, 3, COLORS],
            "only this layout can be merged"
        );
        let split = projection.inputs() - second.outputs();
        let weight = |input| projection.weight([0, 0], input, 0);
        let border: [std::ops::Range<usize>; 3] = [1..3, 0..3, 0..2];
        Self {
            feature: Kernel::projection(&(0..split).map(weight).collect::<Vec<_>>()),
            stencils: std::array::from_fn(|row| {
                std::array::from_fn(|column| {
                    Stencil::new(
                        first,
                        second,
                        |output| f64::from(weight(split + output)),
                        f64::from(projection.bias()[0]),
                        [border[row].clone(), border[column].clone()],
                    )
                })
            }),
        }
    }

    /// Returns the mask logits at the resolution of `image`.
    pub(crate) fn forward(&self, feature: Tensor<4>, image: &Tensor<4>) -> Tensor<4> {
        let [_, _, height, width] = image.dims();
        assert!(height > 1 && width > 1, "every edge has its own stencil");
        let feature = Map::new(feature);
        let feature = feature.grid();
        let reduced = self.feature.apply(feature, Activation::Linear);
        let scaler = Scaler::new(Grid::new(&reduced, feature.size()), [height, width]);
        let planes = Values::new(image.clone());

        let mut out = vec![0.0; height * width];
        fill_tiles(&mut out, width, 1, |y, row| {
            scaler.add_row(y, row, 1);
            let [left, middle, right] = &self.stencils[place(y, height)];
            left.add_to(row, 0..1, &planes, [height, width], y);
            middle.add_to(row, 1..width - 1, &planes, [height, width], y);
            right.add_to(row, width - 1..width, &planes, [height, width], y);
        });
        into_tensor(out, [height, width])
    }
}

/// Whether a coordinate is at the start, in the middle or at the end of an axis.
fn place(position: usize, length: usize) -> usize {
    if position == 0 {
        0
    } else if position + 1 == length {
        2
    } else {
        1
    }
}

impl Stencil {
    /// `rows` and `columns` are the taps of `second` that lie inside the image.
    fn new(
        first: &Kernel,
        second: &Kernel,
        share: impl Fn(usize) -> f64,
        bias: f64,
        [rows, columns]: [std::ops::Range<usize>; 2],
    ) -> Self {
        let mut weight = [[[0.0_f64; EDGE]; EDGE]; COLORS];
        let mut total_bias = bias;
        for output in 0..second.outputs() {
            total_bias += share(output) * f64::from(second.bias()[output]);
        }
        for y in rows {
            for x in columns.clone() {
                for inner in 0..second.inputs() {
                    let factor: f64 = (0..second.outputs())
                        .map(|output| {
                            share(output) * f64::from(second.weight([y, x], inner, output))
                        })
                        .sum();
                    total_bias += factor * f64::from(first.bias()[inner]);
                    for (color, weight) in weight.iter_mut().enumerate() {
                        for tap in 0..first.size() * first.size() {
                            let (dy, dx) = (tap / first.size(), tap % first.size());
                            weight[y + dy][x + dx] +=
                                factor * f64::from(first.weight([dy, dx], color, inner));
                        }
                    }
                }
            }
        }
        Self {
            weight: weight.map(|plane| plane.map(|row| row.map(narrow))),
            bias: narrow(total_bias),
        }
    }

    /// Adds the results for some `columns` of image row `y` to a row of the output.
    fn add_to(
        &self,
        row: &mut [f32],
        columns: std::ops::Range<usize>,
        planes: &[f32],
        [height, width]: [usize; 2],
        y: usize,
    ) {
        for value in &mut row[columns.clone()] {
            *value += self.bias;
        }
        for (color, weight) in self.weight.iter().enumerate() {
            for (dy, weight) in weight.iter().enumerate() {
                let Some(source) = (y + dy).checked_sub(REACH).filter(|row| *row < height) else {
                    continue;
                };
                let line = &planes[(color * height + source) * width..][..width];
                for (dx, weight) in weight.iter().enumerate() {
                    let start = columns.start.max(REACH.saturating_sub(dx));
                    let end = columns.end.min(width + REACH - dx);
                    if start < end {
                        let line = &line[start + dx - REACH..end + dx - REACH];
                        add_scaled(&mut row[start..end], line, *weight);
                    }
                }
            }
        }
    }
}
