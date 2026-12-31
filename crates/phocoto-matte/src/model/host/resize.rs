//! Bilinear scaling with aligned corners.
#![expect(
    clippy::extra_unused_type_parameters,
    clippy::inline_always,
    reason = "`with_simd` selects the instruction set by type and must inline everything"
)]

use burn::tensor::Tensor;
use macerator::Simd;

use super::math::narrow;
use super::tiles::fill_tiles;
use super::{Grid, Map, into_tensor};

/// Position of an output pixel between two input pixels along one axis.
#[derive(Debug, Clone, Copy)]
struct Step {
    low: usize,
    high: usize,
    share: f32,
}

fn steps(input: usize, output: usize) -> Vec<Step> {
    let spans = output.saturating_sub(1).max(1);
    (0..output)
        .map(|index| {
            let distance = index * (input - 1);
            let low = distance / spans;
            Step {
                low,
                high: (low + 1).min(input - 1),
                share: narrow(to_f64(distance % spans) / to_f64(spans)),
            }
        })
        .collect()
}

fn to_f64(value: usize) -> f64 {
    f64::from(u32::try_from(value).expect("image coordinates are small"))
}

/// Scales a map to a new size, one output row at a time.
#[derive(Debug)]
pub(super) struct Scaler<'a> {
    map: Grid<'a>,
    rows: Vec<Step>,
    columns: Vec<Step>,
}

impl<'a> Scaler<'a> {
    pub(super) fn new(map: Grid<'a>, [height, width]: [usize; 2]) -> Self {
        Self {
            map,
            rows: steps(map.height, height),
            columns: steps(map.width, width),
        }
    }

    /// Adds output row `y` to pixels that start `stride` values apart.
    pub(super) fn add_row(&self, y: usize, out: &mut [f32], stride: usize) {
        let step = self.rows[y];
        blend_row(
            out,
            stride,
            self.map.row(step.low),
            self.map.row(step.high),
            step.share,
            self.map.channels,
            &self.columns,
        );
    }
}

#[macerator::with_simd]
fn blend_row<S: Simd>(
    out: &mut [f32],
    stride: usize,
    upper: &[f32],
    lower: &[f32],
    down: f32,
    channels: usize,
    columns: &[Step],
) {
    for (pixel, step) in out.chunks_mut(stride).zip(columns) {
        let (low, high) = (step.low * channels, step.high * channels);
        let corners = upper[low..][..channels]
            .iter()
            .zip(&upper[high..][..channels])
            .zip(&lower[low..][..channels])
            .zip(&lower[high..][..channels]);
        let shares = [
            (1.0 - step.share) * (1.0 - down),
            step.share * (1.0 - down),
            (1.0 - step.share) * down,
            step.share * down,
        ];
        for (value, (((p00, p01), p10), p11)) in pixel.iter_mut().zip(corners) {
            *value += p00 * shares[0] + p01 * shares[1] + p10 * shares[2] + p11 * shares[3];
        }
    }
}

enum Source<'a> {
    Direct(Grid<'a>),
    Scaled(Scaler<'a>),
}

/// Scales all maps to `size` and stacks their channels.
pub(crate) fn join_scaled(parts: Vec<Tensor<4>>, size: [usize; 2]) -> Tensor<4> {
    let maps: Vec<Map> = parts.into_iter().map(Map::new).collect();
    let sources: Vec<Source<'_>> = maps
        .iter()
        .map(|map| {
            let grid = map.grid();
            if [map.height, map.width] == size {
                Source::Direct(grid)
            } else {
                Source::Scaled(Scaler::new(grid, size))
            }
        })
        .collect();
    let channels: usize = maps.iter().map(|map| map.channels).sum();
    let [height, width] = size;
    let mut out = vec![0.0; height * width * channels];
    fill_tiles(&mut out, width * channels, 1, |y, row| {
        let mut offset = 0;
        for source in &sources {
            match source {
                Source::Direct(grid) => {
                    let src_row = grid.row(y);
                    if grid.channels == channels {
                        row.copy_from_slice(src_row);
                    } else {
                        for (dst, src) in row[offset..]
                            .chunks_mut(channels)
                            .zip(src_row.chunks_exact(grid.channels))
                        {
                            dst[..grid.channels].copy_from_slice(src);
                        }
                    }
                    offset += grid.channels;
                }
                Source::Scaled(scaler) => {
                    scaler.add_row(y, &mut row[offset..], channels);
                    offset += scaler.map.channels;
                }
            }
        }
    });
    into_tensor(out, size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::module::interpolate;
    use burn::tensor::ops::{InterpolateMode, InterpolateOptions};
    use burn::tensor::{Device, Distribution, Tolerance};

    #[test]
    fn join_scaled_should_match_the_burn_operators() {
        let random = |shape: [usize; 4]| {
            Tensor::<4>::random(shape, Distribution::Normal(0.0, 1.0), &Device::flex())
        };
        let size = [9, 12];
        let parts = vec![
            random([1, 5, 9, 12]),
            random([1, 3, 4, 6]),
            random([1, 2, 17, 25]),
        ];
        let expected = Tensor::cat(
            parts
                .iter()
                .map(|part| {
                    interpolate(
                        part.clone(),
                        InterpolateOptions::new(InterpolateMode::Bilinear)
                            .with_align_corners(true)
                            .with_output_size(size),
                    )
                })
                .collect(),
            1,
        );
        join_scaled(parts, size)
            .into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::absolute(1e-5));
    }
}
