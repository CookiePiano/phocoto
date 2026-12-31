use rayon::prelude::*;

use crate::cast::{byte, index, real, split};
use crate::edit::{Background, Edit, Mapping, PreparedTone};
use crate::{Cancel, Pixels, Result, Size};

/// Strength of the sharpening filter at the highest setting.
const SHARPEN_GAIN: f32 = 2.0;

/// Applies an edit at the resolution of `source`.
///
/// When the background is replaced, `source` must be the cut out subject.
///
/// # Errors
///
/// Returns [`crate::Error::Cancelled`] when `cancel` was triggered.
pub fn render(source: Pixels, edit: Edit, cancel: &Cancel) -> Result<Pixels> {
    if source.size().area() == 0 {
        cancel.check()?;
        return Ok(source);
    }
    let size = edit.cropped_size(source.size());
    let target = edit.output_size(source.size());
    let picture = if edit.straighten == 0.0 {
        cut(turn(source, edit), edit, size)
    } else {
        resample(&source, edit.mapping(source.size()), size)
    };
    cancel.check()?;
    let picture = picture.resized_owned(target)?;
    cancel.check()?;
    Ok(finish(picture, edit))
}

fn turn(source: Pixels, edit: Edit) -> Pixels {
    use image::metadata::Orientation;
    let orientation = match (edit.turns % 4, edit.mirrored) {
        (0, false) => Orientation::NoTransforms,
        (1, false) => Orientation::Rotate90,
        (2, false) => Orientation::Rotate180,
        (_, false) => Orientation::Rotate270,
        (0, true) => Orientation::FlipHorizontal,
        (1, true) => Orientation::Rotate90FlipH,
        (2, true) => Orientation::FlipVertical,
        (_, true) => Orientation::Rotate270FlipH,
    };
    source.oriented(orientation)
}

/// Copies the visible part without resampling.
fn cut(frame: Pixels, edit: Edit, size: Size) -> Pixels {
    let full = frame.size();
    if size == full {
        return frame;
    }
    let start = |share: f32, total: u32, length: u32| {
        crate::cast::pixels(f64::from(share) * f64::from(total)).min(total - length)
    };
    let left = index(start(edit.crop.x, full.width, size.width)) * 4;
    let top = index(start(edit.crop.y, full.height, size.height));
    let src_row = index(full.width) * 4;
    let dst_row = index(size.width) * 4;
    let rows = index(size.height);
    let src = frame.rgba();
    let mut rgba = vec![0; dst_row * rows];
    if size.area() >= 65_536 {
        rgba.par_chunks_exact_mut(dst_row)
            .enumerate()
            .for_each(|(y, dst)| {
                let offset = (top + y) * src_row + left;
                dst.copy_from_slice(&src[offset..offset + dst_row]);
            });
    } else {
        for (y, dst) in rgba.chunks_exact_mut(dst_row).enumerate() {
            let offset = (top + y) * src_row + left;
            dst.copy_from_slice(&src[offset..offset + dst_row]);
        }
    }
    Pixels::new(size, rgba).expect("every row has the same length")
}

/// Follows the mapping with bilinear filtering.
fn resample(source: &Pixels, mapping: Mapping, size: Size) -> Pixels {
    let opaque = source.is_opaque();
    let mut result = Pixels::filled(size, [0; 4]);
    let full = source.size();
    let (columns, rows) = (real(full.width), real(full.height));
    let (inv_width, inv_height) = (1.0 / real(size.width), 1.0 / real(size.height));
    let ds = mapping.along_x[0] * inv_width * columns;
    let dt = mapping.along_x[1] * inv_width * rows;
    let texels = source.rgba().as_chunks::<4>().0;
    let full_width = index(full.width);
    let last = (full.width - 1, full.height - 1);
    result
        .rgba_mut()
        .par_chunks_exact_mut(index(size.width) * 4)
        .zip(0_u32..size.height)
        .for_each(|(row, y)| {
            let v = (real(y) + 0.5) * inv_height;
            let [s_start, t_start] = mapping.at(0.5 * inv_width, v);
            let s0 = s_start * columns - 0.5;
            let t0 = t_start * rows - 0.5;
            for (pixel, x) in row.as_chunks_mut::<4>().0.iter_mut().zip(0_u32..) {
                let xf = real(x);
                let (left, across) = split(s0 + xf * ds);
                let (top, down) = split(t0 + xf * dt);
                let (left, top) = (left.min(last.0), top.min(last.1));
                let (right, bottom) = ((left + 1).min(last.0), (top + 1).min(last.1));
                let top_row = index(top) * full_width;
                let bottom_row = index(bottom) * full_width;
                let corners = [
                    texels[top_row + index(left)],
                    texels[top_row + index(right)],
                    texels[bottom_row + index(left)],
                    texels[bottom_row + index(right)],
                ];
                *pixel = if opaque {
                    blend_opaque(corners, across, down)
                } else {
                    blend(corners, across, down)
                };
            }
        });
    if opaque {
        return Pixels::new_opaque(size, result.into_rgba()).expect("same size");
    }
    result
}

fn blend_opaque(corners: [[u8; 4]; 4], across: f32, down: f32) -> [u8; 4] {
    let mix = |a: f32, b: f32, share: f32| a + (b - a) * share;
    let [r, g, b] = std::array::from_fn(|channel| {
        let [a, b, c, d] = corners.map(|corner| f32::from(corner[channel]));
        byte(mix(mix(a, b, across), mix(c, d, across), down))
    });
    [r, g, b, u8::MAX]
}

fn blend(corners: [[u8; 4]; 4], across: f32, down: f32) -> [u8; 4] {
    let mix = |a: f32, b: f32, share: f32| a + (b - a) * share;
    if corners.iter().any(|corner| corner[3] != u8::MAX) {
        // The colour of an invisible pixel must not reach its neighbours.
        let [a, b, c, d] = corners.map(|corner| f32::from(corner[3]));
        let alpha = mix(mix(a, b, across), mix(c, d, across), down);
        let scale = 1.0 / alpha.max(f32::EPSILON);
        return std::array::from_fn(|channel| {
            if channel == 3 {
                return byte(alpha);
            }
            let [a, b, c, d] =
                corners.map(|corner| f32::from(corner[channel]) * f32::from(corner[3]));
            byte(mix(mix(a, b, across), mix(c, d, across), down) * scale)
        });
    }
    blend_opaque(corners, across, down)
}

/// Sharpens, adjusts colours and fills the background.
fn finish(mut picture: Pixels, edit: Edit) -> Pixels {
    let fill = match edit.background {
        Background::Color(color) => Some(color.map(f32::from)),
        Background::Original | Background::Transparent => None,
    };
    let keeps_colors = edit.tone.keeps_colors();
    if edit.tone.sharpness == 0.0 && keeps_colors && fill.is_none() {
        return picture;
    }
    let row = index(picture.size().width) * 4;
    if edit.tone.sharpness == 0.0 {
        finish_without_sharpen(&mut picture, edit, fill, row);
        return picture;
    }
    finish_with_sharpen(&picture, edit, fill, row)
}

fn finish_without_sharpen(picture: &mut Pixels, edit: Edit, fill: Option<[f32; 3]>, row: usize) {
    if edit.tone.keeps_colors() {
        let Some(fill) = fill else { return };
        picture
            .rgba_mut()
            .par_chunks_exact_mut(row)
            .for_each(|row| {
                for pixel in row.as_chunks_mut::<4>().0 {
                    *pixel = composite(
                        [pixel[0], pixel[1], pixel[2]].map(f32::from),
                        pixel[3],
                        fill,
                    );
                }
            });
        return;
    }
    let prepared = PreparedTone::new(edit.tone);
    let [lut_r, lut_g, lut_b] = prepared.byte_tables();
    if edit.tone.saturation == 0.0 && fill.is_none() {
        let byte_r = lut_r.map(|v| byte(v.clamp(0.0, 1.0) * 255.0));
        let byte_g = lut_g.map(|v| byte(v.clamp(0.0, 1.0) * 255.0));
        let byte_b = lut_b.map(|v| byte(v.clamp(0.0, 1.0) * 255.0));
        picture
            .rgba_mut()
            .par_chunks_exact_mut(row)
            .for_each(|row| {
                for pixel in row.as_chunks_mut::<4>().0 {
                    let [r, g, b, a] = *pixel;
                    *pixel = [
                        byte_r[usize::from(r)],
                        byte_g[usize::from(g)],
                        byte_b[usize::from(b)],
                        a,
                    ];
                }
            });
        return;
    }
    let adjust_saturation = edit.tone.saturation != 0.0;
    picture
        .rgba_mut()
        .par_chunks_exact_mut(row)
        .for_each(|row| {
            for pixel in row.as_chunks_mut::<4>().0 {
                let [r, g, b, alpha] = *pixel;
                let mut color = [
                    lut_r[usize::from(r)],
                    lut_g[usize::from(g)],
                    lut_b[usize::from(b)],
                ];
                if adjust_saturation {
                    color = prepared.saturate(color);
                }
                let scaled = color.map(|value| value * 255.0);
                *pixel = match fill {
                    None => with_alpha(scaled.map(byte), alpha),
                    Some(fill) => composite(scaled, alpha, fill),
                };
            }
        });
}

fn finish_with_sharpen(picture: &Pixels, edit: Edit, fill: Option<[f32; 3]>, row: usize) -> Pixels {
    let prepared = PreparedTone::new(edit.tone);
    let keeps_colors = edit.tone.keeps_colors();
    let amount = edit.tone.sharpness * SHARPEN_GAIN;
    let mut result = Pixels::filled(picture.size(), [0; 4]);
    let texels = picture.rgba().as_chunks::<4>().0;
    let width = row / 4;
    let height = index(picture.size().height);
    let adjust = |color: [f32; 3], alpha: u8| {
        let scaled = if keeps_colors {
            color.map(|value| value.clamp(0.0, 255.0))
        } else {
            prepared
                .apply(color.map(|value| value * (1.0 / 255.0)))
                .map(|value| value * 255.0)
        };
        match fill {
            None => with_alpha(scaled.map(byte), alpha),
            Some(fill) => composite(scaled, alpha, fill),
        }
    };
    result
        .rgba_mut()
        .par_chunks_exact_mut(row)
        .enumerate()
        .for_each(|(y, row)| {
            let line = |y: usize| &texels[y * width..(y + 1) * width];
            let lines = [
                line(y.saturating_sub(1)),
                line(y),
                line((y + 1).min(height - 1)),
            ];
            let out = row.as_chunks_mut::<4>().0;
            if width <= 2 {
                for (x, pixel) in out.iter_mut().enumerate() {
                    let sharp = sharpen_clamped(lines, x, amount);
                    *pixel = adjust(sharp, lines[1][x][3]);
                }
                return;
            }
            out[0] = adjust(sharpen_clamped(lines, 0, amount), lines[1][0][3]);
            for x in 1..width - 1 {
                let sharp = sharpen_interior(lines, x, amount);
                out[x] = adjust(sharp, lines[1][x][3]);
            }
            let last = width - 1;
            out[last] = adjust(sharpen_clamped(lines, last, amount), lines[1][last][3]);
        });
    result
}

fn composite(color: [f32; 3], alpha: u8, fill: [f32; 3]) -> [u8; 4] {
    if alpha == u8::MAX {
        return with_alpha(color.map(byte), u8::MAX);
    }
    if alpha == 0 {
        return with_alpha(fill.map(byte), u8::MAX);
    }
    let share = f32::from(alpha) * (1.0 / 255.0);
    let mixed: [f32; 3] = std::array::from_fn(|i| fill[i] + (color[i] - fill[i]) * share);
    with_alpha(mixed.map(byte), u8::MAX)
}

/// Adds the difference to a small blur. The preview shader does the same.
fn sharpen_clamped(lines: [&[[u8; 4]]; 3], x: usize, amount: f32) -> [f32; 3] {
    let left = x.saturating_sub(1);
    let right = (x + 1).min(lines[0].len() - 1);
    sharpen_columns(lines, [left, x, right], amount)
}

fn sharpen_interior(lines: [&[[u8; 4]]; 3], x: usize, amount: f32) -> [f32; 3] {
    sharpen_columns(lines, [x - 1, x, x + 1], amount)
}

fn sharpen_columns(
    lines: [&[[u8; 4]]; 3],
    [left, mid, right]: [usize; 3],
    amount: f32,
) -> [f32; 3] {
    let [top, center, bottom] = lines;
    std::array::from_fn(|channel| {
        let row_sum = |line: &[[u8; 4]]| {
            u32::from(line[left][channel])
                + 2 * u32::from(line[mid][channel])
                + u32::from(line[right][channel])
        };
        let blurred = row_sum(top) + 2 * row_sum(center) + row_sum(bottom);
        let value = f32::from(center[mid][channel]);
        value + (value - real(blurred) * (1.0 / 16.0)) * amount
    })
}

const fn with_alpha([red, green, blue]: [u8; 3], alpha: u8) -> [u8; 4] {
    [red, green, blue, alpha]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::{Crop, Tone};

    /// Encodes the position of every pixel in its colour.
    fn chart(width: u32, height: u32) -> Pixels {
        let rgba = (0..height)
            .flat_map(|y| {
                (0..width).flat_map(move |x| [byte(real(x) * 8.0), byte(real(y) * 8.0), 128, 255])
            })
            .collect();
        Pixels::new(Size::new(width, height), rgba).expect("valid")
    }

    fn rendered(source: &Pixels, edit: Edit) -> Pixels {
        render(source.clone(), edit, &Cancel::default()).expect("renders")
    }

    #[test]
    fn render_should_return_an_unedited_photo_unchanged() {
        let source = chart(8, 6);
        assert_eq!(rendered(&source, Edit::default()), source, "bit exact");
    }

    #[test]
    fn render_should_agree_with_the_mapping_of_the_preview() {
        let source = chart(24, 16);
        for turns in 0..4 {
            for mirrored in [false, true] {
                let edit = Edit {
                    turns,
                    mirrored,
                    crop: Crop {
                        x: 0.25,
                        y: 0.25,
                        width: 0.5,
                        height: 0.5,
                    },
                    ..Edit::default()
                };
                let direct = rendered(&source, edit);
                let mapped = resample(&source, edit.mapping(source.size()), direct.size());
                assert_eq!(direct, mapped, "{turns} turns, mirrored: {mirrored}");
            }
        }
    }

    #[test]
    fn render_should_straighten_clockwise() {
        let mut source = Pixels::filled(Size::new(101, 101), [0, 0, 0, 255]);
        let middle = 50 * 101 * 4;
        source.rgba_mut()[middle..middle + 101 * 4].fill(255);
        let edit = Edit {
            straighten: 10.0,
            ..Edit::default()
        };
        let result = rendered(&source, edit);
        let brightest = |x: u32| {
            (0..101)
                .max_by_key(|y| result.pixel(x, *y).map(|pixel| pixel[0]))
                .expect("has rows")
        };
        assert!(
            brightest(10) < 45 && brightest(90) > 55,
            "the left end of a line rises: {} {}",
            brightest(10),
            brightest(90)
        );
    }

    #[test]
    fn render_should_fill_the_background() {
        let source = Pixels::filled(Size::new(2, 2), [200, 100, 0, 0]);
        let edit = Edit {
            background: Background::Color([1, 2, 3]),
            ..Edit::default()
        };
        assert_eq!(
            rendered(&source, edit).pixel(0, 0),
            Some([1, 2, 3, 255]),
            "transparent parts show the colour"
        );
    }

    #[test]
    fn render_should_not_sharpen_flat_areas() {
        let source = Pixels::filled(Size::new(5, 5), [90, 120, 30, 255]);
        let edit = Edit {
            tone: Tone {
                sharpness: 1.0,
                ..Tone::default()
            },
            ..Edit::default()
        };
        assert_eq!(rendered(&source, edit), source, "there are no edges");
    }

    #[test]
    fn render_should_limit_the_longest_edge() {
        let edit = Edit {
            longest_edge: Some(10),
            ..Edit::default()
        };
        assert_eq!(
            rendered(&chart(30, 15), edit).size(),
            Size::new(10, 5),
            "the ratio is kept"
        );
    }

    #[test]
    fn render_should_handle_empty_pictures_without_panicking() {
        let empty = Pixels::new(Size::new(0, 0), Vec::new()).expect("empty");
        for edit in [
            Edit::default(),
            Edit {
                straighten: 10.0,
                ..Edit::default()
            },
            Edit {
                tone: Tone {
                    sharpness: 0.5,
                    ..Tone::default()
                },
                ..Edit::default()
            },
        ] {
            assert_eq!(rendered(&empty, edit).size(), Size::new(0, 0), "{edit:?}");
        }
    }

    #[test]
    fn render_should_not_darken_the_edges_of_transparent_pictures() {
        let mut source = Pixels::filled(Size::new(60, 60), [0; 4]);
        for (number, pixel) in source
            .rgba_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            if (20..40).contains(&(number % 60)) && (20..40).contains(&(number / 60)) {
                *pixel = [255; 4];
            }
        }
        let edit = Edit {
            straighten: 12.0,
            ..Edit::default()
        };
        let result = rendered(&source, edit);
        let darkest = result
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| pixel[3] > 8)
            .map(|pixel| pixel[0])
            .min();
        assert_eq!(darkest, Some(255), "a white square has no grey outline");
    }
}
