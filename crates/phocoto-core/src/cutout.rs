use fast_image_resize as fir;
use rayon::prelude::*;

use crate::cast::{byte, index, real, split};
use crate::{Error, Pixels, Result, Size};

/// Width and height of a [`Mask`].
pub const MASK_EDGE: u32 = 1024;

/// Radius and tolerance of the filter that aligns the mask with the photo.
const GUIDE_RADIUS: usize = 2;
const GUIDE_TOLERANCE: f32 = 1e-4;
/// Blur radii used to estimate the pure subject and background colours.
const COLOR_RADII: [usize; 2] = [90, 6];

/// How strongly each part of a photo belongs to its subject.
///
/// Always square; it is stretched over the photo it was made for.
#[derive(Clone, PartialEq, Eq)]
pub struct Mask(Vec<u8>);

impl std::fmt::Debug for Mask {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Mask")
    }
}

impl Mask {
    /// Wraps one opacity byte per position. Returns `None` for a wrong length.
    #[must_use]
    pub fn new(values: Vec<u8>) -> Option<Self> {
        (values.len() == index(MASK_EDGE) * index(MASK_EDGE)).then_some(Self(values))
    }

    /// Share of the photo covered by the subject, from 0 to 1.
    #[must_use]
    pub fn coverage(&self) -> f32 {
        let covered = self.0.iter().filter(|value| **value > 127).count();
        real(u32::try_from(covered).unwrap_or(u32::MAX)) / real(MASK_EDGE * MASK_EDGE)
    }

    fn resized(&self, size: Size) -> Result<Vec<f32>> {
        let failed = |error: &dyn std::error::Error| Error::Damaged(error.to_string());
        let source = fir::images::ImageRef::new(MASK_EDGE, MASK_EDGE, &self.0, fir::PixelType::U8)
            .map_err(|error| failed(&error))?;
        let mut target = fir::images::Image::new(size.width, size.height, fir::PixelType::U8);
        fir::Resizer::new()
            .resize(&source, &mut target, None)
            .map_err(|error| failed(&error))?;
        Ok(target
            .buffer()
            .iter()
            .map(|value| f32::from(*value) / 255.0)
            .collect())
    }
}

/// Values computed at reduced resolution and interpolated for every pixel.
///
/// `slope` and `offset` turn a colour into opacity.
#[derive(Clone, Copy)]
struct Hint {
    slope: [f32; 3],
    offset: f32,
    subject: [f32; 3],
    background: [f32; 3],
}

/// Makes everything but the subject transparent.
///
/// The edge of the coarse mask is aligned with the photo by a guided filter, and
/// the old background is removed from the colours of half transparent pixels, so
/// that hair has no coloured fringe.
///
/// # Errors
///
/// Fails only for empty pictures.
pub fn cut_out(mut picture: Pixels, mask: &Mask) -> Result<Pixels> {
    let full = picture.size();
    if full.area() == 0 {
        return Err(Error::Damaged("the picture is empty".to_owned()));
    }
    let size = full.fit_within(Size::new(MASK_EDGE, MASK_EDGE));
    let hints = hints(&picture.resized(size)?, &mask.resized(size)?);

    let columns = index(size.width);
    let step = (
        real(size.width) / real(full.width),
        real(size.height) / real(full.height),
    );
    let x_samples: Vec<(usize, usize, f32)> = (0_u32..full.width)
        .map(|x| {
            let (left, across) = split((real(x) + 0.5) * step.0 - 0.5);
            let left = index(left.min(size.width - 1));
            let right = (left + 1).min(columns - 1);
            (left, right, across)
        })
        .collect();
    picture
        .rgba_mut()
        .par_chunks_exact_mut(index(full.width) * 4)
        .zip(0_u32..full.height)
        .for_each_init(
            || Vec::with_capacity(columns),
            |row_hints, (row, y)| {
                let (top, down) = split((real(y) + 0.5) * step.1 - 0.5);
                let top = index(top.min(size.height - 1));
                let bottom = (top + 1).min(index(size.height) - 1);
                let upper = &hints[top * columns..(top + 1) * columns];
                let lower = &hints[bottom * columns..(bottom + 1) * columns];
                row_hints.clear();
                row_hints.extend(upper.iter().zip(lower).map(|(up, lo)| Hint {
                    slope: lerp3(up.slope, lo.slope, down),
                    offset: lerp(up.offset, lo.offset, down),
                    subject: lerp3(up.subject, lo.subject, down),
                    background: lerp3(up.background, lo.background, down),
                }));
                for (pixel, &(left, right, across)) in
                    row.as_chunks_mut::<4>().0.iter_mut().zip(&x_samples)
                {
                    let (h0, h1) = (row_hints[left], row_hints[right]);
                    let slope = lerp3(h0.slope, h1.slope, across);
                    let offset = lerp(h0.offset, h1.offset, across);
                    let [red, green, blue, alpha] = *pixel;
                    let color = [red, green, blue].map(|value| f32::from(value) * (1.0 / 255.0));
                    let opacity = clean(dot(slope, color) + offset);
                    if opacity >= 1.0 && alpha == u8::MAX {
                        continue;
                    }
                    let subject = lerp3(h0.subject, h1.subject, across);
                    if opacity <= 0.0 {
                        let [r, g, b] = subject.map(|value| byte(value.clamp(0.0, 1.0) * 255.0));
                        *pixel = [r, g, b, 0];
                        continue;
                    }
                    let background = lerp3(h0.background, h1.background, across);
                    let [r, g, b] = std::array::from_fn(|i| {
                        byte(subject_color(color[i], opacity, subject[i], background[i]) * 255.0)
                    });
                    *pixel = [r, g, b, byte(opacity * f32::from(alpha))];
                }
            },
        );
    Ok(picture)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

/// Snaps nearly solid and nearly empty values, which removes a faint haze.
fn clean(opacity: f32) -> f32 {
    ((opacity - 0.02) / 0.96).clamp(0.0, 1.0)
}

/// Removes the share of the background from a mixed colour.
fn subject_color(color: f32, opacity: f32, subject: f32, background: f32) -> f32 {
    let mixed = opacity * subject + (1.0 - opacity) * background;
    (subject + opacity * (color - mixed)).clamp(0.0, 1.0)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn hints(picture: &Pixels, mask: &[f32]) -> Vec<Hint> {
    let blur = Blur {
        width: index(picture.size().width),
        height: index(picture.size().height),
    };
    let colors: Vec<[f32; 3]> = picture
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|[red, green, blue, _]| [*red, *green, *blue].map(|value| f32::from(value) / 255.0))
        .collect();
    let (slope, offset) = guided_filter(blur, &colors, mask);
    let [subject, background] = pure_colors(blur, &colors, mask);
    slope
        .into_iter()
        .zip(offset)
        .zip(subject.into_iter().zip(background))
        .map(|((slope, offset), (subject, background))| Hint {
            slope,
            offset,
            subject,
            background,
        })
        .collect()
}

/// Fits opacity as a linear function of the colour around every pixel
/// ("Guided Image Filtering", He et al.).
///
/// All three channels count, because a subject is often as bright as what is
/// behind it.
fn guided_filter(blur: Blur, colors: &[[f32; 3]], mask: &[f32]) -> (Vec<[f32; 3]>, Vec<f32>) {
    let moments: Vec<[f32; 13]> = colors
        .par_iter()
        .zip(mask)
        .map(|(&[r, g, b], &opacity)| {
            [
                r,
                g,
                b,
                opacity,
                r * r,
                r * g,
                r * b,
                g * g,
                g * b,
                b * b,
                r * opacity,
                g * opacity,
                b * opacity,
            ]
        })
        .collect();
    let fits: Vec<[f32; 4]> = blur
        .apply(&moments, GUIDE_RADIUS)
        .into_par_iter()
        .map(|[r, g, b, opacity, rr, rg, rb, gg, gb, bb, ro, go, bo]| {
            let spread = [
                rr - r * r + GUIDE_TOLERANCE,
                rg - r * g,
                rb - r * b,
                gg - g * g + GUIDE_TOLERANCE,
                gb - g * b,
                bb - b * b + GUIDE_TOLERANCE,
            ];
            let shared = [ro - r * opacity, go - g * opacity, bo - b * opacity];
            let slope = solve_symmetric(spread, shared);
            let offset = opacity - dot(slope, [r, g, b]);
            [slope[0], slope[1], slope[2], offset]
        })
        .collect();
    blur.apply(&fits, GUIDE_RADIUS)
        .into_iter()
        .map(|[red, green, blue, offset]| ([red, green, blue], offset))
        .unzip()
}

/// Solves `matrix * x = right` for the upper triangle of a symmetric matrix,
/// given row by row, whose determinant is positive.
fn solve_symmetric(matrix: [f32; 6], right: [f32; 3]) -> [f32; 3] {
    let [xx, xy, xz, yy, yz, zz] = matrix.map(f64::from);
    let right = right.map(f64::from);
    let cofactors = [
        [yy * zz - yz * yz, xz * yz - xy * zz, xy * yz - xz * yy],
        [xz * yz - xy * zz, xx * zz - xz * xz, xy * xz - xx * yz],
        [xy * yz - xz * yy, xy * xz - xx * yz, xx * yy - xy * xy],
    ];
    let scale = 1.0 / (xx * cofactors[0][0] + xy * cofactors[0][1] + xz * cofactors[0][2]);
    cofactors
        .map(|row| row[0] * right[0] + row[1] * right[1] + row[2] * right[2])
        .map(|value| narrow(value * scale))
}

/// Estimates the unmixed colours of the subject and its background
/// ("Approximate Fast Foreground Colour Estimation", Forte).
fn pure_colors(blur: Blur, colors: &[[f32; 3]], mask: &[f32]) -> [Vec<[f32; 3]>; 2] {
    let mut subject = colors.to_vec();
    let mut background = colors.to_vec();
    let mut smooth = vec![[0.0; 3]; colors.len()];
    let mut weighted = vec![[0.0; 7]; colors.len()];
    for radius in COLOR_RADII {
        weighted
            .par_iter_mut()
            .zip(subject.par_iter())
            .zip(background.par_iter())
            .zip(mask.par_iter())
            .for_each(|(((out, &[r, g, b]), &[s, t, u]), &opacity)| {
                let rest = 1.0 - opacity;
                *out = [
                    r * opacity,
                    g * opacity,
                    b * opacity,
                    s * rest,
                    t * rest,
                    u * rest,
                    opacity,
                ];
            });
        let blurred = blur.apply(&weighted, radius);
        smooth
            .par_iter_mut()
            .zip(background.par_iter_mut())
            .zip(blurred.par_iter())
            .for_each(|((sm, bg), &[r, g, b, s, t, u, opacity])| {
                let subject_scale = 1.0 / (opacity + 1e-5);
                let background_scale = 1.0 / (1.0 - opacity + 1e-5);
                *sm = [r * subject_scale, g * subject_scale, b * subject_scale];
                *bg = [
                    s * background_scale,
                    t * background_scale,
                    u * background_scale,
                ];
            });
        subject
            .par_iter_mut()
            .zip(smooth.par_iter())
            .zip(background.par_iter())
            .zip(colors.par_iter())
            .zip(mask.par_iter())
            .for_each(|((((sub, sm), bg), color), &opacity)| {
                *sub = std::array::from_fn(|i| subject_color(color[i], opacity, sm[i], bg[i]));
            });
    }
    [smooth, background]
}

/// Box blur for planes of a fixed size.
#[derive(Clone, Copy)]
pub(crate) struct Blur {
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl Blur {
    /// Averages a square around every value, clipped at the border.
    pub(crate) fn apply<const N: usize>(self, values: &[[f32; N]], radius: usize) -> Vec<[f32; N]> {
        if self.width == 0 || self.height == 0 || values.is_empty() {
            return values.to_vec();
        }
        let across = average_rows(values, self.width, radius);
        average_columns(&across, self.width, self.height, radius)
    }
}

fn average_rows<const N: usize>(values: &[[f32; N]], width: usize, radius: usize) -> Vec<[f32; N]> {
    let mut result = vec![[0.0; N]; values.len()];
    result
        .par_chunks_exact_mut(width)
        .zip(values.par_chunks_exact(width))
        .for_each(|(result, row)| {
            let mut sum = [0.0_f64; N];
            let mut count = 0_u32;
            let add = |sum: &mut [f64; N], value: &[f32; N], sign: f64| {
                for (sum, value) in sum.iter_mut().zip(value) {
                    *sum += f64::from(*value) * sign;
                }
            };
            for value in &row[..radius.min(width)] {
                add(&mut sum, value, 1.0);
                count += 1;
            }
            for (x, result) in result.iter_mut().enumerate() {
                if let Some(value) = row.get(x + radius) {
                    add(&mut sum, value, 1.0);
                    count += 1;
                }
                if x > radius {
                    add(&mut sum, &row[x - radius - 1], -1.0);
                    count -= 1;
                }
                let inv = 1.0 / f64::from(count);
                *result = sum.map(|sum| narrow(sum * inv));
            }
        });
    result
}

fn average_columns<const N: usize>(
    values: &[[f32; N]],
    width: usize,
    height: usize,
    radius: usize,
) -> Vec<[f32; N]> {
    let mut result = vec![[0.0; N]; values.len()];
    let band_rows = (height / rayon::current_num_threads().max(1)).max(32);
    let band_elems = band_rows * width;
    result
        .par_chunks_mut(band_elems)
        .enumerate()
        .for_each(|(band_idx, band_out)| {
            let y_start = band_idx * band_rows;
            let mut sum = vec![[0.0_f64; N]; width];
            let top0 = y_start.saturating_sub(radius);
            let bottom0 = (y_start + radius).min(height - 1);
            for y in top0..=bottom0 {
                let src = &values[y * width..(y + 1) * width];
                for (acc, value) in sum.iter_mut().zip(src) {
                    for (a, v) in acc.iter_mut().zip(value) {
                        *a += f64::from(*v);
                    }
                }
            }
            let mut count = u32::try_from(bottom0 - top0 + 1).unwrap_or(u32::MAX);
            for (local_y, out_row) in band_out.chunks_exact_mut(width).enumerate() {
                let y = y_start + local_y;
                if local_y > 0 {
                    if let Some(add_y) = y.checked_add(radius).filter(|add_y| *add_y < height) {
                        let src = &values[add_y * width..(add_y + 1) * width];
                        for (acc, value) in sum.iter_mut().zip(src) {
                            for (a, v) in acc.iter_mut().zip(value) {
                                *a += f64::from(*v);
                            }
                        }
                        count += 1;
                    }
                    if y > radius {
                        let sub_y = y - radius - 1;
                        let src = &values[sub_y * width..(sub_y + 1) * width];
                        for (acc, value) in sum.iter_mut().zip(src) {
                            for (a, v) in acc.iter_mut().zip(value) {
                                *a -= f64::from(*v);
                            }
                        }
                        count -= 1;
                    }
                }
                let inv = 1.0 / f64::from(count);
                for (dst, acc) in out_row.iter_mut().zip(&sum) {
                    *dst = acc.map(|s| narrow(s * inv));
                }
            }
        });
    result
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "intermediate results need f64, final ones do not"
)]
fn narrow(value: f64) -> f32 {
    value as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mask whose left part is the subject, with a soft edge.
    fn mask(edge: f32) -> Mask {
        let row: Vec<u8> = (0..MASK_EDGE)
            .map(|x| byte((edge - real(x)) / 8.0 * 255.0 + 127.5))
            .collect();
        Mask::new(row.repeat(index(MASK_EDGE))).expect("square")
    }

    /// Red subject on the left of a blue background, mixed over a few pixels.
    fn photo() -> Pixels {
        let row: Vec<u8> = (0..MASK_EDGE)
            .flat_map(|x| {
                let share = ((512.0 - real(x)) / 8.0 + 0.5).clamp(0.0, 1.0);
                [byte(230.0 * share), 20, byte(230.0 * (1.0 - share)), 255]
            })
            .collect();
        Pixels::new(Size::new(MASK_EDGE, 64), row.repeat(64)).expect("valid")
    }

    #[test]
    fn cut_out_should_keep_the_subject_and_drop_the_rest() {
        let result = cut_out(photo(), &mask(512.0)).expect("works");
        assert!(
            result.pixel(100, 30) == Some([230, 20, 0, 255])
                && result.pixel(900, 30).is_some_and(|pixel| pixel[3] == 0),
            "{:?} {:?}",
            result.pixel(100, 30),
            result.pixel(900, 30)
        );
    }

    #[test]
    fn cut_out_should_remove_the_background_colour_from_the_edge() {
        let result = cut_out(photo(), &mask(512.0)).expect("works");
        let [red, _, blue, alpha] = result.pixel(512, 30).expect("inside");
        assert!(
            (60..200).contains(&alpha) && red > 190 && blue < 40,
            "half transparent but purely red: {red} {blue} {alpha}"
        );
    }

    #[test]
    fn cut_out_should_follow_an_edge_between_equally_bright_colours() {
        let row: Vec<u8> = (0..MASK_EDGE)
            .flat_map(|x| {
                if x < 512 {
                    [200, 50, 50, 255]
                } else {
                    [0, 141, 106, 255]
                }
            })
            .collect();
        let photo = Pixels::new(Size::new(MASK_EDGE, 64), row.repeat(64)).expect("valid");
        let result = cut_out(photo, &mask(512.0)).expect("works");
        let alpha = |x| result.pixel(x, 30).map_or(0, |pixel| pixel[3]);
        assert!(
            alpha(511).saturating_sub(alpha(512)) > 60,
            "the sharp colour change is found: {} {}",
            alpha(511),
            alpha(512)
        );
    }

    #[test]
    fn solve_symmetric_should_invert_the_product() {
        let [x, y, z] = solve_symmetric([4.0, 1.0, 0.5, 3.0, -1.0, 2.0], [7.5, 4.0, 4.5]);
        assert!(
            (x - 1.0).abs() < 1e-5 && (y - 2.0).abs() < 1e-5 && (z - 3.0).abs() < 1e-5,
            "expected 1 2 3, got {x} {y} {z}"
        );
    }

    #[test]
    fn blur_should_keep_constant_areas() {
        let blur = Blur {
            width: 7,
            height: 5,
        };
        let result = blur.apply(&[[0.25_f32]; 35], 3);
        assert!(
            result.iter().all(|[value]| (value - 0.25).abs() < 1e-6),
            "the border is not darkened"
        );
    }

    #[test]
    fn mask_should_report_its_coverage() {
        assert!(
            (mask(512.0).coverage() - 0.5).abs() < 0.01,
            "half of the photo"
        );
    }
}
