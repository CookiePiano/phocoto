//! Several looks at one photo, and how their masks become one.
//!
//! The network sometimes misses a part of the subject. It rarely misses the same
//! part in a mirrored or enlarged photo, so the looks correct each other.

use std::ops::Range;
use std::sync::Arc;

use fast_image_resize as fir;
use rayon::prelude::*;

use crate::cast::{byte, index, pixels};
use crate::cutout::Blur;
use crate::{Error, MASK_EDGE, Pixels, Result, Size};

/// Where the photo is in the input of a distant view.
const DISTANT: Range<u32> = 102..922;
/// Values below this do not count as a part of the subject.
const FAINT: u8 = 26;
/// One in this many positions may lie outside of a close-up on every side.
const SPECKS: u32 = 500;
/// A close-up shows this share of the size of the subject around it.
const MARGIN: f64 = 0.1;
/// A close-up of more than this share of the photo shows nothing new.
const LARGEST_AREA: f64 = 0.9;
/// Masks are compared by their average within this radius, so that fine
/// differences at an edge do not count as a contradiction.
const COMPARED_RADIUS: usize = 7;
/// Masks that differ by less than this are averaged.
const TOLERATED: f32 = 0.2;
/// From this difference on only the masks on the side of the majority count.
const CONTRADICTION: f32 = 0.5;
/// Two looks contradict each other when more than this share of them does.
const CONTRADICTING_SHARE: f64 = 0.002;

/// A way to show a photo to the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum View {
    /// The photo as it is.
    Whole,
    /// Left and right exchanged.
    Mirrored,
    /// Smaller, with its border repeated around it.
    Distant,
    /// Only the surroundings of the subject.
    CloseUp(Area),
}

/// Part of a photo, measured in positions of a mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Area {
    left: u32,
    top: u32,
    width: u32,
    height: u32,
}

impl View {
    /// Enlarges the subject that `mask` found. Returns `None` when there is no
    /// subject or when it already fills the photo.
    pub(crate) fn close_up(mask: &[u8]) -> Option<Self> {
        let edge = index(MASK_EDGE);
        let mut columns = vec![0; edge];
        let mut rows = vec![0; edge];
        for (row, values) in rows.iter_mut().zip(mask.chunks_exact(edge)) {
            for (column, value) in columns.iter_mut().zip(values) {
                let hit = u32::from(*value > FAINT);
                *row += hit;
                *column += hit;
            }
        }
        let (left, width) = widened(extent(&columns)?);
        let (top, height) = widened(extent(&rows)?);
        let share = f64::from(width) * f64::from(height) / f64::from(MASK_EDGE).powi(2);
        (share <= LARGEST_AREA).then_some(Self::CloseUp(Area {
            left,
            top,
            width,
            height,
        }))
    }

    /// Prepares the input of the network.
    pub(crate) fn request(self, picture: &Pixels) -> Result<Arc<[u8]>> {
        let input = Size::new(MASK_EDGE, MASK_EDGE);
        let rgb = match self {
            Self::Whole => opaque(&picture.resized(input)?),
            Self::Mirrored => {
                let mut rgb = opaque(&picture.resized(input)?);
                mirror_rgb_rows(&mut rgb);
                rgb
            }
            Self::Distant => {
                let edge = DISTANT.end - DISTANT.start;
                let small = opaque(&picture.resized(Size::new(edge, edge))?);
                let row_bytes = index(MASK_EDGE) * 3;
                let small_row_bytes = index(edge) * 3;
                let left_pad = index(DISTANT.start) * 3;
                let right_start = index(DISTANT.end) * 3;
                let mut rgb = vec![0_u8; index(MASK_EDGE) * row_bytes];
                for (y, dst_row) in rgb.chunks_exact_mut(row_bytes).enumerate() {
                    let sy = y.clamp(index(DISTANT.start), index(DISTANT.end) - 1)
                        - index(DISTANT.start);
                    let src_row = &small[sy * small_row_bytes..(sy + 1) * small_row_bytes];
                    dst_row[left_pad..right_start].copy_from_slice(src_row);
                    let first_pixel = &src_row[..3];
                    for pixel in dst_row[..left_pad].as_chunks_mut::<3>().0 {
                        pixel.copy_from_slice(first_pixel);
                    }
                    let last_pixel = &src_row[small_row_bytes - 3..];
                    for pixel in dst_row[right_start..].as_chunks_mut::<3>().0 {
                        pixel.copy_from_slice(last_pixel);
                    }
                }
                rgb
            }
            Self::CloseUp(area) => {
                let across = f64::from(picture.size().width) / f64::from(MASK_EDGE);
                let down = f64::from(picture.size().height) / f64::from(MASK_EDGE);
                let part = [
                    f64::from(area.left) * across,
                    f64::from(area.top) * down,
                    f64::from(area.width) * across,
                    f64::from(area.height) * down,
                ];
                opaque(&picture.resized_part(part, input)?)
            }
        };
        Ok(Arc::from(rgb.into_boxed_slice()))
    }

    /// Converts an answer of the network to a mask of the whole photo.
    pub(crate) fn place(self, mut values: Vec<u8>) -> Result<Vec<u8>> {
        let edge = index(MASK_EDGE);
        match self {
            Self::Whole => Ok(values),
            Self::Mirrored => {
                values.chunks_exact_mut(edge).for_each(<[u8]>::reverse);
                Ok(values)
            }
            Self::Distant => {
                let photo = Area {
                    left: DISTANT.start,
                    top: DISTANT.start,
                    width: DISTANT.end - DISTANT.start,
                    height: DISTANT.end - DISTANT.start,
                };
                resized(&values, photo, Size::new(MASK_EDGE, MASK_EDGE))
            }
            Self::CloseUp(area) => {
                let whole = Area {
                    left: 0,
                    top: 0,
                    width: MASK_EDGE,
                    height: MASK_EDGE,
                };
                let part = resized(&values, whole, Size::new(area.width, area.height))?;
                values.fill(0);
                let (left, width) = (index(area.left), index(area.width));
                for (row, part) in values
                    .chunks_exact_mut(edge)
                    .skip(index(area.top))
                    .zip(part.chunks_exact(width))
                {
                    row[left..left + width].copy_from_slice(part);
                }
                Ok(values)
            }
        }
    }
}

/// Builds a horizontally mirrored network request from an existing whole-view request.
pub(crate) fn mirrored_from_whole(whole: &[u8]) -> Arc<[u8]> {
    let mut rgb = whole.to_vec();
    mirror_rgb_rows(&mut rgb);
    Arc::from(rgb.into_boxed_slice())
}

fn mirror_rgb_rows(rgb: &mut [u8]) {
    for row in rgb.chunks_exact_mut(index(MASK_EDGE) * 3) {
        row.as_chunks_mut::<3>().0.reverse();
    }
}

/// Removes the alpha channel.
fn opaque(picture: &Pixels) -> Vec<u8> {
    let rgba = picture.rgba();
    let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
    for &[red, green, blue, _] in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&[red, green, blue]);
    }
    rgb
}

/// Resamples a part of a mask.
fn resized(values: &[u8], part: Area, size: Size) -> Result<Vec<u8>> {
    let failed = |error: &dyn std::error::Error| Error::Background(error.to_string());
    let source = fir::images::ImageRef::new(MASK_EDGE, MASK_EDGE, values, fir::PixelType::U8)
        .map_err(|error| failed(&error))?;
    let mut target = fir::images::Image::new(size.width, size.height, fir::PixelType::U8);
    let options = fir::ResizeOptions::new()
        .resize_alg(fir::ResizeAlg::Convolution(fir::FilterType::Bilinear))
        .crop(
            f64::from(part.left),
            f64::from(part.top),
            f64::from(part.width),
            f64::from(part.height),
        );
    fir::Resizer::new()
        .resize(&source, &mut target, &options)
        .map_err(|error| failed(&error))?;
    Ok(target.into_vec())
}

/// First position and length of the part of a histogram that holds nearly all.
fn extent(counts: &[u32]) -> Option<(u32, u32)> {
    let specks = counts.iter().sum::<u32>() / SPECKS;
    let first = position_after(specks, counts.iter())?;
    let behind = position_after(specks, counts.iter().rev())?;
    let length = counts.len().checked_sub(first + behind)?;
    Some((u32::try_from(first).ok()?, u32::try_from(length).ok()?))
}

/// Finds where the running sum of `counts` exceeds `limit`.
fn position_after<'a>(limit: u32, mut counts: impl Iterator<Item = &'a u32>) -> Option<usize> {
    let mut sum = 0;
    counts.position(|count| {
        sum += count;
        sum > limit
    })
}

/// Adds the margin on both sides without leaving the photo.
fn widened((first, length): (u32, u32)) -> (u32, u32) {
    let margin = pixels(f64::from(length) * MARGIN);
    let start = first.saturating_sub(margin);
    let end = (first + length + margin).min(MASK_EDGE);
    (start, end - start)
}

/// Whether two masks of a photo disagree about a noticeable part of it.
pub(crate) fn contradict(first: &[u8], second: &[u8]) -> bool {
    let around = surroundings(&stacked([first, second]));
    let contradicting = around
        .iter()
        .filter(|[first, second]| (first - second).abs() > CONTRADICTION)
        .count();
    let share = |count: usize| f64::from(u32::try_from(count).unwrap_or(u32::MAX));
    share(contradicting) > share(around.len()) * CONTRADICTING_SHARE
}

/// Combines masks of one photo.
///
/// Where they are similar the result is their average. Where they contradict
/// each other the majority decides, because an average would leave a haze. The
/// `judge` takes part in that decision only: it is right about what belongs to
/// the subject, but too coarse for its edge.
pub(crate) fn merge<const N: usize>(masks: [&[u8]; N], judge: Option<&[u8]>) -> Vec<u8> {
    let values = stacked(masks);
    let around = surroundings(&values);
    let judge = judge.map(|mask| surroundings(&stacked([mask])));
    values
        .par_iter()
        .zip(&around)
        .enumerate()
        .map(|(position, (values, around))| {
            let vote = judge.as_ref().map(|judge| judge[position][0]);
            byte(combine(values, around, vote) * 255.0)
        })
        .collect()
}

fn combine<const N: usize>(values: &[f32; N], around: &[f32; N], judge: Option<f32>) -> f32 {
    let lowest = around.iter().copied().fold(1.0, f32::min);
    let highest = around.iter().copied().fold(0.0, f32::max);
    let contradiction =
        ((highest - lowest - TOLERATED) / (CONTRADICTION - TOLERATED)).clamp(0.0, 1.0);
    let is_subject = decide(around.iter().copied().chain(judge));
    let mut sum = 0.0;
    let mut weights = 0.0;
    for (value, around) in values.iter().zip(around) {
        let is_right = (*around > 0.5) == is_subject;
        let certainty = if is_right {
            (2.0 * around - 1.0).powi(2)
        } else {
            0.0
        };
        // The small share is left when no mask is certain.
        let weight = (1.0 - contradiction) + contradiction * (certainty + 1e-3);
        sum += value * weight;
        weights += weight;
    }
    sum / weights
}

/// Follows the majority, or the more certain side when there is none.
fn decide(votes: impl Iterator<Item = f32>) -> bool {
    let mut balance = 0;
    let mut certainty = 0.0;
    for vote in votes {
        balance += if vote > 0.5 { 1 } else { -1 };
        certainty += vote - 0.5;
    }
    balance > 0 || (balance == 0 && certainty > 0.0)
}

/// Puts the values of several masks for the same position together.
fn stacked<const N: usize>(masks: [&[u8]; N]) -> Vec<[f32; N]> {
    (0..masks.first().map_or(0, |mask| mask.len()))
        .into_par_iter()
        .map(|position| masks.map(|mask| f32::from(mask[position]) / 255.0))
        .collect()
}

fn surroundings<const N: usize>(values: &[[f32; N]]) -> Vec<[f32; N]> {
    let blur = Blur {
        width: index(MASK_EDGE),
        height: index(MASK_EDGE),
    };
    blur.apply(values, COMPARED_RADIUS)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: [u8; 4] = [200, 0, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 200, 255];

    /// A mask that is `inside` in a rectangle and 0 elsewhere.
    fn rectangle(left: u32, top: u32, right: u32, bottom: u32, inside: u8) -> Vec<u8> {
        (0..MASK_EDGE)
            .flat_map(|y| (0..MASK_EDGE).map(move |x| (x, y)))
            .map(|(x, y)| {
                let hit = (left..right).contains(&x) && (top..bottom).contains(&y);
                if hit { inside } else { 0 }
            })
            .collect()
    }

    /// Red on the left half, blue on the right half.
    fn two_colours() -> Pixels {
        let row: Vec<u8> = (0..200)
            .flat_map(|x| if x < 100 { RED } else { BLUE })
            .collect();
        Pixels::new(Size::new(200, 100), row.repeat(100)).expect("valid")
    }

    fn at(mask: &[u8], x: u32, y: u32) -> u8 {
        mask[index(y) * index(MASK_EDGE) + index(x)]
    }

    #[test]
    fn whole_view_should_show_the_photo_as_it_is() {
        let rgb = View::Whole.request(&two_colours()).expect("works");
        assert_eq!(
            (rgb.len(), &rgb[..3], &rgb[rgb.len() - 3..]),
            (3 * 1024 * 1024, &RED[..3], &BLUE[..3]),
            "interleaved without alpha"
        );
    }

    #[test]
    fn mirrored_view_should_exchange_left_and_right() {
        let rgb = View::Mirrored.request(&two_colours()).expect("works");
        assert_eq!(
            (&rgb[..3], &rgb[rgb.len() - 3..]),
            (&BLUE[..3], &RED[..3]),
            "blue comes first"
        );
    }

    #[test]
    fn mirrored_view_should_turn_its_answer_back() {
        let answer = rectangle(0, 0, 100, 1024, 255);
        let placed = View::Mirrored.place(answer).expect("works");
        assert_eq!(
            (at(&placed, 0, 5), at(&placed, 1023, 5)),
            (0, 255),
            "the subject is on the right"
        );
    }

    /// The area of a close-up of the subject in `mask`.
    fn area(mask: &[u8]) -> [u32; 4] {
        match View::close_up(mask) {
            Some(View::CloseUp(area)) => [area.left, area.top, area.width, area.height],
            other => panic!("expected a close-up, got {other:?}"),
        }
    }

    #[test]
    fn close_up_should_surround_the_subject() {
        let area = area(&rectangle(100, 200, 300, 700, 255));
        let error: u32 = area
            .iter()
            .zip([80, 150, 240, 600])
            .map(|(value, expected)| value.abs_diff(expected))
            .sum();
        assert!(error <= 12, "a tenth of its size around it: {area:?}");
    }

    #[test]
    fn close_up_should_ignore_specks() {
        let mut mask = rectangle(400, 400, 600, 600, 255);
        mask[0] = 255;
        let [left, ..] = area(&mask);
        assert!(left > 300, "the speck is far to the left: {left}");
    }

    #[test]
    fn close_up_should_need_a_subject_that_does_not_fill_the_photo() {
        let nothing = View::close_up(&rectangle(0, 0, 0, 0, 0));
        let everything = View::close_up(&rectangle(10, 10, 1010, 1010, 255));
        assert_eq!(
            (nothing, everything),
            (None, None),
            "no use in looking again"
        );
    }

    #[test]
    fn close_up_should_show_only_its_area() {
        let view = View::close_up(&rectangle(600, 100, 900, 900, 255)).expect("small subject");
        let rgb = view.request(&two_colours()).expect("works");
        assert!(
            rgb.as_chunks::<3>()
                .0
                .iter()
                .all(|pixel| pixel == &BLUE[..3]),
            "the red half is not visible"
        );
    }

    #[test]
    fn close_up_should_put_its_answer_where_it_belongs() {
        let view = View::close_up(&rectangle(100, 200, 300, 700, 255)).expect("small subject");
        let placed = view.place(vec![255; 1024 * 1024]).expect("works");
        assert_eq!(
            [
                at(&placed, 200, 450),
                at(&placed, 60, 450),
                at(&placed, 340, 450),
                at(&placed, 200, 130),
            ],
            [255, 0, 0, 0],
            "nothing outside of the area"
        );
    }

    #[test]
    fn merge_should_overrule_a_single_mistake() {
        let (hit, miss) = (vec![255; 1024 * 1024], vec![0; 1024 * 1024]);
        let merged = merge([&miss, &hit, &hit], None);
        assert!(
            merged.len() == hit.len() && merged.iter().all(|value| *value >= 254),
            "no haze is left: {:?}",
            merged.first()
        );
    }

    #[test]
    fn merge_should_average_small_differences() {
        let masks = [90, 100, 125].map(|value| vec![value; 1024 * 1024]);
        let merged = merge([&masks[0], &masks[1], &masks[2]], None);
        assert_eq!(merged.first(), Some(&105), "all three count");
    }

    /// The value that masks with one value each are merged to.
    fn merged<const N: usize>(values: [u8; N], judge: Option<u8>) -> Option<u8> {
        let even = |value| vec![value; 1024 * 1024];
        let masks = values.map(even);
        let judge = judge.map(even);
        let masks = std::array::from_fn::<_, N, _>(|i| masks[i].as_slice());
        merge(masks, judge.as_deref()).first().copied()
    }

    #[test]
    fn merge_should_decide_a_contradiction_without_a_haze() {
        assert_eq!(
            (merged([0, 200], None), merged([255, 60], None)),
            (Some(0), Some(255)),
            "the look that is more certain wins"
        );
    }

    #[test]
    fn merge_should_let_the_judge_vote_but_not_change_values() {
        assert_eq!(
            (merged([250, 0], Some(180)), merged([250, 0], Some(20))),
            (Some(250), Some(0)),
            "the judge decides which look is right"
        );
    }

    #[test]
    fn contradict_should_ignore_small_areas_and_soft_differences() {
        let subject = rectangle(200, 200, 800, 800, 255);
        let shifted = rectangle(202, 200, 802, 800, 255);
        let softer = rectangle(200, 200, 800, 800, 160);
        let half = rectangle(200, 200, 500, 800, 255);
        assert_eq!(
            [&shifted, &softer, &half].map(|other| contradict(&subject, other)),
            [false, false, true],
            "only a missing part matters"
        );
    }

    #[test]
    fn distant_view_should_repeat_the_border_around_a_smaller_photo() {
        let row: Vec<u8> = (0..200)
            .flat_map(|x| if x < 50 { RED } else { BLUE })
            .collect();
        let photo = Pixels::new(Size::new(200, 100), row.repeat(100)).expect("valid");
        let rgb = View::Distant.request(&photo).expect("works");
        let pixels = rgb.as_chunks::<3>().0;
        assert_eq!(
            [0, 295, 320, 1023].map(|x| pixels[512 * 1024 + x]),
            [[200, 0, 0], [200, 0, 0], [0, 0, 200], [0, 0, 200]],
            "the first quarter of the photo ends at 307"
        );
    }

    #[test]
    fn distant_view_should_cut_its_border_off_the_answer() {
        // The photo covers 820 of 1024 positions, so its first quarter ends at 307.
        let placed = View::Distant
            .place(rectangle(0, 0, 307, 1024, 255))
            .expect("works");
        assert_eq!(
            [250, 262].map(|x| at(&placed, x, 512) > 127),
            [true, false],
            "a quarter of the photo is a quarter of the mask"
        );
    }
}
