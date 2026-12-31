//! Plays GIF, WebP and APNG animations without keeping all frames in memory.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::Duration;

use image::codecs::gif::GifDecoder;
use image::codecs::png::PngDecoder;
use image::codecs::webp::WebPDecoder;
use image::metadata::Orientation;
use image::{AnimationDecoder, Frames, ImageDecoder, Limits};

use crate::color::convert_to_srgb;
use crate::format::Format;
use crate::memory::PICTURES;
use crate::{Error, Pixels, Result, Size, decode};

/// Frames decoded ahead of time. Together with the one on screen and the one
/// being decoded this bounds the memory use of any animation.
const FRAMES_AHEAD: usize = 2;
/// The canvas, the newest frame and the copies made while combining both.
const BYTES_PER_PIXEL: u64 = 16;
/// Browsers slow down animations that ask for less than this.
const SHORTEST_DELAY: Duration = Duration::from_millis(20);
const DEFAULT_DELAY: Duration = Duration::from_millis(100);

/// One picture of an animation.
#[derive(Debug, Clone)]
pub struct Frame {
    /// The complete picture.
    pub pixels: Pixels,
    /// How long it stays on screen.
    pub delay: Duration,
}

/// A running animation that repeats forever.
///
/// Dropping it stops the decoder.
#[derive(Debug)]
pub struct Animation {
    frames: Receiver<Frame>,
}

impl Animation {
    /// Starts decoding. Returns `None` for pictures with a single frame.
    ///
    /// # Errors
    ///
    /// Fails when the file is unreadable or damaged.
    pub fn open(path: &Path, format: Format, bounds: Size) -> Result<Option<Self>> {
        let (ready_tx, ready_rx) = sync_channel::<Result<Option<()>>>(1);
        let (sender, frames) = sync_channel(FRAMES_AHEAD);
        let path = path.to_path_buf();
        std::thread::Builder::new()
            .name("animation".to_owned())
            .spawn(move || {
                let mut opened = match open_frames(&path, format) {
                    Ok(Some(opened)) => opened,
                    Ok(None) => {
                        let _ = ready_tx.send(Ok(None));
                        return;
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let first = match opened.frames.next().transpose() {
                    Ok(Some(frame)) => frame,
                    Ok(None) => {
                        let _ = ready_tx.send(Ok(None));
                        return;
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error.into()));
                        return;
                    }
                };
                let second = match opened.frames.next().transpose() {
                    Ok(Some(frame)) => frame,
                    Ok(None) => {
                        let _ = ready_tx.send(Ok(None));
                        return;
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error.into()));
                        return;
                    }
                };
                if ready_tx.send(Ok(Some(()))).is_err() {
                    return;
                }
                if !send_opened(opened, [first, second], bounds, &sender) {
                    return;
                }
                while play_once(&path, format, bounds, &sender) {}
            })?;
        match ready_rx.recv() {
            Ok(Ok(Some(()))) => Ok(Some(Self { frames })),
            Ok(Ok(None)) => Ok(None),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(Error::Damaged(
                "the animation stopped unexpectedly".to_owned(),
            )),
        }
    }

    /// Waits for the next frame. Returns `None` when the file became unreadable.
    #[must_use]
    pub fn next_frame(&self) -> Option<Frame> {
        self.frames.recv().ok()
    }
}

struct Opened {
    frames: Frames<'static>,
    orientation: Orientation,
    profile: Option<Vec<u8>>,
}

/// Sends the already-decoded first two frames followed by the remainder of the first loop.
fn send_opened(
    opened: Opened,
    initial: [image::Frame; 2],
    bounds: Size,
    sender: &SyncSender<Frame>,
) -> bool {
    let mut sent = false;
    for frame in initial {
        let Ok(converted) =
            convert_frame(frame, bounds, opened.orientation, opened.profile.as_deref())
        else {
            return false;
        };
        if sender.send(converted).is_err() {
            return false;
        }
        sent = true;
    }
    for frame in opened.frames {
        let Ok(frame) = frame else { break };
        let Ok(converted) =
            convert_frame(frame, bounds, opened.orientation, opened.profile.as_deref())
        else {
            break;
        };
        if sender.send(converted).is_err() {
            return false;
        }
        sent = true;
    }
    sent
}

/// Sends every frame once. Returns whether to start over.
fn play_once(path: &Path, format: Format, bounds: Size, sender: &SyncSender<Frame>) -> bool {
    let Ok(Some(opened)) = open_frames(path, format) else {
        return false;
    };
    let mut sent = false;
    for frame in opened.frames {
        let Ok(frame) = frame else { break };
        let Ok(converted) =
            convert_frame(frame, bounds, opened.orientation, opened.profile.as_deref())
        else {
            break;
        };
        if sender.send(converted).is_err() {
            return false;
        }
        sent = true;
    }
    sent
}

fn convert_frame(
    frame: image::Frame,
    bounds: Size,
    orientation: Orientation,
    profile: Option<&[u8]>,
) -> Result<Frame> {
    let delay = effective_delay(Duration::from(frame.delay()));
    let fit_bounds = if decode::is_transposed(orientation) {
        bounds.transposed()
    } else {
        bounds
    };
    let mut pixels = Pixels::from_image(frame.into_buffer()).fitted(fit_bounds)?;
    if let Some(profile) = profile {
        convert_to_srgb(&mut pixels, profile);
    }
    Ok(Frame {
        pixels: pixels.oriented(orientation),
        delay,
    })
}

fn effective_delay(delay: Duration) -> Duration {
    if delay < SHORTEST_DELAY {
        DEFAULT_DELAY
    } else {
        delay
    }
}

fn prepare_decoder(
    decoder: &mut impl ImageDecoder,
    limits: Limits,
) -> Result<(Orientation, Option<Vec<u8>>)> {
    let (width, height) = decoder.dimensions();
    let size = Size::new(width, height);
    decode::check_size(size)?;
    if !PICTURES.fits(size.area() * BYTES_PER_PIXEL) {
        return Err(Error::NotEnoughMemory);
    }
    decoder.set_limits(limits)?;
    let profile = decoder.icc_profile().unwrap_or(None);
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    Ok((orientation, profile))
}

fn open_frames(path: &Path, format: Format) -> Result<Option<Opened>> {
    let reader = BufReader::new(File::open(path)?);
    let mut limits = Limits::no_limits();
    limits.max_alloc = Some(decode::MAX_DECODER_MEMORY);
    Ok(match format {
        Format::Gif => {
            let mut decoder = GifDecoder::new(reader)?;
            let (orientation, profile) = prepare_decoder(&mut decoder, limits)?;
            Some(Opened {
                frames: decoder.into_frames(),
                orientation,
                profile,
            })
        }
        Format::WebP => {
            let mut decoder = WebPDecoder::new(reader)?;
            if !decoder.has_animation() {
                return Ok(None);
            }
            let (orientation, profile) = prepare_decoder(&mut decoder, limits)?;
            Some(Opened {
                frames: decoder.into_frames(),
                orientation,
                profile,
            })
        }
        Format::Png => {
            let mut decoder = PngDecoder::with_limits(reader, limits.clone())?;
            if !decoder.is_apng()? {
                return Ok(None);
            }
            let (orientation, profile) = prepare_decoder(&mut decoder, limits)?;
            Some(Opened {
                frames: decoder.apng()?.into_frames(),
                orientation,
                profile,
            })
        }
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::gif::GifEncoder;
    use image::{Delay, RgbaImage};
    use std::path::PathBuf;

    fn gif(folder: &Path, shades: &[u8]) -> PathBuf {
        let path = folder.join("animation.gif");
        let mut encoder = GifEncoder::new(File::create(&path).expect("writable"));
        for shade in shades {
            let picture = RgbaImage::from_pixel(40, 20, image::Rgba([*shade, 0, 0, 255]));
            let delay = Delay::from_numer_denom_ms(50, 1);
            encoder
                .encode_frame(image::Frame::from_parts(picture, 0, 0, delay))
                .expect("encodes");
        }
        path
    }

    #[test]
    fn open_should_repeat_the_animation() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let path = gif(folder.path(), &[0, 100, 200]);
        let animation = Animation::open(&path, Format::Gif, Size::new(100, 100))
            .expect("readable")
            .expect("animated");
        let shades: Vec<u8> = (0..4)
            .filter_map(|_| animation.next_frame())
            .filter_map(|frame| frame.pixels.pixel(0, 0))
            .map(|[red, ..]| red)
            .collect();
        assert_eq!(shades, [0, 100, 200, 0], "starts over after the last frame");
    }

    #[test]
    fn open_should_shrink_frames_to_the_bounds() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let path = gif(folder.path(), &[0, 100]);
        let frame = Animation::open(&path, Format::Gif, Size::new(20, 20))
            .expect("readable")
            .expect("animated")
            .next_frame()
            .expect("has frames");
        assert_eq!(
            (frame.pixels.size(), frame.delay),
            (Size::new(20, 10), Duration::from_millis(50)),
            "keeps timing and aspect ratio"
        );
    }

    #[test]
    fn open_should_treat_a_single_frame_as_a_still_picture() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let path = gif(folder.path(), &[7]);
        let animation = Animation::open(&path, Format::Gif, Size::new(9, 9)).expect("readable");
        assert!(animation.is_none(), "nothing to play");
    }

    #[test]
    fn effective_delay_should_slow_down_impossible_speeds() {
        assert_eq!(
            effective_delay(Duration::ZERO),
            DEFAULT_DELAY,
            "same as web browsers"
        );
    }
}
