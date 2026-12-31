//! Decompresses the pictures of a movie.

use super::movie::Video;
use super::picture::Planes;
use crate::Result;

/// Whether this build can play movies.
pub(super) const IS_AVAILABLE: bool = cfg!(feature = "heif");

/// Pictures with the times they are shown at.
pub(super) type Shown = Vec<(i64, Planes)>;

/// Decompresses pictures one after the other. They can come out later and in
/// another order than they went in.
pub(super) trait Decoder: Send {
    fn decode(&mut self, sample: &[u8], time: i64) -> Result<Shown>;

    /// The pictures that are still missing after the last one went in.
    fn finish(&mut self) -> Shown;
}

#[cfg(not(feature = "heif"))]
pub(super) fn open(_video: &Video) -> Result<Box<dyn Decoder>> {
    Err(crate::Error::Unsupported)
}

#[cfg(feature = "heif")]
pub(super) fn open(video: &Video) -> Result<Box<dyn Decoder>> {
    use super::movie::Codec;
    Ok(match video.codec {
        Codec::Hevc => Box::new(codecs::Hevc::new(&video.setup)?),
        Codec::H264 => Box::new(codecs::H264::new(video)?),
    })
}

#[cfg(feature = "heif")]
mod codecs {
    use std::collections::VecDeque;

    use fast_image_resize::pixels::U16;
    use heifer_hevc_dec::{DecodeOptions, SequenceDecoder};
    use rust_h264::decoder::Frame;
    use rust_h264::nal::{parse_avcc, parse_avcc_config, parse_sps_info};
    use rust_h264::threading::ThreadedDecoder;

    use super::super::movie::Video;
    use super::super::picture::{Plane, PlaneSamples, Planes, Range};
    use super::{Decoder, Shown};
    use crate::{Error, Result, Size};

    /// Live Photos have about three megapixels.
    const MAX_PIXELS: u64 = 16_000_000;
    /// More threads than this hardly make a picture faster.
    const MAX_THREADS: usize = 8;

    fn threads() -> usize {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_THREADS)
    }

    #[expect(clippy::needless_pass_by_value, reason = "errors come from map_err")]
    fn damaged(error: impl ToString) -> Error {
        Error::Damaged(error.to_string())
    }

    fn incomplete() -> Error {
        damaged("incomplete video setup")
    }

    pub(super) struct Hevc {
        decoder: SequenceDecoder,
        /// Bytes in front of every unit that hold its length.
        prefix: usize,
        /// The current picture, kept to reuse its memory.
        stream: Vec<u8>,
    }

    impl Hevc {
        pub(super) fn new(setup: &[u8]) -> Result<Self> {
            let options = DecodeOptions::new()
                .with_max_threads(threads())
                .with_max_pixels(MAX_PIXELS);
            let mut decoder = SequenceDecoder::new(options);
            let prefix = usize::from(setup.get(21).ok_or_else(incomplete)? & 3) + 1;
            let sets = parameter_sets(setup).ok_or_else(incomplete)?;
            decoder.add_parameter_sets(&sets).map_err(damaged)?;
            Ok(Self {
                decoder,
                prefix,
                stream: Vec::new(),
            })
        }
    }

    /// Lists the units of an `hvcC` box behind start codes.
    fn parameter_sets(setup: &[u8]) -> Option<Vec<u8>> {
        let mut sets = Vec::new();
        let (lists, mut rest) = setup.get(22..)?.split_first()?;
        for _ in 0..*lists {
            let (header, units) = rest.split_first_chunk::<3>()?;
            rest = units;
            for _ in 0..u16::from_be_bytes([header[1], header[2]]) {
                let (length, units) = rest.split_first_chunk()?;
                let length = usize::from(u16::from_be_bytes(*length));
                let (unit, units) = units.split_at_checked(length)?;
                sets.extend([0, 0, 0, 1]);
                sets.extend(unit);
                rest = units;
            }
        }
        Some(sets)
    }

    impl Decoder for Hevc {
        fn decode(&mut self, mut sample: &[u8], time: i64) -> Result<Shown> {
            self.stream.clear();
            while !sample.is_empty() {
                let (length, rest) = sample
                    .split_at_checked(self.prefix)
                    .ok_or_else(incomplete)?;
                let length = length
                    .iter()
                    .fold(0, |length, byte| (length << 8) | usize::from(*byte));
                let (unit, rest) = rest.split_at_checked(length).ok_or_else(incomplete)?;
                self.stream.extend([0, 0, 0, 1]);
                self.stream.extend(unit);
                sample = rest;
            }
            let Some(frame) = self.decoder.decode_or_skip(&self.stream).map_err(damaged)? else {
                return Ok(Vec::new());
            };
            let sizes = [0, 1, 2].map(|part| Size::new(frame.widths[part], frame.heights[part]));
            let parts = parts(
                frame
                    .planes
                    .map(|samples| PlaneSamples::U16(samples.into_iter().map(U16::new).collect())),
                sizes,
            );
            let picture = Planes {
                parts,
                depth: frame.bit_depth[0],
                range: frame.full_range.into(),
                matrix: frame.matrix_coeffs.into(),
            };
            Ok(vec![(time, picture)])
        }

        fn finish(&mut self) -> Shown {
            Vec::new()
        }
    }

    fn parts(samples: [PlaneSamples; 3], sizes: [Size; 3]) -> [Plane; 3] {
        let mut sizes = sizes.into_iter();
        samples.map(|samples| Plane {
            size: sizes.next().unwrap_or(Size::new(0, 0)),
            samples,
        })
    }

    pub(super) struct H264 {
        decoder: ThreadedDecoder,
        prefix: usize,
        range: Range,
        matrix: u16,
        /// The times of all pictures in the order they are shown, which is the
        /// order this decoder returns them in.
        times: VecDeque<i64>,
    }

    impl H264 {
        pub(super) fn new(video: &Video) -> Result<Self> {
            let setup = parse_avcc_config(&video.setup).map_err(damaged)?;
            let info = setup.sps_nals.first().ok_or_else(incomplete)?;
            let info = parse_sps_info(info).map_err(damaged)?;
            if Size::new(info.coded_width, info.coded_height).area() > MAX_PIXELS {
                return Err(Error::TooLarge {
                    width: info.width,
                    height: info.height,
                });
            }
            let waiting = info.max_reorder_frames.unwrap_or(info.reference_frames);
            let waiting = usize::try_from(waiting).unwrap_or(16).clamp(1, 16);
            let mut decoder = ThreadedDecoder::with_max_depth(threads(), waiting);
            for unit in setup.sps_nals.iter().chain(&setup.pps_nals) {
                decoder.decode_nal(unit).map_err(damaged)?;
            }
            let mut times: Vec<i64> = video.samples.iter().map(|sample| sample.time).collect();
            times.sort_unstable();
            Ok(Self {
                decoder,
                prefix: setup.length_size,
                range: info.full_range.into(),
                matrix: info.matrix.into(),
                times: times.into(),
            })
        }

        fn shown(&mut self, frames: Vec<Frame>) -> Shown {
            frames
                .into_iter()
                .filter_map(|frame| {
                    let chroma = Size::new(frame.chroma_width(), frame.chroma_height());
                    let sizes = [Size::new(frame.width, frame.height), chroma, chroma];
                    let depth = frame.bit_depth;
                    let picture = Planes {
                        parts: parts(
                            [frame.y, frame.u, frame.v].map(|plane| samples(plane, depth)),
                            sizes,
                        ),
                        depth,
                        range: self.range,
                        matrix: self.matrix,
                    };
                    Some((self.times.pop_front()?, picture))
                })
                .collect()
        }
    }

    fn samples(plane: Vec<u8>, depth: u8) -> PlaneSamples {
        if depth > 8 {
            let pairs = plane.as_chunks().0.iter();
            PlaneSamples::U16(
                pairs
                    .map(|pair| U16::new(u16::from_ne_bytes(*pair)))
                    .collect(),
            )
        } else {
            PlaneSamples::U8(plane)
        }
    }

    impl Decoder for H264 {
        fn decode(&mut self, sample: &[u8], _time: i64) -> Result<Shown> {
            let mut shown = Vec::new();
            for unit in parse_avcc(sample, self.prefix) {
                let frames = self.decoder.decode_nal(&unit).map_err(damaged)?;
                shown.extend(self.shown(frames));
            }
            Ok(shown)
        }

        fn finish(&mut self) -> Shown {
            let frames = self.decoder.flush();
            self.shown(frames)
        }
    }
}
