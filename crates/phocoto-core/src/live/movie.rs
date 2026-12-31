//! Reads the tables of `QuickTime` and MP4 movies.

use std::io::{Read, Seek, SeekFrom};
use std::time::Duration;

use image::metadata::Orientation;

use crate::{Error, Result};

/// Largest description of a movie that is read.
const MAX_TABLES: u64 = 16 * 1024 * 1024;
/// Most boxes that are looked at before the description.
const MAX_BOXES: usize = 1000;
/// Most pictures or chunks of sound. A Live Photo has about a hundred.
const MAX_SAMPLES: usize = 20_000;
/// Colour description of movies that have none.
pub(super) const UNKNOWN: Colors = Colors {
    primaries: 2,
    matrix: 2,
};

/// How the pictures are compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Codec {
    Hevc,
    H264,
}

/// One compressed picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Sample {
    pub(super) offset: u64,
    pub(super) size: u32,
    /// When it is shown, in microseconds. Negative times are never shown.
    pub(super) time: i64,
}

/// The pictures, in decoding order.
#[cfg_attr(
    not(feature = "heif"),
    expect(dead_code, reason = "only the decoders look at the setup")
)]
#[derive(Debug, Clone)]
pub(super) struct Video {
    pub(super) codec: Codec,
    /// Contents of the `hvcC` or `avcC` box.
    pub(super) setup: Vec<u8>,
    pub(super) orientation: Orientation,
    pub(super) colors: Colors,
    pub(super) samples: Vec<Sample>,
    pub(super) length: Duration,
}

/// Colour description with the numbers of ITU-T H.273.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Colors {
    pub(super) primaries: u16,
    pub(super) matrix: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ByteOrder {
    Big,
    Little,
}

/// Uncompressed sound with 16 bits per sample.
#[derive(Debug, Clone)]
pub(super) struct SoundTrack {
    pub(super) rate: u32,
    pub(super) channels: u8,
    pub(super) order: ByteOrder,
    /// Position and length in bytes.
    pub(super) chunks: Vec<(u64, u64)>,
    /// When the first sample is heard, in microseconds.
    pub(super) start: i64,
}

#[derive(Debug, Clone)]
pub(super) struct Movie {
    pub(super) video: Video,
    pub(super) sound: Option<SoundTrack>,
    /// Links the movie to its photo.
    pub(super) identifier: Option<String>,
}

impl Movie {
    pub(super) fn read(source: &mut (impl Read + Seek)) -> Result<Self> {
        let tables = tables(source)?;
        Self::parse(&tables).ok_or_else(|| Error::Damaged("no playable movie".to_owned()))
    }

    fn parse(tables: &[u8]) -> Option<Self> {
        let mut header = Reader::full(child(tables, *b"mvhd")?)?;
        header.skip_times()?;
        let timescale = header.u32().filter(|scale| *scale > 0)?;
        let tracks = || {
            boxes(tables)
                .filter(|(kind, _)| kind == b"trak")
                .filter_map(|(_, track)| Track::parse(track, timescale))
        };
        Some(Self {
            video: tracks()
                .filter(|track| &track.handler == b"vide")
                .find_map(|track| track.video())?,
            sound: tracks()
                .filter(|track| &track.handler == b"soun")
                .find_map(|track| track.sound()),
            identifier: identifier(tables),
        })
    }
}

/// Finds the description of the movie, which may be behind its contents.
fn tables(source: &mut (impl Read + Seek)) -> Result<Vec<u8>> {
    let damaged = || Error::Damaged("not a movie".to_owned());
    let mut position = 0;
    for _ in 0..MAX_BOXES {
        source.seek(SeekFrom::Start(position))?;
        let mut header = [0; 8];
        source.read_exact(&mut header)?;
        let [a, b, c, d, kind @ ..] = header;
        let mut size = u64::from(u32::from_be_bytes([a, b, c, d]));
        let mut header_size = 8;
        if size == 1 {
            let mut long = [0; 8];
            source.read_exact(&mut long)?;
            size = u64::from_be_bytes(long);
            header_size = 16;
        }
        // The last box may leave its size open.
        let content = if size == 0 {
            MAX_TABLES
        } else {
            size.checked_sub(header_size).ok_or_else(damaged)?
        };
        if &kind == b"moov" {
            if content > MAX_TABLES {
                return Err(damaged());
            }
            let mut tables = Vec::new();
            source.take(content).read_to_end(&mut tables)?;
            let is_complete = u64::try_from(tables.len()) == Ok(content);
            if size != 0 && !is_complete {
                return Err(damaged());
            }
            return Ok(tables);
        }
        if size == 0 {
            break;
        }
        position = position.checked_add(size).ok_or_else(damaged)?;
    }
    Err(damaged())
}

/// Reads big-endian numbers and stops at the end instead of failing loudly.
#[derive(Debug, Clone, Copy)]
struct Reader<'a> {
    rest: &'a [u8],
    version: u8,
}

impl<'a> Reader<'a> {
    const fn new(rest: &'a [u8]) -> Self {
        Self { rest, version: 0 }
    }

    /// For boxes that start with a version and flags.
    fn full(content: &'a [u8]) -> Option<Self> {
        let (start, rest) = content.split_at_checked(4)?;
        Some(Self {
            rest,
            version: start[0],
        })
    }

    fn bytes<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (value, rest) = self.rest.split_first_chunk()?;
        self.rest = rest;
        Some(*value)
    }

    fn skip(&mut self, count: usize) -> Option<()> {
        self.rest = self.rest.get(count..)?;
        Some(())
    }

    fn u16(&mut self) -> Option<u16> {
        self.bytes().map(u16::from_be_bytes)
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes().map(u32::from_be_bytes)
    }

    fn i32(&mut self) -> Option<i32> {
        self.bytes().map(i32::from_be_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.bytes().map(u64::from_be_bytes)
    }

    fn usize(&mut self) -> Option<usize> {
        self.u32().and_then(|value| usize::try_from(value).ok())
    }

    /// A length or time, whose width depends on the version.
    fn long(&mut self) -> Option<i64> {
        if self.version == 1 {
            self.bytes().map(i64::from_be_bytes)
        } else {
            self.u32().map(i64::from)
        }
    }

    /// Skips when something was created and changed.
    fn skip_times(&mut self) -> Option<()> {
        self.skip(if self.version == 1 { 16 } else { 8 })
    }
}

/// The boxes directly inside `content`, up to the first damaged one.
fn boxes(mut content: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let mut reader = Reader::new(content);
        let raw_size = reader.u32()?;
        let kind = reader.bytes()?;
        let (header_len, size) = match raw_size {
            0 => (8, content.len()),
            1 => (16, usize::try_from(reader.u64()?).ok()?),
            other => (8, usize::try_from(other).ok()?),
        };
        if size < header_len {
            return None;
        }
        let body = content.get(header_len..size)?;
        content = &content[size..];
        Some((kind, body))
    })
}

fn child(content: &[u8], wanted: [u8; 4]) -> Option<&[u8]> {
    boxes(content).find_map(|(kind, body)| (kind == wanted).then_some(body))
}

/// Converts a time to microseconds.
fn microseconds(time: i64, timescale: u32) -> Option<i64> {
    let scaled = i128::from(time) * 1_000_000;
    i64::try_from(scaled.checked_div(i128::from(timescale))?).ok()
}

struct Track<'a> {
    handler: [u8; 4],
    /// Contents of the `tkhd` box.
    header: &'a [u8],
    /// Contents of the `stbl` box.
    samples: &'a [u8],
    timescale: u32,
    /// What is added to the times of the samples, in microseconds.
    shift: i64,
    /// Length of the visible part, in microseconds.
    length: Option<i64>,
}

impl<'a> Track<'a> {
    fn parse(track: &'a [u8], movie_timescale: u32) -> Option<Self> {
        let media = child(track, *b"mdia")?;
        let mut times = Reader::full(child(media, *b"mdhd")?)?;
        times.skip_times()?;
        let timescale = times.u32().filter(|scale| *scale > 0)?;
        let mut handler = Reader::full(child(media, *b"hdlr")?)?;
        handler.skip(4)?;
        let edit = child(track, *b"edts").and_then(|edits| child(edits, *b"elst"));
        let (shift, length) = match edit {
            Some(edits) => visible_part(edits, movie_timescale, timescale)?,
            None => (0, None),
        };
        Some(Self {
            handler: handler.bytes()?,
            header: child(track, *b"tkhd")?,
            samples: child(child(media, *b"minf")?, *b"stbl")?,
            timescale,
            shift,
            length,
        })
    }

    /// The first description of the samples.
    fn description(&self) -> Option<([u8; 4], &'a [u8])> {
        let mut table = Reader::full(child(self.samples, *b"stsd")?)?;
        table.skip(4)?;
        boxes(table.rest).next()
    }

    fn video(&self) -> Option<Video> {
        let (kind, description) = self.description()?;
        let (codec, setup) = match &kind {
            b"hvc1" | b"hev1" | b"dvh1" => (Codec::Hevc, *b"hvcC"),
            b"avc1" | b"avc3" => (Codec::H264, *b"avcC"),
            _ => return None,
        };
        let extensions = description.get(78..)?;
        let (samples, end) = self.pictures()?;
        Some(Video {
            codec,
            setup: child(extensions, setup)?.to_vec(),
            orientation: self.orientation()?,
            colors: child(extensions, *b"colr").map_or(Some(UNKNOWN), colors)?,
            samples,
            length: Duration::from_micros(u64::try_from(self.length.unwrap_or(end)).ok()?),
        })
    }

    /// How players turn the picture.
    fn orientation(&self) -> Option<Orientation> {
        let mut header = Reader::full(self.header)?;
        header.skip(if header.version == 1 { 48 } else { 36 })?;
        let (a, b) = (header.i32()?.signum(), header.i32()?.signum());
        header.skip(4)?;
        let (c, d) = (header.i32()?.signum(), header.i32()?.signum());
        Some(match (a, b, c, d) {
            (0, 1, -1, 0) => Orientation::Rotate90,
            (-1, 0, 0, -1) => Orientation::Rotate180,
            (0, -1, 1, 0) => Orientation::Rotate270,
            (-1, 0, 0, 1) => Orientation::FlipHorizontal,
            (1, 0, 0, -1) => Orientation::FlipVertical,
            (0, 1, 1, 0) => Orientation::Rotate90FlipH,
            (0, -1, -1, 0) => Orientation::Rotate270FlipH,
            _ => Orientation::NoTransforms,
        })
    }

    /// The pictures and when the last one ends, in microseconds.
    fn pictures(&self) -> Option<(Vec<Sample>, i64)> {
        let mut table = Reader::full(child(self.samples, *b"stsz")?)?;
        let same_size = table.u32()?;
        let count = table
            .usize()
            .filter(|count| (1..=MAX_SAMPLES).contains(count))?;
        let mut samples = Vec::with_capacity(count);
        for (mut offset, pictures) in self.chunks()? {
            for _ in 0..pictures {
                if samples.len() == count {
                    break;
                }
                let size = if same_size == 0 {
                    table.u32()?
                } else {
                    same_size
                };
                samples.push(Sample {
                    offset,
                    size,
                    time: 0,
                });
                offset = offset.checked_add(size.into())?;
            }
        }
        if samples.len() != count {
            return None;
        }
        let mut delays = Runs::new(child(self.samples, *b"stts"))?;
        let mut offsets = match child(self.samples, *b"ctts") {
            Some(table) => Some(Runs::new(Some(table))?),
            None => None,
        };
        let (mut decoded, mut end) = (0_i64, 0);
        for sample in &mut samples {
            let delay = i64::from(delays.next()?);
            let offset = match &mut offsets {
                Some(offsets) => i64::from(offsets.next()?.cast_signed()),
                None => 0,
            };
            let shown = decoded.checked_add(offset)?;
            sample.time = self.time(shown)?;
            end = end.max(self.time(shown.checked_add(delay)?)?);
            decoded = decoded.checked_add(delay)?;
        }
        Some((samples, end))
    }

    /// Converts a time of the samples to one of the movie, in microseconds.
    fn time(&self, time: i64) -> Option<i64> {
        microseconds(time, self.timescale)?.checked_add(self.shift)
    }

    /// Where runs of samples start in the file, and how many each one has.
    fn chunks(&self) -> Option<Vec<(u64, u32)>> {
        let mut runs = Reader::full(child(self.samples, *b"stsc")?)?;
        let count = runs.usize()?;
        let mut run = |left: &mut usize| {
            *left = left.checked_sub(1)?;
            let run = (runs.u32()?, runs.u32()?);
            runs.skip(4)?;
            Some(run)
        };
        let mut left = count;
        let (_, mut samples) = run(&mut left)?;
        let mut following = run(&mut left);

        let (table, is_long) = match child(self.samples, *b"stco") {
            Some(table) => (table, false),
            None => (child(self.samples, *b"co64")?, true),
        };
        let mut offsets = Reader::full(table)?;
        let count = offsets.u32()?;
        (1..=count)
            .take(MAX_SAMPLES)
            .map(|chunk| {
                while let Some((first, count)) = following
                    && first <= chunk
                {
                    samples = count;
                    following = run(&mut left);
                }
                let offset = if is_long {
                    offsets.u64()?
                } else {
                    offsets.u32()?.into()
                };
                Some((offset, samples))
            })
            .collect()
    }

    fn sound(&self) -> Option<SoundTrack> {
        let (kind, description) = self.description()?;
        let mut description = Reader::new(description);
        description.skip(8)?;
        let version = description.u16()?;
        description.skip(6)?;
        let (mut channels, mut bits) = (description.u16()?.into(), description.u16()?.into());
        description.skip(4)?;
        let mut rate = description.u32()? >> 16;
        let mut order = match &kind {
            b"twos" => ByteOrder::Big,
            b"sowt" | b"lpcm" => ByteOrder::Little,
            _ => return None,
        };
        if version == 2 {
            const IS_FLOAT: u32 = 1;
            const IS_BIG_ENDIAN: u32 = 2;
            const IS_SIGNED: u32 = 4;
            const IS_NON_INTERLEAVED: u32 = 0x20;
            description.skip(4)?;
            rate = crate::cast::pixels(f64::from_be_bytes(description.bytes()?));
            channels = description.u32()?;
            description.skip(4)?;
            bits = description.u32()?;
            let flags = description.u32()?;
            if flags & IS_FLOAT != 0
                || flags & IS_SIGNED == 0
                || (flags & IS_NON_INTERLEAVED != 0 && channels > 1)
            {
                return None;
            }
            order = if flags & IS_BIG_ENDIAN != 0 {
                ByteOrder::Big
            } else {
                ByteOrder::Little
            };
        }
        let is_playable =
            bits == 16 && (1..=2).contains(&channels) && (8_000..=192_000).contains(&rate);
        if !is_playable {
            return None;
        }
        let frame_bytes = u64::from(channels) * 2;
        let stsz = child(self.samples, *b"stsz").and_then(|table| {
            let mut reader = Reader::full(table)?;
            Some((reader.u32()?, reader.u32()?))
        });
        let (sample_bytes, mut remaining) = match stsz {
            Some((same_size, total)) => {
                let per_sample = if u64::from(same_size) > frame_bytes {
                    u64::from(same_size)
                } else {
                    frame_bytes
                };
                (per_sample, Some(u64::from(total)))
            }
            None => (frame_bytes, None),
        };
        let mut chunks = Vec::new();
        for (offset, samples) in self.chunks()? {
            let count = match &mut remaining {
                Some(left) => {
                    let take = u64::from(samples).min(*left);
                    *left -= take;
                    take
                }
                None => u64::from(samples),
            };
            if count == 0 {
                break;
            }
            chunks.push((offset, count.checked_mul(sample_bytes)?));
        }
        Some(SoundTrack {
            rate,
            channels: u8::try_from(channels).ok()?,
            order,
            chunks,
            start: self.shift,
        })
    }
}

/// Repeated values: how often, then what.
struct Runs<'a> {
    table: Reader<'a>,
    left: u32,
    value: u32,
}

impl<'a> Runs<'a> {
    fn new(table: Option<&'a [u8]>) -> Option<Self> {
        let mut table = Reader::full(table?)?;
        table.skip(4)?;
        Some(Self {
            table,
            left: 0,
            value: 0,
        })
    }
}

impl Iterator for Runs<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        while self.left == 0 {
            self.left = self.table.u32()?;
            self.value = self.table.u32()?;
        }
        self.left -= 1;
        Some(self.value)
    }
}

/// Which part of a track is shown: the shift of its times and its length.
fn visible_part(edits: &[u8], movie_timescale: u32, timescale: u32) -> Option<(i64, Option<i64>)> {
    let mut edits = Reader::full(edits)?;
    let count = edits.u32()?;
    let mut wait = 0_i64;
    for _ in 0..count {
        let length = microseconds(edits.long()?, movie_timescale)?;
        let start = if edits.version == 1 {
            edits.long()?
        } else {
            edits.i32()?.into()
        };
        edits.skip(4)?;
        if start < 0 {
            wait = wait.checked_add(length)?;
            continue;
        }
        let shift = wait.checked_sub(microseconds(start, timescale)?)?;
        let end = wait.checked_add(length)?;
        return Some((shift, (length > 0).then_some(end)));
    }
    Some((wait, None))
}

fn colors(description: &[u8]) -> Option<Colors> {
    let mut description = Reader::new(description);
    if !matches!(&description.bytes()?, b"nclc" | b"nclx") {
        return Some(UNKNOWN);
    }
    let primaries = description.u16()?;
    description.skip(2)?;
    Some(Colors {
        primaries,
        matrix: description.u16()?,
    })
}

fn identifier(tables: &[u8]) -> Option<String> {
    let mut metadata =
        child(tables, *b"meta").or_else(|| child(child(tables, *b"udta")?, *b"meta"))?;
    // MP4 has a version here, QuickTime does not.
    if metadata.get(4..8)? != b"hdlr" {
        metadata = &metadata[4..];
    }
    let mut keys = Reader::full(child(metadata, *b"keys")?)?;
    keys.skip(4)?;
    let index =
        boxes(keys.rest).position(|(_, name)| name == b"com.apple.quicktime.content.identifier")?;
    let number = u32::try_from(index + 1).ok()?.to_be_bytes();
    let value = child(child(child(metadata, *b"ilst")?, number)?, *b"data")?;
    Some(std::str::from_utf8(value.get(8..)?).ok()?.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const HEVC: &[u8] = include_bytes!("../../tests/data/live-hevc.mov");
    const H264: &[u8] = include_bytes!("../../tests/data/live-h264.mov");

    fn read(bytes: &[u8]) -> Movie {
        Movie::read(&mut Cursor::new(bytes)).expect("readable")
    }

    fn position(bytes: &[u8], kind: &[u8]) -> usize {
        memchr::memmem::find(bytes, kind).expect("has this box")
    }

    #[test]
    fn read_should_describe_the_pictures_of_a_phone() {
        let video = read(HEVC).video;
        assert_eq!(
            (video.codec, video.orientation, video.colors),
            (
                Codec::Hevc,
                Orientation::Rotate90,
                Colors {
                    primaries: 12,
                    matrix: 6
                }
            ),
            "stored lying down with Display P3 colours"
        );
    }

    #[test]
    fn read_should_time_pictures_that_are_stored_out_of_order() {
        for movie in [read(HEVC), read(H264)] {
            let video = movie.video;
            let mut times: Vec<i64> = video.samples.iter().map(|sample| sample.time).collect();
            let stored = times.clone();
            times.sort_unstable();
            let expected: Vec<i64> = (0..10).map(|frame| frame * 1_000_000 / 30).collect();
            assert!(
                times
                    .iter()
                    .zip(&expected)
                    .all(|(time, wanted)| time.abs_diff(*wanted) <= 1)
                    && times.len() == 10
                    && stored != times,
                "thirty pictures per second, starting at zero: {stored:?}"
            );
            let length = video.length.as_millis();
            assert!((332..=334).contains(&length), "{length} ms");
        }
    }

    #[test]
    fn read_should_find_the_link_to_the_photo() {
        for movie in [read(HEVC), read(H264)] {
            assert_eq!(
                movie.identifier.as_deref(),
                Some("11111111-2222-3333-4444-555555555555"),
                "phones and other programs store it in different places"
            );
        }
    }

    #[test]
    fn read_should_understand_both_descriptions_of_plain_sound() {
        for movie in [read(HEVC), read(H264)] {
            let sound = movie.sound.expect("has sound");
            let bytes: u64 = sound.chunks.iter().map(|(_, length)| length).sum();
            assert_eq!(
                (sound.rate, sound.channels, sound.order, sound.start, bytes),
                (44_100, 1, ByteOrder::Little, 0, 29_400),
                "a third of a second in one channel"
            );
        }
    }

    #[test]
    fn read_should_play_without_sound_it_does_not_know() {
        let mut bytes = H264.to_vec();
        let sound = position(&bytes, b"sowt");
        bytes[sound..sound + 4].copy_from_slice(b"mp4a");
        assert!(read(&bytes).sound.is_none(), "still a movie");
    }

    #[test]
    fn read_should_survive_every_damaged_byte_of_the_tables() {
        for original in [HEVC, H264] {
            let tables = position(original, b"moov");
            let mut bytes = original.to_vec();
            for index in tables..bytes.len() {
                for value in [0, 0x7f, 0xff] {
                    let before = std::mem::replace(&mut bytes[index], value);
                    let _ = Movie::read(&mut Cursor::new(&bytes));
                    bytes[index] = before;
                }
            }
            for end in (tables..original.len()).step_by(7) {
                let result = Movie::read(&mut Cursor::new(&original[..end]));
                assert!(result.is_err(), "cut off at {end}");
            }
        }
    }

    #[test]
    fn read_should_refuse_other_files() {
        for bytes in [&b""[..], b"no movie at all, only text", &[0xff; 64]] {
            assert!(
                Movie::read(&mut Cursor::new(bytes)).is_err(),
                "nothing to play"
            );
        }
    }

    #[test]
    fn boxes_should_read_extended_and_open_ended_sizes() {
        let mut data = Vec::new();
        data.extend(1_u32.to_be_bytes());
        data.extend(b"abcd");
        data.extend(20_u64.to_be_bytes());
        data.extend(b"1234");
        data.extend(0_u32.to_be_bytes());
        data.extend(b"tail");
        data.extend(b"xyz");
        let parsed: Vec<([u8; 4], &[u8])> = boxes(&data).collect();
        assert_eq!(
            parsed,
            [(*b"abcd", &b"1234"[..]), (*b"tail", &b"xyz"[..])],
            "64-bit and open-ended boxes are both decoded"
        );
    }

    #[test]
    fn sound_should_cap_samples_to_stsz_total() {
        let mut bytes = H264.to_vec();
        let sound_pos = position(&bytes, b"sowt");
        let stsz_rel = position(&bytes[sound_pos..], b"stsz");
        let stsz_pos = sound_pos + stsz_rel;
        bytes[stsz_pos + 12..stsz_pos + 16].copy_from_slice(&100_u32.to_be_bytes());
        let sound = read(&bytes).sound.expect("has sound");
        let total: u64 = sound.chunks.iter().map(|(_, length)| *length).sum();
        assert_eq!(total, 200, "100 mono 16-bit samples equals 200 bytes");
    }
}
