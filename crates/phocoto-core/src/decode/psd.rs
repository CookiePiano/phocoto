//! The flattened picture that Photoshop stores next to the layers.

use super::{Decoded, RGBA_BYTES, check_size, claim};
use crate::cast::index;
use crate::{Error, Pixels, Result, Size};

const ICC_PROFILE: u16 = 1039;
const MAX_CHANNELS: usize = 56;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Grey,
    Indexed,
    Rgb,
    Cmyk,
}

impl Mode {
    const fn channels(self) -> usize {
        match self {
            Self::Grey | Self::Indexed => 1,
            Self::Rgb => 3,
            Self::Cmyk => 4,
        }
    }
}

/// Photoshop has a second format with longer length fields for huge pictures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Normal,
    Big,
}

struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let (taken, rest) = self
            .rest
            .split_at_checked(length)
            .ok_or_else(|| Error::Damaged("the PSD file ends early".to_owned()))?;
        self.rest = rest;
        Ok(taken)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut array = [0; N];
        array.copy_from_slice(self.take(N)?);
        Ok(array)
    }

    fn short(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.array()?))
    }

    fn long(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.array()?))
    }

    /// Reads a length that has twice the bytes in the big format.
    fn length(&mut self, kind: Kind) -> Result<usize> {
        match kind {
            Kind::Normal => Ok(index(self.long()?)),
            Kind::Big => usize::try_from(u64::from_be_bytes(self.array()?))
                .map_err(|_| Error::Damaged("invalid PSD length".to_owned())),
        }
    }
}

pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
    let mut file = Reader { rest: bytes };
    file.take(4)?;
    let kind = match file.short()? {
        1 => Kind::Normal,
        2 => Kind::Big,
        _ => return Err(Error::Unsupported),
    };
    file.take(6)?;
    let channels = usize::from(file.short()?);
    if channels == 0 || channels > MAX_CHANNELS {
        return Err(Error::Damaged("invalid PSD channels".to_owned()));
    }
    let (height, width) = (file.long()?, file.long()?);
    let sample = match file.short()? {
        8 => 1,
        16 => 2,
        _ => return Err(Error::Unsupported),
    };
    let mode = match file.short()? {
        1 => Mode::Grey,
        2 => Mode::Indexed,
        3 => Mode::Rgb,
        4 => Mode::Cmyk,
        _ => return Err(Error::Unsupported),
    };
    let size = Size::new(width, height);
    check_size(size)?;

    let length = file.length(Kind::Normal)?;
    let palette = file.take(length)?;
    let length = file.length(Kind::Normal)?;
    let resources = file.take(length)?;
    let length = file.length(kind)?;
    let layers = file.take(length)?;

    let is_transparent = channels > mode.channels() && has_transparency(layers, kind);
    let used = mode.channels() + usize::from(is_transparent);
    if channels < used || (mode == Mode::Indexed && palette.len() < 768) {
        return Err(Error::Damaged("incomplete PSD colours".to_owned()));
    }
    let layout = Layout {
        size,
        channels,
        used,
        sample,
        kind,
    };
    // Every plane has a byte for each pixel, and at most five are used.
    let memory = claim(size, 5 + RGBA_BYTES)?;
    let planes = layout.planes(&mut file)?;
    let rgba = compose(&planes, mode, palette);
    let pixels =
        Pixels::new(size, rgba).ok_or_else(|| Error::Damaged("invalid PSD size".to_owned()))?;
    let mut decoded = Decoded::upright(pixels, size, memory);
    if mode != Mode::Cmyk {
        decoded.profile = profile(resources);
    }
    Ok(decoded)
}

/// A negative number of layers marks the first extra channel as transparency.
/// Otherwise it is a saved selection, which must not hide anything.
fn has_transparency(layers: &[u8], kind: Kind) -> bool {
    let mut layers = Reader { rest: layers };
    layers.length(kind).is_ok_and(|length| length >= 2)
        && layers
            .short()
            .is_ok_and(|count| count.cast_signed().is_negative())
}

fn profile(resources: &[u8]) -> Option<Vec<u8>> {
    let mut resources = Reader { rest: resources };
    while resources.take(4).ok()? == b"8BIM" {
        let id = resources.short().ok()?;
        // Names and contents are padded to an even length.
        let [name] = resources.array().ok()?;
        resources.take(usize::from(name | 1)).ok()?;
        let length = index(resources.long().ok()?);
        let content = resources.take(length).ok()?;
        if id == ICC_PROFILE {
            return Some(content.to_vec());
        }
        resources.take(length % 2).ok()?;
    }
    None
}

struct Layout {
    size: Size,
    /// Channels in the file.
    channels: usize,
    /// Channels that contribute to the picture.
    used: usize,
    /// Bytes of one value.
    sample: usize,
    kind: Kind,
}

impl Layout {
    /// Reads the channels one after another, with the leading byte of each value.
    fn planes(&self, file: &mut Reader<'_>) -> Result<Vec<Vec<u8>>> {
        let row = index(self.size.width) * self.sample;
        let rows = index(self.size.height);
        match file.short()? {
            0 => (0..self.used)
                .map(|_| {
                    let plane = file.take(row * rows)?;
                    Ok(plane.iter().step_by(self.sample).copied().collect())
                })
                .collect(),
            1 => {
                let total_rows = rows
                    .checked_mul(self.channels)
                    .ok_or_else(|| Error::Damaged("invalid PSD size".to_owned()))?;
                let entry_bytes = match self.kind {
                    Kind::Normal => 2,
                    Kind::Big => 4,
                };
                if file.rest.len() < total_rows.saturating_mul(entry_bytes) {
                    return Err(Error::Damaged("the PSD file ends early".to_owned()));
                }
                let lengths = (0..total_rows)
                    .map(|_| match self.kind {
                        Kind::Normal => file.short().map(usize::from),
                        Kind::Big => file.long().map(index),
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut unpacked = Vec::with_capacity(row);
                lengths
                    .chunks(rows.max(1))
                    .take(self.used)
                    .map(|lengths| {
                        let mut plane = Vec::with_capacity(rows * index(self.size.width));
                        for length in lengths {
                            unpack(file.take(*length)?, row, &mut unpacked)?;
                            plane.extend(unpacked.iter().step_by(self.sample));
                        }
                        Ok(plane)
                    })
                    .collect()
            }
            _ => Err(Error::Unsupported),
        }
    }
}

/// Expands one row of the `PackBits` compression.
fn unpack(mut packed: &[u8], length: usize, row: &mut Vec<u8>) -> Result<()> {
    row.clear();
    while row.len() < length {
        let Some((control, rest)) = packed.split_first() else {
            break;
        };
        packed = rest;
        match control {
            0..=127 => {
                let count = usize::from(*control) + 1;
                if count > packed.len() || row.len() + count > length {
                    return Err(Error::Damaged("invalid PSD compression".to_owned()));
                }
                let (values, rest) = packed.split_at(count);
                row.extend(values);
                packed = rest;
            }
            128 => {}
            129..=255 => {
                let Some((value, rest)) = packed.split_first() else {
                    break;
                };
                let count = 257 - usize::from(*control);
                if row.len() + count > length {
                    return Err(Error::Damaged("invalid PSD compression".to_owned()));
                }
                row.resize(row.len() + count, *value);
                packed = rest;
            }
        }
    }
    if row.len() == length {
        Ok(())
    } else {
        Err(Error::Damaged("invalid PSD compression".to_owned()))
    }
}

fn compose(planes: &[Vec<u8>], mode: Mode, palette: &[u8]) -> Vec<u8> {
    let count = planes.first().map_or(0, Vec::len);
    let alpha = planes.get(mode.channels());
    let mut rgba = Vec::with_capacity(count * 4);
    for i in 0..count {
        let value = |channel: usize| planes[channel][i];
        let color = match mode {
            Mode::Grey => [value(0); 3],
            Mode::Indexed => {
                let entry = usize::from(value(0));
                [palette[entry], palette[256 + entry], palette[512 + entry]]
            }
            Mode::Rgb => [value(0), value(1), value(2)],
            // Stored inverted, so that 255 means no ink.
            Mode::Cmyk => {
                let black = value(3);
                [0, 1, 2].map(|channel| scaled(value(channel), black))
            }
        };
        let alpha = alpha.map_or(u8::MAX, |alpha| alpha[i]);
        let [red, green, blue] = color.map(|value| without_white(value, alpha));
        rgba.extend([red, green, blue, alpha]);
    }
    rgba
}

fn scaled(value: u8, factor: u8) -> u8 {
    let product = u16::from(value) * u16::from(factor);
    u8::try_from((product + 127) / 255).unwrap_or(u8::MAX)
}

/// Photoshop blends see-through areas of the flattened picture with white.
fn without_white(value: u8, alpha: u8) -> u8 {
    if alpha == 0 || alpha == u8::MAX {
        return value;
    }
    let alpha = u32::from(alpha);
    let color = (u32::from(value) + alpha).saturating_sub(255) * 255;
    u8::try_from((color + alpha / 2) / alpha).unwrap_or(u8::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two pixels wide and two high unless a test changes it.
    struct File {
        version: u16,
        depth: u16,
        mode: u16,
        palette: Vec<u8>,
        layers: i16,
        compression: u16,
        planes: Vec<Vec<u8>>,
    }

    impl File {
        fn rgb(compression: u16) -> Self {
            Self {
                version: 1,
                depth: 8,
                mode: 3,
                palette: Vec::new(),
                layers: 1,
                compression,
                planes: vec![vec![1, 2, 3, 4], vec![9, 9, 9, 9], vec![7, 7, 8, 8]],
            }
        }

        fn bytes(&self) -> Vec<u8> {
            let wide = |value: usize| {
                let value = u32::try_from(value).expect("small").to_be_bytes();
                let mut bytes = if self.version == 2 {
                    vec![0; 4]
                } else {
                    vec![]
                };
                bytes.extend(value);
                bytes
            };
            let mut bytes = b"8BPS".to_vec();
            bytes.extend(self.version.to_be_bytes());
            bytes.extend([0; 6]);
            bytes.extend(u16::try_from(self.planes.len()).expect("few").to_be_bytes());
            bytes.extend([0, 0, 0, 2, 0, 0, 0, 2]);
            bytes.extend(self.depth.to_be_bytes());
            bytes.extend(self.mode.to_be_bytes());
            bytes.extend(
                u32::try_from(self.palette.len())
                    .expect("small")
                    .to_be_bytes(),
            );
            bytes.extend(&self.palette);
            bytes.extend(16_u32.to_be_bytes());
            bytes.extend(b"8BIM\x04\x0f\0\0\0\0\0\x03icc\0");
            let mut layers = wide(2);
            layers.extend(self.layers.to_be_bytes());
            bytes.extend(wide(layers.len()));
            bytes.extend(layers);
            bytes.extend(self.compression.to_be_bytes());
            if self.compression == 0 {
                bytes.extend(self.planes.concat());
                return bytes;
            }
            let rows: Vec<Vec<u8>> = self
                .planes
                .iter()
                .flat_map(|plane| plane.chunks(plane.len() / 2).map(pack))
                .collect();
            for row in &rows {
                if self.version == 2 {
                    bytes.extend([0, 0]);
                }
                bytes.extend(u16::try_from(row.len()).expect("small").to_be_bytes());
            }
            bytes.extend(rows.concat());
            bytes
        }

        fn open(&self) -> Vec<u8> {
            let decoded = decode(&self.bytes()).expect("decodes");
            decoded.pixels.into_rgba()
        }
    }

    /// Uses a run when all values are equal, otherwise a literal, with padding.
    fn pack(row: &[u8]) -> Vec<u8> {
        let count = u8::try_from(row.len()).expect("small");
        if row.iter().all(|value| *value == row[0]) {
            vec![128, (!count).wrapping_add(2), row[0]]
        } else {
            [&[count - 1], row].concat()
        }
    }

    const RGB: [u8; 16] = [1, 9, 7, 255, 2, 9, 7, 255, 3, 9, 8, 255, 4, 9, 8, 255];

    #[test]
    fn decode_should_read_every_storage_variant() {
        let raw = File::rgb(0);
        let packed = File::rgb(1);
        let big = File {
            version: 2,
            ..File::rgb(1)
        };
        assert_eq!(
            [raw.open(), packed.open(), big.open()],
            [RGB, RGB, RGB],
            "raw, compressed and in the big format"
        );
    }

    #[test]
    fn decode_should_keep_the_leading_byte_of_deep_colours() {
        let grey = File {
            depth: 16,
            mode: 1,
            planes: vec![vec![10, 99, 20, 99, 30, 99, 40, 99]],
            ..File::rgb(1)
        };
        assert_eq!(
            grey.open(),
            [
                10, 10, 10, 255, 20, 20, 20, 255, 30, 30, 30, 255, 40, 40, 40, 255
            ],
            "16 bits become 8"
        );
    }

    #[test]
    fn decode_should_not_mistake_a_selection_for_transparency() {
        let mut file = File::rgb(1);
        file.planes.push(vec![0, 0, 0, 0]);
        assert_eq!(file.open(), RGB, "the picture stays visible");
    }

    #[test]
    fn decode_should_remove_the_white_behind_see_through_areas() {
        let file = File {
            layers: -1,
            planes: vec![
                vec![255, 0, 127, 255],
                vec![255, 0, 127, 255],
                vec![255, 0, 127, 255],
                vec![0, 255, 128, 128],
            ],
            ..File::rgb(0)
        };
        assert_eq!(
            file.open(),
            [
                255, 255, 255, 0, 0, 0, 0, 255, 0, 0, 0, 128, 255, 255, 255, 128
            ],
            "half black on white is black again"
        );
    }

    #[test]
    fn decode_should_convert_ink_and_palette() {
        let ink = File {
            mode: 4,
            planes: vec![
                vec![0, 255, 255, 255],
                vec![255, 255, 255, 255],
                vec![255, 255, 255, 255],
                vec![255, 255, 0, 128],
            ],
            ..File::rgb(0)
        };
        let mut palette = vec![0; 768];
        [palette[5], palette[261], palette[517]] = [50, 60, 70];
        let indexed = File {
            mode: 2,
            palette,
            planes: vec![vec![5, 5, 5, 0]],
            ..File::rgb(0)
        };
        assert_eq!(
            (ink.open(), indexed.open()),
            (
                vec![
                    0, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255, 128, 128, 128, 255
                ],
                vec![
                    50, 60, 70, 255, 50, 60, 70, 255, 50, 60, 70, 255, 0, 0, 0, 255
                ]
            ),
            "cyan, paper, black and grey, then palette colours"
        );
    }

    #[test]
    fn decode_should_find_the_colour_profile() {
        let decoded = decode(&File::rgb(1).bytes()).expect("decodes");
        assert_eq!(
            decoded.profile.as_deref(),
            Some(&b"icc"[..]),
            "needed for the right colours"
        );
    }

    #[test]
    fn decode_should_report_every_truncated_file() {
        let bytes = File::rgb(1).bytes();
        let accepted: Vec<usize> = (0..bytes.len())
            .filter(|length| !matches!(decode(&bytes[..*length]), Err(Error::Damaged(_))))
            .collect();
        assert!(accepted.is_empty(), "accepted lengths {accepted:?}");
    }

    #[test]
    fn decode_should_reject_excessive_channels_without_allocating() {
        let mut bytes = b"8BPS".to_vec();
        bytes.extend(1_u16.to_be_bytes());
        bytes.extend([0; 6]);
        bytes.extend(u16::MAX.to_be_bytes());
        bytes.extend(200_000_u32.to_be_bytes());
        bytes.extend(1_u32.to_be_bytes());
        bytes.extend(8_u16.to_be_bytes());
        bytes.extend(3_u16.to_be_bytes());
        bytes.extend([0; 14]);
        bytes.extend(1_u16.to_be_bytes());
        assert!(
            matches!(decode(&bytes), Err(Error::Damaged(_))),
            "crafted channel count must fail cleanly"
        );
    }
}
