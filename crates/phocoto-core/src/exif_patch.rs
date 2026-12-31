//! Small in-place changes to raw EXIF data.

use image::metadata::Orientation;

const ORIENTATION: u16 = 0x0112;
const THUMBNAIL_OFFSET: u16 = 0x0201;
const THUMBNAIL_LENGTH: u16 = 0x0202;
const ENTRY_LEN: usize = 12;

/// A minimal block that only contains the orientation.
pub(crate) fn with_orientation(orientation: Orientation) -> Vec<u8> {
    let mut data = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
    data.extend([orientation.to_exif(), 0, 0, 0, 0, 0, 0, 0]);
    data
}

/// Overwrites the orientation. Returns `None` when the data has no such entry.
pub(crate) fn set_orientation(data: &mut [u8], orientation: Orientation) -> Option<()> {
    let tiff = Tiff::new(data)?;
    let entry = tiff.entry(data, tiff.first_directory(data)?, ORIENTATION)?;
    let kind = tiff.short(data, entry + 2)?;
    let count = tiff.long(data, entry + 4)?;
    if !matches!((kind, count), (3 | 4, 1)) {
        return None;
    }
    let value = u16::from(orientation.to_exif());
    let mut encoded = [0_u8; 10];
    if tiff.little_endian {
        encoded[0..2].copy_from_slice(&3_u16.to_le_bytes());
        encoded[2..6].copy_from_slice(&1_u32.to_le_bytes());
        encoded[6..8].copy_from_slice(&value.to_le_bytes());
    } else {
        encoded[0..2].copy_from_slice(&3_u16.to_be_bytes());
        encoded[2..6].copy_from_slice(&1_u32.to_be_bytes());
        encoded[6..8].copy_from_slice(&value.to_be_bytes());
    }
    data.get_mut(entry + 2..entry + 12)?
        .copy_from_slice(&encoded);
    Some(())
}

/// Erases the embedded preview, which would still show the unedited photo.
pub(crate) fn erase_thumbnail(data: &mut [u8]) {
    let Some((link, preview)) = locate_thumbnail(data) else {
        return;
    };
    if let Some(preview) = preview.and_then(|range| data.get_mut(range)) {
        preview.fill(0);
    }
    if let Some(link) = data.get_mut(link..link + 4) {
        link.fill(0);
    }
}

fn locate_thumbnail(data: &[u8]) -> Option<(usize, Option<std::ops::Range<usize>>)> {
    let tiff = Tiff::new(data)?;
    let first = tiff.first_directory(data)?;
    let first_count = usize::from(tiff.short(data, first)?);
    let link = first
        .checked_add(2)?
        .checked_add(first_count.checked_mul(ENTRY_LEN)?)?;
    let first_end = link.checked_add(4)?;
    let second = tiff.long(data, link)?;
    if second == 0 {
        return None;
    }
    let value = |tag| {
        let entry = tiff.entry(data, second, tag)?;
        tiff.uint_value(data, entry)
    };
    let preview = value(THUMBNAIL_OFFSET)
        .zip(value(THUMBNAIL_LENGTH))
        .and_then(|(start, length)| {
            let end = start.checked_add(length)?;
            let overlaps_ifd0 = start < first_end && end > first;
            (start >= 8 && !overlaps_ifd0).then_some(start..end)
        });
    Some((link, preview))
}

struct Tiff {
    little_endian: bool,
}

impl Tiff {
    fn new(data: &[u8]) -> Option<Self> {
        let little_endian = match data.get(..4)? {
            b"II*\0" => true,
            b"MM\0*" => false,
            _ => return None,
        };
        Some(Self { little_endian })
    }

    fn first_directory(&self, data: &[u8]) -> Option<usize> {
        self.long(data, 4)
    }

    fn short(&self, data: &[u8], offset: usize) -> Option<u16> {
        let bytes = *data.get(offset..)?.first_chunk()?;
        Some(if self.little_endian {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    }

    fn long(&self, data: &[u8], offset: usize) -> Option<usize> {
        let bytes = *data.get(offset..)?.first_chunk()?;
        let value = if self.little_endian {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        };
        usize::try_from(value).ok()
    }

    fn uint_value(&self, data: &[u8], entry: usize) -> Option<usize> {
        let kind = self.short(data, entry.checked_add(2)?)?;
        if self.long(data, entry.checked_add(4)?)? != 1 {
            return None;
        }
        match kind {
            3 => self.short(data, entry.checked_add(8)?).map(usize::from),
            4 => self.long(data, entry.checked_add(8)?),
            _ => None,
        }
    }

    /// Position of the entry with the given tag.
    fn entry(&self, data: &[u8], directory: usize, tag: u16) -> Option<usize> {
        let count = usize::from(self.short(data, directory)?);
        let entries_start = directory.checked_add(2)?;
        (0..count)
            .filter_map(|number| entries_start.checked_add(number.checked_mul(ENTRY_LEN)?))
            .find(|entry| self.short(data, *entry) == Some(tag))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_orientation_should_be_readable() {
        let data = with_orientation(Orientation::Rotate270);
        assert_eq!(
            Orientation::from_exif_chunk(&data),
            Some(Orientation::Rotate270),
            "other software understands the block"
        );
    }

    #[test]
    fn set_orientation_should_replace_the_value() {
        let mut data = with_orientation(Orientation::Rotate90);
        set_orientation(&mut data, Orientation::Rotate180).expect("has an entry");
        assert_eq!(
            Orientation::from_exif_chunk(&data),
            Some(Orientation::Rotate180),
            "changed in place"
        );
    }

    #[test]
    fn erase_thumbnail_should_remove_the_old_picture() {
        let mut data = b"II*\0\x08\0\0\0\0\0\x0E\0\0\0".to_vec();
        data.extend(b"\x02\0");
        data.extend(b"\x01\x02\x04\0\x01\0\0\0\x2C\0\0\0");
        data.extend(b"\x02\x02\x04\0\x01\0\0\0\x06\0\0\0");
        data.extend(b"\0\0\0\0");
        assert_eq!(data.len(), 44, "the picture starts right after");
        data.extend(b"SECRET");
        erase_thumbnail(&mut data);
        assert!(
            !data.windows(6).any(|part| part == b"SECRET") && data[10..14] == [0; 4],
            "neither the picture nor the link to it remains"
        );
    }

    #[test]
    fn broken_data_should_be_ignored() {
        let mut data = b"II*\0\xFF\xFF\xFF\xFF".to_vec();
        erase_thumbnail(&mut data);
        assert_eq!(
            set_orientation(&mut data, Orientation::Rotate90),
            None,
            "offsets outside the data are safe"
        );
    }

    #[test]
    fn set_orientation_should_normalize_big_endian_long_entries() {
        let mut data = b"MM\0*\0\0\0\x08".to_vec();
        data.extend(b"\0\x01");
        data.extend(b"\x01\x12\0\x04\0\0\0\x01\0\0\0\x06");
        data.extend(b"\0\0\0\0");
        set_orientation(&mut data, Orientation::NoTransforms).expect("has an entry");
        assert_eq!(
            Orientation::from_exif_chunk(&data),
            Some(Orientation::NoTransforms),
            "big-endian LONG orientation is rewritten as valid SHORT"
        );
    }

    #[test]
    fn erase_thumbnail_should_ignore_corrupt_offset_overlapping_header() {
        let mut data = b"II*\0\x08\0\0\0\0\0\x0E\0\0\0".to_vec();
        data.extend(b"\x02\0");
        data.extend(b"\x01\x02\x04\0\x01\0\0\0\0\0\0\0");
        data.extend(b"\x02\x02\x04\0\x01\0\0\0\x06\0\0\0");
        data.extend(b"\0\0\0\0");
        erase_thumbnail(&mut data);
        assert_eq!(
            &data[..8],
            b"II*\0\x08\0\0\0",
            "TIFF header is preserved when thumbnail offset is corrupt"
        );
    }
}
