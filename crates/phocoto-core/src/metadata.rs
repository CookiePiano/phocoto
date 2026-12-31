//! Camera information stored inside photos.

use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Seek};
use std::path::Path;

use exif::{Exif, In, Reader, Tag, Value};
use image::metadata::Orientation;

use crate::Result;

/// Details about how and when a photo was taken. Missing values are `None`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PhotoInfo {
    /// Manufacturer and model of the camera.
    pub camera: Option<String>,
    /// Lens model.
    pub lens: Option<String>,
    /// Date and time as `YYYY-MM-DD hh:mm`.
    pub taken: Option<String>,
    /// Exposure time such as `1/250 s`.
    pub exposure: Option<String>,
    /// Aperture such as `f/2.8`.
    pub aperture: Option<String>,
    /// Sensor sensitivity.
    pub iso: Option<String>,
    /// Focal length such as `35 mm`.
    pub focal_length: Option<String>,
}

/// Reads the camera information of a photo. Photos without any yield defaults.
///
/// # Errors
///
/// Fails only when the file is unreadable.
pub fn read(path: &Path) -> Result<PhotoInfo> {
    let mut reader = BufReader::new(File::open(path)?);
    Ok(parse_reader(&mut reader).map_or_else(PhotoInfo::default, |exif| describe(&exif)))
}

/// Orientation recorded in any container `kamadak-exif` understands.
pub(crate) fn orientation(bytes: &[u8]) -> Orientation {
    parse(bytes)
        .and_then(|exif| {
            exif.get_field(Tag::Orientation, In::PRIMARY)?
                .value
                .get_uint(0)
        })
        .and_then(|value| u8::try_from(value).ok())
        .and_then(Orientation::from_exif)
        .unwrap_or(Orientation::NoTransforms)
}

/// The unparsed camera information from already-loaded photo bytes.
pub(crate) fn raw_exif_from_bytes(bytes: &[u8]) -> Option<Vec<u8>> {
    let exif = parse(bytes)?;
    Some(exif.buf().to_vec())
}

/// What links a photo of an iPhone to the movie of its Live Photo.
pub(crate) fn live_identifier(path: &Path) -> Option<String> {
    const CONTENT_IDENTIFIER: u16 = 0x11;
    let mut reader = BufReader::new(File::open(path).ok()?);
    let exif = parse_reader(&mut reader)?;
    let Value::Undefined(note, _) = &exif.get_field(Tag::MakerNote, In::PRIMARY)?.value else {
        return None;
    };
    // Apple stores a list of twelve byte entries like in EXIF itself.
    let header = note.strip_prefix(b"Apple iOS\0")?;
    let little_endian = header.get(2..4) == Some(b"II");
    let read_u16 = |bytes: [u8; 2]| {
        if little_endian {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        }
    };
    let read_u32 = |bytes: [u8; 4]| {
        if little_endian {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        }
    };
    let list = header.get(4..)?;
    let (count, entries) = list.split_first_chunk::<2>()?;
    let entries = entries.as_chunks::<12>().0;
    let entry = entries
        .iter()
        .take(usize::from(read_u16(*count)))
        .find(|entry| read_u16([entry[0], entry[1]]) == CONTENT_IDENTIFIER)?;
    let length = usize::try_from(read_u32([entry[4], entry[5], entry[6], entry[7]])).ok()?;
    let text = if length <= 4 {
        entry.get(8..8 + length)?
    } else {
        let start = usize::try_from(read_u32([entry[8], entry[9], entry[10], entry[11]])).ok()?;
        note.get(start..)?.get(..length)?
    };
    let text = std::str::from_utf8(text).ok()?;
    Some(text.trim_end_matches('\0').to_owned())
}

fn parse(bytes: &[u8]) -> Option<Exif> {
    parse_reader(&mut Cursor::new(bytes))
}

fn parse_reader(reader: &mut (impl BufRead + Seek)) -> Option<Exif> {
    let mut exif = Reader::new();
    exif.continue_on_error(true);
    match exif.read_from_container(reader) {
        Ok(exif) => Some(exif),
        Err(error) => error.distill_partial_result(|_| {}).ok(),
    }
}

fn describe(exif: &Exif) -> PhotoInfo {
    let text = |tag| {
        let field = exif.get_field(tag, In::PRIMARY)?;
        let Value::Ascii(parts) = &field.value else {
            return None;
        };
        let joined = String::from_utf8_lossy(parts.first()?).trim().to_owned();
        (!joined.is_empty()).then_some(joined)
    };
    let display = |tag| {
        let field = exif.get_field(tag, In::PRIMARY)?;
        Some(field.display_value().with_unit(exif).to_string())
    };
    PhotoInfo {
        camera: join_camera(text(Tag::Make), text(Tag::Model)),
        lens: text(Tag::LensModel),
        taken: text(Tag::DateTimeOriginal)
            .or_else(|| text(Tag::DateTime))
            .and_then(|raw| date(&raw)),
        exposure: display(Tag::ExposureTime),
        aperture: display(Tag::FNumber),
        iso: display(Tag::PhotographicSensitivity),
        focal_length: display(Tag::FocalLength),
    }
}

/// Avoids names like "Canon Canon EOS R5".
fn join_camera(make: Option<String>, model: Option<String>) -> Option<String> {
    match (make, model) {
        (Some(make), Some(model)) => {
            let brand = make.split_whitespace().next().unwrap_or_default();
            if model.to_lowercase().starts_with(&brand.to_lowercase()) {
                Some(model)
            } else {
                Some(format!("{make} {model}"))
            }
        }
        (make, model) => model.or(make),
    }
}

/// Turns `2026:12:30 09:41:07` into `2026-12-30 09:41`.
fn date(raw: &str) -> Option<String> {
    let (day, time) = raw.split_once(' ')?;
    let time = time.get(..5)?;
    if day.starts_with("0000") || day.len() != 10 {
        return None;
    }
    Some(format!("{} {time}", day.replace(':', "-")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(value: &str) -> String {
        value.to_owned()
    }

    #[test]
    fn join_camera_should_not_repeat_the_brand() {
        assert_eq!(
            join_camera(Some(text("NIKON CORPORATION")), Some(text("NIKON Z 6"))),
            Some(text("NIKON Z 6")),
            "the model already names the brand"
        );
    }

    #[test]
    fn join_camera_should_combine_different_names() {
        assert_eq!(
            join_camera(Some(text("Apple")), Some(text("iPhone 17"))),
            Some(text("Apple iPhone 17")),
            "both parts are useful"
        );
    }

    #[test]
    fn date_should_be_readable() {
        assert_eq!(
            date("2026:12:30 09:41:07"),
            Some(text("2026-12-30 09:41")),
            "separators are normalised and seconds dropped"
        );
    }

    #[test]
    fn date_should_ignore_cameras_without_a_clock() {
        assert_eq!(date("0000:00:00 00:00:00"), None, "not a real date");
    }

    #[test]
    fn orientation_should_default_when_missing() {
        assert_eq!(
            orientation(b"no exif here"),
            Orientation::NoTransforms,
            "nothing to apply"
        );
    }
}
