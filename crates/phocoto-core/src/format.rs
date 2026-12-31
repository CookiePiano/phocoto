//! Recognises picture files by their content.

use std::path::Path;

/// A picture format Phocoto can open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the variants are the names of the formats")]
#[non_exhaustive]
pub enum Format {
    Jpeg,
    Png,
    Gif,
    WebP,
    Tiff,
    Bmp,
    Ico,
    Tga,
    Qoi,
    Pnm,
    Dds,
    Hdr,
    Exr,
    Heif,
    Avif,
    Jxl,
    Svg,
    Psd,
    Raw,
}

/// Number of leading bytes [`Format::detect`] wants to see.
pub const HEADER_LEN: u64 = 512;

const RAW_EXTENSIONS: [&str; 17] = [
    "3fr", "arw", "cr2", "cr3", "dng", "erf", "iiq", "kdc", "mrw", "nef", "nrw", "orf", "pef",
    "raf", "rw2", "srw", "x3f",
];

const EXTENSIONS: [(&str, Format); 36] = [
    ("jpg", Format::Jpeg),
    ("jpeg", Format::Jpeg),
    ("jpe", Format::Jpeg),
    ("jfif", Format::Jpeg),
    ("png", Format::Png),
    ("apng", Format::Png),
    ("gif", Format::Gif),
    ("webp", Format::WebP),
    ("tif", Format::Tiff),
    ("tiff", Format::Tiff),
    ("bmp", Format::Bmp),
    ("dib", Format::Bmp),
    ("ico", Format::Ico),
    ("cur", Format::Ico),
    ("tga", Format::Tga),
    ("qoi", Format::Qoi),
    ("pbm", Format::Pnm),
    ("pgm", Format::Pnm),
    ("ppm", Format::Pnm),
    ("pnm", Format::Pnm),
    ("pam", Format::Pnm),
    ("dds", Format::Dds),
    ("hdr", Format::Hdr),
    ("pic", Format::Hdr),
    ("exr", Format::Exr),
    ("heic", Format::Heif),
    ("heif", Format::Heif),
    ("hif", Format::Heif),
    ("avif", Format::Avif),
    ("jxl", Format::Jxl),
    ("svg", Format::Svg),
    ("svgz", Format::Svg),
    ("psd", Format::Psd),
    ("psb", Format::Psd),
    ("tpic", Format::Tga),
    ("raw", Format::Raw),
];

impl Format {
    /// Guesses the format from the file name alone.
    #[must_use]
    pub fn from_path(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?.to_ascii_lowercase();
        if RAW_EXTENSIONS.contains(&extension.as_str()) {
            return Some(Self::Raw);
        }
        EXTENSIONS
            .iter()
            .find(|(known, _)| *known == extension)
            .map(|(_, format)| *format)
    }

    /// Recognises the format from the first bytes of a file.
    ///
    /// The name only matters for formats without a signature and for camera raw
    /// files, most of which look like ordinary TIFF files.
    #[must_use]
    pub fn detect(header: &[u8], path: &Path) -> Option<Self> {
        let named = Self::from_path(path);
        let header = &header[..header.len().min(512)];
        let found = match header {
            [0xFF, 0xD8, 0xFF, ..] => Self::Jpeg,
            [0x89, b'P', b'N', b'G', ..] => Self::Png,
            [b'G', b'I', b'F', b'8', ..] => Self::Gif,
            [
                b'R',
                b'I',
                b'F',
                b'F',
                _,
                _,
                _,
                _,
                b'W',
                b'E',
                b'B',
                b'P',
                ..,
            ] => Self::WebP,
            [b'I', b'I', b'R', b'O' | b'S', ..]
            | [b'M', b'M', b'O', b'R', ..]
            | [b'I', b'I', b'U', 0, ..]
            | [b'F', b'O', b'V', b'b', ..]
            | [0, b'M', b'R', b'M', ..] => Self::Raw,
            [b'I', b'I', 42 | 43, 0, ..] | [b'M', b'M', 0, 42 | 43, ..] => {
                if named == Some(Self::Raw) || header.get(8..10) == Some(b"CR") {
                    Self::Raw
                } else {
                    Self::Tiff
                }
            }
            [b'q', b'o', b'i', b'f', ..] => Self::Qoi,
            [b'D', b'D', b'S', b' ', ..] => Self::Dds,
            [0x76, 0x2F, 0x31, 0x01, ..] => Self::Exr,
            [b'8', b'B', b'P', b'S', ..] => Self::Psd,
            [0xFF, 0x0A, ..] | [0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', ..] => Self::Jxl,
            [_, _, _, _, b'f', b't', b'y', b'p', ..] => return iso_media(header),
            [0, 0, 1 | 2, 0, ..] if named != Some(Self::Tga) => Self::Ico,
            [b'P', b'1'..=b'7', b' ' | b'\n' | b'\r' | b'\t', ..] => Self::Pnm,
            [b'B', b'M', ..] => Self::Bmp,
            _ if header.starts_with(b"FUJIFILMCCD-RAW") => Self::Raw,
            _ if header.starts_with(b"#?RADIANCE") || header.starts_with(b"#?RGBE") => Self::Hdr,
            _ if looks_like_svg(header, named) => Self::Svg,
            _ => return named.filter(|format| matches!(format, Self::Tga | Self::Raw)),
        };
        Some(found)
    }

    /// Short name shown to the user.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Jpeg => "JPEG",
            Self::Png => "PNG",
            Self::Gif => "GIF",
            Self::WebP => "WebP",
            Self::Tiff => "TIFF",
            Self::Bmp => "BMP",
            Self::Ico => "ICO",
            Self::Tga => "TGA",
            Self::Qoi => "QOI",
            Self::Pnm => "PNM",
            Self::Dds => "DDS",
            Self::Hdr => "HDR",
            Self::Exr => "OpenEXR",
            Self::Heif => "HEIC",
            Self::Avif => "AVIF",
            Self::Jxl => "JPEG XL",
            Self::Svg => "SVG",
            Self::Psd => "Photoshop",
            Self::Raw => "RAW",
        }
    }
}

/// Distinguishes the image formats that share the ISO media container.
fn iso_media(header: &[u8]) -> Option<Format> {
    let size = u32::from_be_bytes(*header.first_chunk::<4>()?);
    let (offset, end) = match size {
        0 => (8, header.len()),
        1 => {
            let large = u64::from_be_bytes(*header.get(8..)?.first_chunk::<8>()?);
            let end = usize::try_from(large).unwrap_or(header.len());
            if end < 16 {
                return None;
            }
            (16, end.min(header.len()))
        }
        length => {
            let end = usize::try_from(length).unwrap_or(0);
            if end < 8 {
                return None;
            }
            (8, end.min(header.len()))
        }
    };
    let body = header.get(offset..end)?;
    let major = body.first_chunk::<4>()?;
    if major == b"crx " {
        return Some(Format::Raw);
    }
    let compatible = body.get(8..).unwrap_or_default().as_chunks::<4>().0;
    let has = |wanted: &[&[u8; 4]]| {
        wanted.contains(&major) || compatible.iter().any(|brand| wanted.contains(&brand))
    };
    if has(&[b"avif", b"avis"]) {
        return Some(Format::Avif);
    }
    has(&[
        b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1",
    ])
    .then_some(Format::Heif)
}

fn looks_like_svg(header: &[u8], named: Option<Format>) -> bool {
    if header.starts_with(&[0x1F, 0x8B]) {
        return named == Some(Format::Svg);
    }
    let text = header.trim_ascii_start();
    let text = text
        .strip_prefix(b"\xEF\xBB\xBF")
        .unwrap_or(text)
        .trim_ascii_start();
    memchr::memmem::find(header, b"<svg").is_some()
        || (named == Some(Format::Svg) && text.starts_with(b"<"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detect(header: &[u8], name: &str) -> Option<Format> {
        Format::detect(header, Path::new(name))
    }

    #[test]
    fn detect_should_trust_content_over_a_wrong_extension() {
        assert_eq!(
            detect(b"\x89PNG\r\n\x1a\n", "holiday.jpg"),
            Some(Format::Png),
            "a renamed file still opens"
        );
    }

    #[test]
    fn detect_should_tell_camera_raw_from_tiff() {
        let header = b"II*\0\x08\0\0\0";
        assert_eq!(
            (detect(header, "a.NEF"), detect(header, "a.tif")),
            (Some(Format::Raw), Some(Format::Tiff)),
            "both share the TIFF signature"
        );
    }

    #[test]
    fn detect_should_find_compatible_brands() {
        let mut header = b"\0\0\0\x18ftypmif1\0\0\0\0mif1avif".to_vec();
        header.extend([0; 32]);
        assert_eq!(
            detect(&header, "x"),
            Some(Format::Avif),
            "the compatible brands name the codec"
        );
    }

    #[test]
    fn detect_should_reject_a_video() {
        assert_eq!(
            detect(b"\0\0\0\x18ftypisom\0\0\0\0isommp42", "clip.heic"),
            None,
            "an MP4 file is not a photo"
        );
    }

    #[test]
    fn detect_should_reject_text_named_like_a_photo() {
        assert_eq!(detect(b"hello world", "note.png"), None, "not a picture");
    }

    #[test]
    fn detect_should_accept_svg_with_a_declaration() {
        assert_eq!(
            detect(b"<?xml version=\"1.0\"?>\n<svg xmlns=\"\">", "logo.svg"),
            Some(Format::Svg),
            "declarations may precede the root element"
        );
    }

    #[test]
    fn from_path_should_ignore_case() {
        assert_eq!(
            Format::from_path(Path::new("IMG_0001.HEIC")),
            Some(Format::Heif),
            "phones write upper case extensions"
        );
    }
}
