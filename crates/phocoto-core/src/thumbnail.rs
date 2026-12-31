//! Small previews, shared with other desktop applications.
//!
//! On Linux this follows the freedesktop.org thumbnail specification, so photos
//! already seen by the file manager appear without decoding them again.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use md5::{Digest, Md5};

use crate::{Cancel, Error, Patience, Pixels, Result, Size, decode, platform};

/// Edge length classes defined by the specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Class {
    /// Up to 256 pixels.
    Large,
    /// Up to 512 pixels.
    ExtraLarge,
}

impl Class {
    /// Smallest class that is sharp enough for `edge` physical pixels.
    #[must_use]
    pub const fn for_edge(edge: u32) -> Self {
        if edge <= 256 {
            Self::Large
        } else {
            Self::ExtraLarge
        }
    }

    /// Longest edge of a thumbnail of this class.
    #[must_use]
    pub const fn edge(self) -> u32 {
        match self {
            Self::Large => 256,
            Self::ExtraLarge => 512,
        }
    }

    const fn folder(self) -> &'static str {
        match self {
            Self::Large => "large",
            Self::ExtraLarge => "x-large",
        }
    }
}

/// Loads the thumbnail of a photo, creating and storing it when necessary.
///
/// # Errors
///
/// Fails when the photo cannot be decoded. A failing cache is ignored.
pub fn load(path: &Path, class: Class, patience: Patience, cancel: &Cancel) -> Result<Pixels> {
    let cache = platform::thumbnail_folder();
    load_from(cache.as_deref(), path, class, patience, cancel)
}

fn load_from(
    cache: Option<&Path>,
    path: &Path,
    class: Class,
    patience: Patience,
    cancel: &Cancel,
) -> Result<Pixels> {
    cancel.check()?;
    let stored = cache.and_then(|cache| Stored::new(cache, path, class));
    if let Some(pixels) = stored.as_ref().and_then(Stored::read) {
        return Ok(pixels);
    }
    let bounds = Size::new(class.edge(), class.edge());
    let photo = decode::decode_with(path, Some(bounds), patience, cancel)?;
    let is_reduced = photo.is_reduced();
    let pixels = photo.pixels.fitted(bounds)?;
    cancel.check()?;
    if let Some(stored) = stored.filter(|_| is_reduced) {
        // A read-only or full disk must not prevent browsing.
        let _ = stored.write(&pixels);
    }
    Ok(pixels)
}

/// Location and identity of a cached thumbnail.
struct Stored {
    file: PathBuf,
    uri: String,
    modified: String,
}

impl Stored {
    fn new(cache: &Path, path: &Path, class: Class) -> Option<Self> {
        let path = std::fs::canonicalize(path).ok()?;
        let cache_root = std::fs::canonicalize(cache).unwrap_or_else(|_| cache.to_path_buf());
        if path.starts_with(&cache_root) {
            return None;
        }
        let modified = std::fs::metadata(&path)
            .ok()?
            .modified()
            .ok()?
            .duration_since(UNIX_EPOCH)
            .ok()?
            .as_secs()
            .to_string();
        let uri = file_uri(&path)?;
        let name = Md5::digest(uri.as_bytes())
            .iter()
            .fold(String::new(), |mut name, byte| {
                let _ = write!(name, "{byte:02x}");
                name
            });
        Some(Self {
            file: cache.join(class.folder()).join(format!("{name}.png")),
            uri,
            modified,
        })
    }

    /// Returns the cached picture when it still belongs to the current file.
    fn read(&self) -> Option<Pixels> {
        let mut decoder = png::Decoder::new(BufReader::new(File::open(&self.file).ok()?));
        decoder.set_transformations(png::Transformations::normalize_to_color8());
        let mut reader = decoder.read_info().ok()?;
        let info = reader.info();
        let size = Size::new(info.width, info.height);
        let text_chunk = |keyword: &str| {
            info.uncompressed_latin1_text
                .iter()
                .find(|text| text.keyword == keyword)
                .map(|text| text.text.clone())
                .or_else(|| {
                    info.compressed_latin1_text
                        .iter()
                        .find(|text| text.keyword == keyword)
                        .and_then(|text| text.get_text().ok())
                })
                .or_else(|| {
                    info.utf8_text
                        .iter()
                        .find(|text| text.keyword == keyword)
                        .and_then(|text| text.get_text().ok())
                })
        };
        let current = text_chunk("Thumb::MTime").as_deref() == Some(self.modified.as_str());
        let matches_uri = text_chunk("Thumb::URI").is_none_or(|uri| uri == self.uri);
        if !current || !matches_uri || size.width > 1024 || size.height > 1024 {
            return None;
        }
        let mut data = vec![0; reader.output_buffer_size()?];
        let frame = reader.next_frame(&mut data).ok()?;
        data.truncate(frame.buffer_size());
        let rgba = match frame.color_type {
            png::ColorType::Rgba => data,
            png::ColorType::Rgb => data
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|[red, green, blue]| [*red, *green, *blue, 255])
                .collect(),
            png::ColorType::Grayscale => data
                .iter()
                .flat_map(|grey| [*grey, *grey, *grey, 255])
                .collect(),
            png::ColorType::GrayscaleAlpha => data
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|[grey, alpha]| [*grey, *grey, *grey, *alpha])
                .collect(),
            png::ColorType::Indexed => return None,
        };
        Pixels::new(size, rgba)
    }

    fn write(&self, pixels: &Pixels) -> Result<()> {
        let Some(folder) = self.file.parent() else {
            return Ok(());
        };
        create_private_folder(folder)?;
        let mut temporary = tempfile::Builder::new()
            .prefix(".phocoto-thumb-")
            .suffix(".png")
            .tempfile_in(folder)?;
        self.encode(temporary.as_file_mut(), pixels)?;
        temporary
            .persist(&self.file)
            .map_err(|error| Error::Io(error.error))?;
        Ok(())
    }

    fn encode(&self, output: &mut File, pixels: &Pixels) -> Result<()> {
        let failed = |error: png::EncodingError| std::io::Error::other(error);
        let size = pixels.size();
        let mut encoder = png::Encoder::new(BufWriter::new(output), size.width, size.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        for (key, value) in [
            ("Thumb::URI", &self.uri),
            ("Thumb::MTime", &self.modified),
            ("Software", &"Phocoto".to_owned()),
        ] {
            encoder
                .add_text_chunk(key.to_owned(), value.clone())
                .map_err(failed)?;
        }
        let mut writer = encoder.write_header().map_err(failed)?;
        writer.write_image_data(pixels.rgba()).map_err(failed)?;
        writer.finish().map_err(failed)?;
        Ok(())
    }
}

/// Thumbnails can reveal private photos, so only the owner may read them.
fn create_private_folder(folder: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(folder)
}

/// Encodes a path exactly like `GLib`, because the hash of the text is the key.
fn file_uri(path: &Path) -> Option<String> {
    #[cfg(unix)]
    let bytes = std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str());
    #[cfg(not(unix))]
    let bytes = path.to_str()?.as_bytes();

    let mut uri = String::from("file://");
    for byte in bytes {
        if byte.is_ascii_alphanumeric() || b"-._~!$&'()*+,;=:@/".contains(byte) {
            uri.push(char::from(*byte));
        } else {
            write!(uri, "%{byte:02X}").ok()?;
        }
    }
    Some(uri)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn photo(folder: &Path) -> PathBuf {
        let path = folder.join("사진 1.png");
        image::RgbaImage::from_pixel(600, 300, image::Rgba([10, 200, 30, 255]))
            .save(&path)
            .expect("writable");
        path
    }

    #[test]
    fn file_uri_should_match_glib() {
        assert_eq!(
            file_uri(Path::new("/home/a b/사(1).jpg")).as_deref(),
            Some("file:///home/a%20b/%EC%82%AC(1).jpg"),
            "same escaping as g_filename_to_uri"
        );
    }

    #[test]
    fn load_should_store_a_reusable_thumbnail() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let cache = folder.path().join("cache");
        let path = photo(folder.path());
        let first = load_from(
            Some(&cache),
            &path,
            Class::Large,
            Patience::Wait,
            &Cancel::default(),
        )
        .expect("ok");
        let stored = Stored::new(&cache, &path, Class::Large).expect("identified");
        assert_eq!(
            (first.size(), stored.read()),
            (Size::new(256, 128), Some(first)),
            "the cache returns the same pixels"
        );
    }

    #[test]
    fn load_should_not_store_photos_that_are_small_themselves() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let cache = folder.path().join("cache");
        let path = photo(folder.path());
        load_from(
            Some(&cache),
            &path,
            Class::ExtraLarge,
            Patience::Wait,
            &Cancel::default(),
        )
        .expect("ok");
        image::RgbaImage::new(90, 60).save(&path).expect("writable");
        load_from(
            Some(&cache),
            &path,
            Class::Large,
            Patience::Wait,
            &Cancel::default(),
        )
        .expect("ok");
        let count = |class: Class| {
            std::fs::read_dir(cache.join(class.folder())).map_or(0, std::iter::Iterator::count)
        };
        assert_eq!(
            (count(Class::ExtraLarge), count(Class::Large)),
            (1, 0),
            "reading the photo is as fast as reading the cache"
        );
    }

    #[test]
    fn load_should_ignore_a_thumbnail_of_an_older_version() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let cache = folder.path().join("cache");
        let path = photo(folder.path());
        load_from(
            Some(&cache),
            &path,
            Class::Large,
            Patience::Wait,
            &Cancel::default(),
        )
        .expect("ok");
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
        File::options()
            .write(true)
            .open(&path)
            .and_then(|file| file.set_modified(later))
            .expect("writable");
        let stored = Stored::new(&cache, &path, Class::Large).expect("identified");
        assert_eq!(stored.read(), None, "the photo changed since");
    }

    #[test]
    fn load_should_work_without_a_writable_cache() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let path = photo(folder.path());
        let cache = path.join("not a folder");
        assert!(
            load_from(
                Some(&cache),
                &path,
                Class::Large,
                Patience::Wait,
                &Cancel::default()
            )
            .is_ok(),
            "browsing goes on"
        );
    }

    #[test]
    fn load_should_accept_grayscale_alpha_cached_thumbnails() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let cache = folder.path().join("cache");
        let path = photo(folder.path());
        let stored = Stored::new(&cache, &path, Class::Large).expect("identified");
        std::fs::create_dir_all(stored.file.parent().expect("parent")).expect("dir");
        let file = File::create(&stored.file).expect("writable");
        let mut encoder = png::Encoder::new(BufWriter::new(file), 2, 1);
        encoder.set_color(png::ColorType::GrayscaleAlpha);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .add_ztxt_chunk("Thumb::MTime".to_owned(), stored.modified.clone())
            .expect("ztxt");
        let mut writer = encoder.write_header().expect("header");
        writer
            .write_image_data(&[40, 200, 180, 50])
            .expect("image data");
        writer.finish().expect("finish");

        let cached = stored.read().expect("reads grayscale-alpha thumbnail");
        assert_eq!(
            (cached.pixel(0, 0), cached.pixel(1, 0)),
            (Some([40, 40, 40, 200]), Some([180, 180, 180, 50])),
            "expands grayscale-alpha to RGBA and reads zTXt Thumb::MTime"
        );
    }
}
