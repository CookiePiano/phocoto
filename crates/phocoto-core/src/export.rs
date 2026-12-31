//! Saves edited photos without ever damaging the original.

use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::webp::WebPEncoder;
use image::metadata::Orientation;
use image::{ExtendedColorType, ImageEncoder};
use img_parts::ImageEXIF;

use crate::edit::{Background, Edit};
use crate::format::Format;
use crate::{
    Cancel, Error, Mask, Pixels, Result, Size, cut_out, decode, exif_patch, metadata, platform,
    render,
};

/// Largest metadata block that fits into every file format.
const MAX_EXIF: usize = 65_000;

/// File format of a saved photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(clippy::exhaustive_enums, reason = "the app lists every choice")]
pub enum Output {
    /// Small files for photos, without transparency.
    Jpeg,
    /// Lossless and understood everywhere.
    Png,
    /// Lossless and smaller than PNG.
    WebP,
}

impl Output {
    /// The usual file name extension.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Jpeg => "jpg",
            Self::Png => "png",
            Self::WebP => "webp",
        }
    }

    /// Whether transparent parts survive saving.
    #[must_use]
    pub const fn supports_transparency(self) -> bool {
        !matches!(self, Self::Jpeg)
    }

    /// The output that writes the same format, if there is one.
    #[must_use]
    pub const fn same_as(format: Format) -> Option<Self> {
        match format {
            Format::Jpeg => Some(Self::Jpeg),
            Format::Png => Some(Self::Png),
            Format::WebP => Some(Self::WebP),
            _ => None,
        }
    }
}

/// Where a photo is saved.
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(clippy::exhaustive_enums, reason = "the app lists every choice")]
pub enum Target {
    /// A new file next to the original. The label is added to its name.
    Copy {
        /// Format of the new file.
        output: Output,
        /// Text that marks the file as edited.
        label: String,
    },
    /// The original file. The unedited version is moved to the trash.
    Replace,
}

/// Everything needed to save a photo.
#[derive(Debug, Clone)]
pub struct Job {
    /// The original file.
    pub source: PathBuf,
    /// The changes to apply.
    pub edit: Edit,
    /// The subject, required when the background is replaced.
    pub mask: Option<std::sync::Arc<Mask>>,
    /// Space that a drawing fills. Drawings have no resolution of their own, so
    /// `None` uses the size they suggest. Photos always keep their resolution.
    pub drawing_size: Option<Size>,
    /// Quality of JPEG files from 1 to 100.
    pub quality: u8,
    /// Where to save.
    pub target: Target,
}

/// Decodes the original, applies the edit and writes the result.
///
/// The file is written under a temporary name first, so an interruption never
/// leaves a broken photo behind.
///
/// # Errors
///
/// Fails when the original is unreadable, the disk is full or read-only, or the
/// format of the original cannot be written. The original then stays unchanged.
pub fn save(job: &Job, cancel: &Cancel) -> Result<PathBuf> {
    save_with(job, cancel, platform::move_to_trash)
}

fn save_with(job: &Job, cancel: &Cancel, trash: impl Fn(&Path) -> Result<()>) -> Result<PathBuf> {
    cancel.check()?;
    let source_bytes = std::fs::read(&job.source)?;
    cancel.check()?;
    let format = Format::detect(&source_bytes, &job.source).ok_or(Error::Unsupported)?;
    let folder = job
        .source
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut file = tempfile::Builder::new()
        .prefix(".phocoto-")
        .tempfile_in(folder)?;
    match &job.target {
        Target::Copy { output, label } => {
            write_edited(
                job,
                &source_bytes,
                format,
                *output,
                file.as_file_mut(),
                cancel,
            )?;
            finish_file(&file, &job.source)?;
            persist_copy(file, &job.source, label, output.extension())
        }
        Target::Replace => {
            let turned = (format == Format::Jpeg && job.edit.only_turns())
                .then(|| turn_losslessly(&source_bytes, job.edit))
                .transpose()?
                .flatten();
            if let Some(bytes) = turned {
                file.write_all(&bytes)?;
            } else {
                let output = Output::same_as(format).ok_or(Error::Unsupported)?;
                write_edited(
                    job,
                    &source_bytes,
                    format,
                    output,
                    file.as_file_mut(),
                    cancel,
                )?;
            }
            finish_file(&file, &job.source)?;
            cancel.check()?;
            trash(&job.source)?;
            file.persist(&job.source).map_err(|error| error.error)?;
            Ok(job.source.clone())
        }
    }
}

/// Makes sure the data is on disk and as accessible as the original.
fn finish_file(file: &tempfile::NamedTempFile, source: &Path) -> Result<()> {
    file.as_file()
        .set_permissions(std::fs::metadata(source)?.permissions())?;
    file.as_file().sync_all()?;
    Ok(())
}

/// Gives the copy the first free name.
fn persist_copy(
    mut file: tempfile::NamedTempFile,
    source: &Path,
    label: &str,
    extension: &str,
) -> Result<PathBuf> {
    let stem = source.file_stem().unwrap_or_default().to_string_lossy();
    let mut number = 1_u32;
    loop {
        let name = if number == 1 {
            format!("{stem} ({label}).{extension}")
        } else {
            format!("{stem} ({label} {number}).{extension}")
        };
        let path = source.with_file_name(name);
        match file.persist_noclobber(&path) {
            Ok(_) => return Ok(path),
            Err(failure) if failure.error.kind() == std::io::ErrorKind::AlreadyExists => {
                file = failure.file;
                number += 1;
            }
            Err(failure) => return Err(failure.error.into()),
        }
    }
}

fn write_edited(
    job: &Job,
    source_bytes: &[u8],
    format: Format,
    output: Output,
    file: &mut File,
    cancel: &Cancel,
) -> Result<()> {
    let bounds = match job.drawing_size {
        Some(size) if format == Format::Svg => Some(size),
        _ => None,
    };
    let mut picture = decode::decode_from_bytes(source_bytes, format, bounds, cancel)?.pixels;
    if job.edit.background != Background::Original {
        let mask = job
            .mask
            .as_ref()
            .ok_or_else(|| Error::Background("missing subject mask".to_owned()))?;
        picture = cut_out(picture, mask)?;
        cancel.check()?;
    }
    let mut edit = job.edit;
    let transparent = edit.can_be_transparent(&picture);
    if transparent && !output.supports_transparency() {
        edit.background = Background::Color([255; 3]);
    }
    let picture = render(picture, edit, cancel)?;
    // `kamadak-exif` returns the entire file buffer for TIFF containers.
    let exif = (format != Format::Tiff)
        .then(|| metadata::raw_exif_from_bytes(source_bytes))
        .flatten()
        .map(|mut exif| {
            let _ = exif_patch::set_orientation(&mut exif, Orientation::NoTransforms);
            let _ = Orientation::remove_from_exif_chunk(&mut exif);
            exif_patch::erase_thumbnail(&mut exif);
            exif
        });
    encode(
        picture,
        output,
        job.quality,
        exif.filter(|exif| exif.len() <= MAX_EXIF),
        file,
    )
}

fn encode(
    picture: Pixels,
    output: Output,
    quality: u8,
    exif: Option<Vec<u8>>,
    file: &mut File,
) -> Result<()> {
    let mut writer = BufWriter::new(file);
    let size = picture.size();
    let opaque = picture.is_opaque();
    let colors = if opaque || output == Output::Jpeg {
        ExtendedColorType::Rgb8
    } else {
        ExtendedColorType::Rgba8
    };
    let bytes = if colors == ExtendedColorType::Rgb8 {
        without_alpha_in_place(picture.into_rgba())
    } else {
        picture.into_rgba()
    };
    match output {
        Output::Jpeg => write(
            JpegEncoder::new_with_quality(&mut writer, quality.clamp(1, 100)),
            &bytes,
            size,
            colors,
            exif,
        ),
        Output::Png => write(PngEncoder::new(&mut writer), &bytes, size, colors, exif),
        Output::WebP => write(
            WebPEncoder::new_lossless(&mut writer),
            &bytes,
            size,
            colors,
            exif,
        ),
    }?;
    writer.flush()?;
    Ok(())
}

fn write(
    mut encoder: impl ImageEncoder,
    bytes: &[u8],
    size: Size,
    colors: ExtendedColorType,
    exif: Option<Vec<u8>>,
) -> Result<()> {
    if let Some(exif) = exif {
        // Losing the camera information is better than not saving at all.
        let _ = encoder.set_exif_metadata(exif);
    }
    Ok(encoder.write_image(bytes, size.width, size.height, colors)?)
}

fn without_alpha_in_place(mut rgba: Vec<u8>) -> Vec<u8> {
    let pixels = rgba.len() / 4;
    let mut write_at = 0;
    for pixel in 0..pixels {
        let read_at = pixel * 4;
        rgba[write_at] = rgba[read_at];
        rgba[write_at + 1] = rgba[read_at + 1];
        rgba[write_at + 2] = rgba[read_at + 2];
        write_at += 3;
    }
    rgba.truncate(write_at);
    rgba
}

/// Turns a JPEG by changing its orientation entry, which keeps the exact image
/// data. Returns `None` when the metadata has no room for the entry.
fn turn_losslessly(bytes: &[u8], edit: Edit) -> Result<Option<Vec<u8>>> {
    let mut jpeg = img_parts::jpeg::Jpeg::from_bytes(bytes.to_vec().into())
        .map_err(|error| Error::Damaged(error.to_string()))?;
    let exif = match jpeg.exif() {
        None => exif_patch::with_orientation(turned(Orientation::NoTransforms, edit)),
        Some(exif) => {
            let mut exif = exif.to_vec();
            let Some(current) = Orientation::from_exif_chunk(&exif) else {
                return Ok(None);
            };
            if exif_patch::set_orientation(&mut exif, turned(current, edit)).is_none() {
                return Ok(None);
            }
            exif_patch::erase_thumbnail(&mut exif);
            exif
        }
    };
    jpeg.set_exif(Some(exif.into()));
    let mut result = Vec::with_capacity(jpeg.len());
    jpeg.encoder().write_to(&mut result)?;
    Ok(Some(result))
}

/// Combines the stored orientation with additional turns.
fn turned(orientation: Orientation, edit: Edit) -> Orientation {
    let (turns, mirrored) = match orientation {
        Orientation::NoTransforms => (0, false),
        Orientation::Rotate90 => (1, false),
        Orientation::Rotate180 => (2, false),
        Orientation::Rotate270 => (3, false),
        Orientation::FlipHorizontal => (0, true),
        Orientation::Rotate90FlipH => (1, true),
        Orientation::FlipVertical => (2, true),
        Orientation::Rotate270FlipH => (3, true),
    };
    let mut combined = Edit {
        turns,
        mirrored,
        ..Edit::default()
    };
    for _ in 0..edit.turns % 4 {
        combined = combined.turned_right();
    }
    if edit.mirrored {
        combined = combined.flipped_horizontally();
    }
    match (combined.turns, combined.mirrored) {
        (0, false) => Orientation::NoTransforms,
        (1, false) => Orientation::Rotate90,
        (2, false) => Orientation::Rotate180,
        (_, false) => Orientation::Rotate270,
        (0, true) => Orientation::FlipHorizontal,
        (1, true) => Orientation::Rotate90FlipH,
        (2, true) => Orientation::FlipVertical,
        (_, true) => Orientation::Rotate270FlipH,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Size;
    use image::{Rgb, RgbImage};

    struct Scene {
        folder: tempfile::TempDir,
        source: PathBuf,
    }

    /// A photo that is dark on the left and bright on the right.
    fn scene(name: &str, exif: Option<Vec<u8>>) -> Scene {
        let folder = tempfile::tempdir().expect("temporary folder");
        let source = folder.path().join(name);
        let picture = RgbImage::from_fn(64, 32, |x, _| Rgb([if x < 32 { 20 } else { 230 }; 3]));
        let output = Output::same_as(Format::from_path(&source).expect("known")).expect("ok");
        let pixels = Pixels::from_image(image::DynamicImage::ImageRgb8(picture).into_rgba8());
        let mut file = File::create(&source).expect("writable");
        encode(pixels, output, 95, exif, &mut file).expect("encodes");
        Scene { folder, source }
    }

    impl Scene {
        fn job(&self, edit: Edit, target: Target) -> Job {
            Job {
                source: self.source.clone(),
                edit,
                mask: None,
                drawing_size: None,
                quality: 92,
                target,
            }
        }

        fn files(&self) -> Vec<String> {
            let mut names: Vec<String> = std::fs::read_dir(self.folder.path())
                .expect("readable")
                .flatten()
                .map(|item| item.file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        }
    }

    fn copy(output: Output) -> Target {
        Target::Copy {
            output,
            label: "edited".to_owned(),
        }
    }

    fn quarter_turn() -> Edit {
        Edit::default().turned_right()
    }

    fn open(path: &Path) -> Pixels {
        decode::decode(path, None, &Cancel::default())
            .expect("readable")
            .pixels
    }

    #[test]
    fn save_should_number_copies_and_keep_the_original() {
        let scene = scene("a.png", None);
        let job = scene.job(quarter_turn(), copy(Output::Png));
        for _ in 0..2 {
            save(&job, &Cancel::default()).expect("saves");
        }
        assert_eq!(
            scene.files(),
            ["a (edited 2).png", "a (edited).png", "a.png"],
            "nothing is overwritten and no temporary file remains"
        );
    }

    #[test]
    fn save_should_write_every_format() {
        let scene = scene("a.png", None);
        for output in [Output::Jpeg, Output::Png, Output::WebP] {
            let path =
                save(&scene.job(quarter_turn(), copy(output)), &Cancel::default()).expect("saves");
            let picture = open(&path);
            let [top, ..] = picture.pixel(16, 4).expect("inside");
            assert!(
                picture.size() == Size::new(32, 64) && top < 40,
                "{output:?}: the dark left side is on top"
            );
        }
    }

    #[test]
    fn save_should_keep_the_original_when_the_trash_fails() {
        let scene = scene("a.png", None);
        let before = std::fs::read(&scene.source).expect("readable");
        let result = save_with(
            &scene.job(quarter_turn(), Target::Replace),
            &Cancel::default(),
            |_| Err(Error::Trash("full".to_owned())),
        );
        assert!(
            result.is_err()
                && std::fs::read(&scene.source).expect("readable") == before
                && scene.files() == ["a.png"],
            "an interrupted save changes nothing"
        );
    }

    #[test]
    fn save_should_turn_jpeg_files_without_recompressing() {
        for exif in [
            None,
            Some(exif_patch::with_orientation(Orientation::Rotate90)),
        ] {
            let scene = scene("a.jpg", exif);
            let before = open(&scene.source);
            save_with(
                &scene.job(quarter_turn(), Target::Replace),
                &Cancel::default(),
                |_| Ok(()),
            )
            .expect("saves");
            assert_eq!(
                open(&scene.source),
                before.oriented(Orientation::Rotate90),
                "exactly the same pixels, turned"
            );
        }
    }

    #[test]
    fn save_should_reset_the_orientation_of_recompressed_photos() {
        let scene = scene(
            "a.jpg",
            Some(exif_patch::with_orientation(Orientation::Rotate90)),
        );
        let upright = open(&scene.source).size();
        let edit = Edit {
            longest_edge: Some(32),
            ..Edit::default()
        };
        let path = save(&scene.job(edit, copy(Output::Jpeg)), &Cancel::default()).expect("saves");
        assert_eq!(
            (upright, open(&path).size()),
            (Size::new(32, 64), Size::new(16, 32)),
            "not turned twice"
        );
    }

    #[test]
    fn save_should_fill_transparency_in_jpeg_files_with_white() {
        let scene = scene("a.png", None);
        let mut job = scene.job(
            Edit {
                background: Background::Transparent,
                ..Edit::default()
            },
            copy(Output::Jpeg),
        );
        job.mask = Mask::new(vec![0; 1024 * 1024]).map(std::sync::Arc::new);
        let path = save(&job, &Cancel::default()).expect("saves");
        let [red, ..] = open(&path).pixel(3, 3).expect("inside");
        assert!(red > 250, "white instead of black: {red}");
    }

    #[test]
    fn turned_should_match_turning_pixels() {
        let scene = scene("a.png", None);
        let source = open(&scene.source);
        for stored in 1..=8 {
            let stored = Orientation::from_exif(stored).expect("valid");
            for edit in [quarter_turn(), Edit::default().flipped_horizontally()] {
                let shown = source.clone().oriented(stored);
                let expected = render(shown, edit, &Cancel::default()).expect("renders");
                assert_eq!(
                    source.clone().oriented(turned(stored, edit)),
                    expected,
                    "{stored:?} then {edit:?}"
                );
            }
        }
    }
}
