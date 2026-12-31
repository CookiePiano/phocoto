//! Live Photos: photos that come with a short movie.

mod decoder;
mod movie;
mod picture;

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::Duration;

use image::metadata::Orientation;

use self::decoder::{Decoder, Shown};
use self::movie::{ByteOrder, Movie, Video};
use self::picture::{Look, Planes};
use crate::cast::index;
use crate::format::Format;
use crate::{Error, Pixels, Result, Size, metadata};

/// How the name of the movie continues the name of the photo. The long ones
/// come from tools that download from iCloud.
const ENDINGS: [&str; 6] = [".MOV", ".mov", ".MP4", ".mp4", "_HEVC.MOV", "_HEVC.mov"];
/// Longest movie that counts as a Live Photo only because of its name. Phones
/// record three seconds.
const LONGEST_WITHOUT_LINK: Duration = Duration::from_secs(5);
/// Protects against movies that claim to be endless.
const LONGEST_SOUND: Duration = Duration::from_secs(60);
/// Decoded pictures that wait for their turn, eight megabytes each.
const FRAMES_AHEAD: usize = 3;
/// Largest compressed picture in bytes.
const MAX_SAMPLE: usize = 32 * 1024 * 1024;

/// A photo together with its movie.
#[derive(Debug, Clone)]
pub struct LivePhoto {
    path: PathBuf,
    movie: Arc<Movie>,
}

impl LivePhoto {
    /// Looks for the movie of a photo in the same folder.
    #[must_use]
    pub fn find(photo: &Path, format: Format) -> Option<Self> {
        let may_have_movie = matches!(format, Format::Heif | Format::Jpeg | Format::Raw);
        if !decoder::IS_AVAILABLE || !may_have_movie {
            return None;
        }
        let name = photo.file_stem()?;
        let mut identifier = None;
        ENDINGS.iter().find_map(|ending| {
            let mut name = name.to_owned();
            name.push(ending);
            let path = photo.with_file_name(name);
            let movie = Movie::read(&mut File::open(&path).ok()?).ok()?;
            let identifier = identifier.get_or_insert_with(|| metadata::live_identifier(photo));
            belongs(
                identifier.as_deref(),
                movie.identifier.as_deref(),
                movie.video.length,
            )
            .then(|| Self {
                path,
                movie: Arc::new(movie),
            })
        })
    }

    /// Starts decoding.
    ///
    /// # Errors
    ///
    /// Fails when the movie cannot be opened any more.
    pub fn play(&self) -> Result<Playback> {
        let file = File::open(&self.path)?;
        let movie = Arc::clone(&self.movie);
        let mut decoder = decoder::open(&movie.video)?;
        let (sender, frames) = sync_channel(FRAMES_AHEAD);
        std::thread::Builder::new()
            .name("live photo".to_owned())
            .spawn(move || {
                // Damaged movies end early, there is nothing better to show.
                let _ = decode(&movie.video, &file, &mut *decoder, &sender);
            })?;
        Ok(Playback { frames })
    }

    /// Reads the sound, if there is any this app can play.
    #[must_use]
    pub fn sound(&self) -> Option<Sound> {
        let track = self.movie.sound.as_ref()?;
        let file = File::open(&self.path).ok()?;
        let position = |time: u128| {
            let samples = (u128::from(track.rate) * time + 500_000) / 1_000_000;
            usize::try_from(samples * u128::from(track.channels) * 2).ok()
        };
        let end = position(self.movie.video.length.min(LONGEST_SOUND).as_micros())?;
        let shift = position(track.start.unsigned_abs().into())?;
        // Sound that begins later than the pictures starts with silence.
        let (silence, skipped) = if track.start < 0 {
            (0, shift)
        } else {
            (shift, 0)
        };
        let mut bytes = vec![0; silence.min(end)];
        let mut skipped = skipped;
        for (offset, length) in &track.chunks {
            if bytes.len() >= end {
                break;
            }
            let length = usize::try_from(*length).ok()?;
            let unheard = skipped.min(length);
            skipped -= unheard;
            let wanted = (length - unheard).min(end - bytes.len());
            if wanted == 0 {
                continue;
            }
            let start = bytes.len();
            bytes.resize(start + wanted, 0);
            let offset = offset.checked_add(u64::try_from(unheard).ok()?)?;
            read_at(&file, &mut bytes[start..], offset).ok()?;
        }
        let samples = bytes.as_chunks().0.iter().map(|sample| match track.order {
            ByteOrder::Big => i16::from_be_bytes(*sample),
            ByteOrder::Little => i16::from_le_bytes(*sample),
        });
        Some(Sound {
            rate: track.rate,
            channels: track.channels,
            samples: samples.collect(),
        })
    }
}

/// Whether a movie with the right name belongs to a photo.
fn belongs(photo: Option<&str>, movie: Option<&str>, length: Duration) -> bool {
    match (photo, movie) {
        (Some(photo), Some(movie)) => photo == movie,
        // Editing and sharing can remove the link.
        _ => length <= LONGEST_WITHOUT_LINK,
    }
}

/// Decodes a whole movie and sends its pictures in the order they are shown.
fn decode(
    video: &Video,
    file: &File,
    decoder: &mut dyn Decoder,
    sender: &SyncSender<Frame>,
) -> Result<()> {
    let look = Arc::new(Look::new(video.colors.primaries));
    // The earliest time among all later pictures.
    let mut following: Vec<i64> = video.samples.iter().map(|sample| sample.time).collect();
    for index in (1..following.len()).rev() {
        following[index - 1] = following[index - 1].min(following[index]);
    }
    let following = following.into_iter().skip(1).chain([i64::MAX]);

    let mut bytes = Vec::new();
    let mut waiting = Vec::new();
    let show = |waiting: &mut Shown, before: i64| {
        waiting.sort_by_key(|(time, _)| *time);
        let ready = waiting.partition_point(|(time, _)| *time < before);
        waiting.drain(..ready).all(|(time, mut planes)| {
            let Some(time) = u64::try_from(time)
                .ok()
                .map(Duration::from_micros)
                .filter(|time| *time < video.length)
            else {
                return true;
            };
            if video.colors.matrix != movie::UNKNOWN.matrix {
                planes.matrix = video.colors.matrix;
            }
            let frame = Frame {
                time,
                planes,
                look: Arc::clone(&look),
                orientation: video.orientation,
            };
            sender.send(frame).is_ok()
        })
    };
    for (sample, before) in video.samples.iter().zip(following) {
        let size = index(sample.size);
        if size > MAX_SAMPLE {
            return Err(Error::Damaged("a picture is too large".to_owned()));
        }
        bytes.resize(size, 0);
        read_at(file, &mut bytes, sample.offset)?;
        waiting.extend(decoder.decode(&bytes, sample.time)?);
        if !show(&mut waiting, before) {
            return Ok(());
        }
    }
    waiting.extend(decoder.finish());
    show(&mut waiting, i64::MAX);
    Ok(())
}

fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt as _;
        file.read_exact_at(buf, offset)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read as _, Seek as _, SeekFrom};
        let mut reader = file;
        reader.seek(SeekFrom::Start(offset))?;
        reader.read_exact(buf)
    }
}

/// Uncompressed sound that starts together with the movie.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sound {
    /// Samples per second and channel.
    pub rate: u32,
    /// Number of channels: one or two.
    pub channels: u8,
    /// The channels take turns.
    pub samples: Vec<i16>,
}

/// A running movie.
///
/// Dropping it stops the decoder.
#[derive(Debug)]
pub struct Playback {
    frames: Receiver<Frame>,
}

impl Playback {
    /// Waits for the next picture. Returns `None` at the end.
    #[must_use]
    pub fn next_frame(&self) -> Option<Frame> {
        self.frames.recv().ok()
    }
}

/// One picture of a movie.
#[derive(Debug)]
pub struct Frame {
    time: Duration,
    planes: Planes,
    look: Arc<Look>,
    orientation: Orientation,
}

impl Frame {
    /// When it is shown, counted from the start of the movie.
    #[must_use]
    pub const fn time(&self) -> Duration {
        self.time
    }

    /// The picture, cut to the shape of the photo and shrunk to `bounds`.
    ///
    /// # Errors
    ///
    /// Fails when one of the sizes is empty.
    pub fn pixels(&self, photo: Size, bounds: Size) -> Result<Pixels> {
        let is_turned = matches!(
            self.orientation,
            Orientation::Rotate90
                | Orientation::Rotate270
                | Orientation::Rotate90FlipH
                | Orientation::Rotate270FlipH
        );
        let turned = |size: Size| if is_turned { size.transposed() } else { size };
        let [brightness, ..] = &self.planes.parts;
        let size = photo.fit_within(bounds).fit_within(turned(brightness.size));
        let pixels = self.look.apply(&self.planes, turned(size))?;
        Ok(pixels.oriented(self.orientation))
    }
}

#[cfg(all(test, feature = "heif"))]
mod tests {
    use super::*;
    use exif::experimental::Writer;
    use exif::{Field, In, Tag, Value};
    use img_parts::ImageEXIF as _;
    use tempfile::TempDir;

    const HEVC: &[u8] = include_bytes!("../tests/data/live-hevc.mov");
    const H264: &[u8] = include_bytes!("../tests/data/live-h264.mov");
    const IDENTIFIER: &str = "11111111-2222-3333-4444-555555555555";
    const UPRIGHT: Size = Size {
        width: 300,
        height: 400,
    };

    /// A photo whose maker note links it to a movie, like those of iPhones.
    fn photo(identifier: Option<&str>) -> Vec<u8> {
        let mut picture = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(30, 40)
            .write_to(&mut picture, image::ImageFormat::Jpeg)
            .expect("encodes");
        let Some(identifier) = identifier else {
            return picture.into_inner();
        };
        let mut note = b"Apple iOS\0\0\x01MM\0\x02".to_vec();
        note.extend([0, 1, 0, 9, 0, 0, 0, 1, 0, 0, 0, 14]);
        note.extend([0, 17, 0, 2, 0, 0, 0, 37, 0, 0, 0, 44]);
        note.extend([0; 4]);
        note.extend(identifier.bytes().chain([0]));
        let field = Field {
            tag: Tag::MakerNote,
            ifd_num: In::PRIMARY,
            value: Value::Undefined(note, 0),
        };
        let mut writer = Writer::new();
        writer.push_field(&field);
        let mut exif = std::io::Cursor::new(Vec::new());
        writer.write(&mut exif, false).expect("encodes");
        let mut jpeg =
            img_parts::jpeg::Jpeg::from_bytes(picture.into_inner().into()).expect("own picture");
        jpeg.set_exif(Some(exif.into_inner().into()));
        jpeg.encoder().bytes().to_vec()
    }

    fn folder(files: &[(&str, &[u8])]) -> TempDir {
        let folder = tempfile::tempdir().expect("temporary folder");
        for (name, contents) in files {
            std::fs::write(folder.path().join(name), contents).expect("writable");
        }
        folder
    }

    fn find(files: &[(&str, &[u8])]) -> Option<LivePhoto> {
        let folder = folder(files);
        LivePhoto::find(&folder.path().join(files[0].0), Format::Jpeg)
    }

    fn live(movie: &[u8]) -> (TempDir, LivePhoto) {
        let folder = folder(&[("IMG_1.JPG", &photo(None)), ("IMG_1.MOV", movie)]);
        let live = LivePhoto::find(&folder.path().join("IMG_1.JPG"), Format::Jpeg);
        (folder, live.expect("has a movie"))
    }

    #[test]
    fn find_should_know_the_names_used_by_phones_and_download_tools() {
        let photo = photo(None);
        for name in [
            "IMG_1.MOV",
            "IMG_1.mov",
            "IMG_1.MP4",
            "IMG_1.mp4",
            "IMG_1_HEVC.MOV",
        ] {
            assert!(
                find(&[("IMG_1.JPG", &photo), (name, HEVC)]).is_some(),
                "{name}"
            );
        }
    }

    #[test]
    fn find_should_ignore_movies_of_other_photos() {
        let photo = photo(None);
        let other_name = find(&[("IMG_1.JPG", &photo), ("IMG_2.MOV", HEVC)]);
        let broken = find(&[("IMG_1.JPG", &photo), ("IMG_1.MOV", b"no movie")]);
        assert!(
            other_name.is_none() && broken.is_none(),
            "{other_name:?} {broken:?}"
        );
    }

    #[test]
    fn find_should_compare_the_links_of_photo_and_movie() {
        let same = photo(Some(IDENTIFIER));
        let other = photo(Some("99999999-2222-3333-4444-555555555555"));
        assert_eq!(
            [same, other]
                .map(|photo| { find(&[("IMG_1.JPG", &photo), ("IMG_1.MOV", HEVC)]).is_some() }),
            [true, false],
            "cameras reuse names, so an equal name is not enough"
        );
    }

    #[test]
    fn belongs_should_not_take_an_ordinary_video_for_a_live_photo() {
        let seconds = Duration::from_secs;
        assert_eq!(
            [
                belongs(None, None, seconds(3)),
                belongs(None, None, seconds(20)),
                belongs(Some("A"), None, seconds(20)),
                belongs(Some("A"), Some("A"), seconds(20)),
            ],
            [true, false, false, true],
            "without a link only the length can tell"
        );
    }

    #[test]
    fn play_should_show_every_picture_in_order() {
        for movie in [HEVC, H264] {
            let (_folder, live) = live(movie);
            let playback = live.play().expect("plays");
            let mut shades = Vec::new();
            let mut times = Vec::new();
            while let Some(frame) = playback.next_frame() {
                let pixels = frame.pixels(UPRIGHT, UPRIGHT).expect("converts");
                let [red, ..] = pixels
                    .pixel(pixels.size().width / 2, pixels.size().height / 2)
                    .expect("inside");
                shades.push(red);
                times.push(frame.time().as_millis());
            }
            let range = if movie == HEVC {
                (0.0, 1.0)
            } else {
                (16.0, 255.0 / 219.0)
            };
            let expected: Vec<f64> = (0..10)
                .map(|frame| (f64::from(40 + 15 * frame) - range.0) * range.1)
                .collect();
            assert!(
                shades.len() == 10
                    && shades
                        .iter()
                        .zip(&expected)
                        .all(|(shade, wanted)| (f64::from(*shade) - wanted).abs() <= 3.0),
                "{shades:?} instead of {expected:?}"
            );
            assert_eq!(
                times,
                [0, 33, 66, 100, 133, 166, 200, 233, 266, 300],
                "thirty per second"
            );
        }
    }

    #[test]
    fn pixels_should_be_upright_and_have_the_shape_of_the_photo() {
        let (_folder, live) = live(HEVC);
        let frame = live
            .play()
            .expect("plays")
            .next_frame()
            .expect("has pictures");
        let pixels = frame
            .pixels(UPRIGHT, Size::new(48, 1000))
            .expect("converts");
        let bright = |x, y| pixels.pixel(x, y).is_some_and(|[red, ..]| red > 200);
        assert_eq!(
            (pixels.size(), bright(24, 1), bright(1, 40), bright(24, 62)),
            (Size::new(48, 64), true, false, false),
            "the bar that is stored on the left belongs to the top"
        );
    }

    #[test]
    fn pixels_should_not_be_larger_than_the_movie() {
        let (_folder, live) = live(HEVC);
        let frame = live
            .play()
            .expect("plays")
            .next_frame()
            .expect("has pictures");
        let pixels = frame
            .pixels(Size::new(3024, 4032), Size::new(3000, 2000))
            .expect("converts");
        assert_eq!(
            pixels.size(),
            Size::new(96, 128),
            "the graphics card enlarges it"
        );
    }

    #[test]
    fn sound_should_start_with_the_movie() {
        for movie in [HEVC, H264] {
            let (_folder, live) = live(movie);
            let sound = live.sound().expect("has sound");
            assert_eq!(
                (
                    sound.rate,
                    sound.channels,
                    sound.samples.len(),
                    sound.samples.get(..5)
                ),
                (44_100, 1, 14_700, Some(&[0, 1, 2, 3, 4][..])),
                "all samples in order"
            );
        }
    }

    #[test]
    fn dropping_the_playback_should_stop_the_decoder() {
        let (_folder, live) = live(HEVC);
        let playback = live.play().expect("plays");
        assert!(playback.next_frame().is_some(), "is running");
        drop(playback);
        let end = std::time::Instant::now() + Duration::from_secs(10);
        while Arc::strong_count(&live.movie) > 1 {
            assert!(std::time::Instant::now() < end, "still decoding");
            std::thread::yield_now();
        }
    }

    #[test]
    fn play_should_end_when_the_pictures_are_damaged() {
        for original in [HEVC, H264] {
            let tables = memchr::memmem::find(original, b"moov").expect("is a movie");
            let mut movie = original.to_vec();
            for byte in &mut movie[200..tables - 4] {
                *byte ^= 0x5a;
            }
            let (_folder, live) = live(&movie);
            let playback = live.play().expect("opens");
            let shown = std::iter::from_fn(|| playback.next_frame()).count();
            assert!(shown <= 10, "ends by itself after {shown} pictures");
        }
    }
}
