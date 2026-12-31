//! Plays the sound of Live Photos through `PulseAudio` or `PipeWire`.

use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant};

use iced::futures::executor::block_on;
use phocoto_core::live::{LivePhoto, Sound};
use pulseaudio::protocol::{ChannelMap, PlaybackStreamParams, SampleFormat, SampleSpec, stream};
use pulseaudio::{AsPlaybackSource as _, Client, ClientError, PlaybackStream};

/// Sound that waits in the speakers, in parts of a second. Less would break
/// up on busy computers, more would come too late for the pictures.
const WAITING: u32 = 16;

enum Signal {
    Drain,
}

/// Sound that is played until finished or dropped.
#[derive(Debug)]
pub(crate) struct Playing {
    stop: Option<mpsc::Sender<Signal>>,
}

impl Playing {
    /// Lets already queued audio play out to the end before closing the stream.
    pub(crate) fn finish(mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(Signal::Drain);
        }
    }
}

/// Plays the sound of a movie that started at `start`.
///
/// Computers without sound stay silent.
pub(crate) fn play(live: LivePhoto, start: Instant) -> Playing {
    let (stop, stopped) = mpsc::channel();
    std::thread::spawn(move || {
        let is_done = || !matches!(stopped.try_recv(), Err(mpsc::TryRecvError::Empty));
        if is_done() {
            return;
        }
        let prepared = live.sound().map(PreparedSound::from);
        if is_done() {
            return;
        }
        let stream = prepared.and_then(|sound| open(&sound, start).ok());
        if let Ok(Signal::Drain) = stopped.recv()
            && let Some(stream) = &stream
        {
            let _ = block_on(stream.play_all());
        }
        drop(stream);
    });
    Playing { stop: Some(stop) }
}

struct PreparedSound {
    rate: u32,
    channels: u8,
    bytes: Arc<[u8]>,
}

impl From<Sound> for PreparedSound {
    fn from(sound: Sound) -> Self {
        let mut bytes = Vec::with_capacity(sound.samples.len().saturating_mul(2));
        for sample in sound.samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        Self {
            rate: sound.rate,
            channels: sound.channels,
            bytes: Arc::from(bytes.into_boxed_slice()),
        }
    }
}

fn open(sound: &PreparedSound, start: Instant) -> Result<PlaybackStream, ClientError> {
    /// Kept, because the thread of a connection never ends.
    static CLIENT: Mutex<Option<Client>> = Mutex::new(None);

    // Tests must not be heard.
    if cfg!(test) {
        return Err(ClientError::ServerUnavailable);
    }
    let mut kept = CLIENT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(client) = &*kept
        && let Ok(stream) = open_with(client, sound, start)
    {
        return Ok(stream);
    }
    // The sound server was restarted or is used for the first time.
    let client = kept.insert(Client::from_env(c"Phocoto")?);
    open_with(client, sound, start)
}

fn open_with(
    client: &Client,
    sound: &PreparedSound,
    start: Instant,
) -> Result<PlaybackStream, ClientError> {
    let parameters = PlaybackStreamParams {
        sample_spec: SampleSpec {
            format: SampleFormat::S16Le,
            channels: sound.channels,
            sample_rate: sound.rate,
        },
        channel_map: if sound.channels == 1 {
            ChannelMap::mono()
        } else {
            ChannelMap::stereo()
        },
        buffer_attr: stream::BufferAttr {
            target_length: sound.rate / WAITING * u32::from(sound.channels) * 2,
            ..stream::BufferAttr::default()
        },
        flags: stream::StreamFlags {
            adjust_latency: true,
            ..stream::StreamFlags::default()
        },
        ..PlaybackStreamParams::default()
    };
    let bytes = Arc::clone(&sound.bytes);
    let (rate, channels) = (sound.rate, sound.channels);
    let mut feed = None;
    let source = move |buffer: &mut [u8]| {
        feed.get_or_insert_with(|| Feed::new(Arc::clone(&bytes), rate, channels, start.elapsed()))
            .fill(buffer)
    };
    block_on(client.create_playback_stream(parameters, source.as_playback_source()))
}

/// Sound that is on its way to the speakers.
struct Feed {
    bytes: Arc<[u8]>,
    position: usize,
}

impl Feed {
    /// Leaves out what belongs to pictures that were already shown.
    fn new(bytes: Arc<[u8]>, rate: u32, channels: u8, skipped: Duration) -> Self {
        let skipped = u128::from(rate) * skipped.as_micros() / 1_000_000;
        let offset = usize::try_from(skipped)
            .unwrap_or(usize::MAX)
            .saturating_mul(usize::from(channels))
            .saturating_mul(2);
        let position = offset.min(bytes.len());
        Self { bytes, position }
    }

    /// Copies what comes next and returns its length, which is zero at the end.
    fn fill(&mut self, buffer: &mut [u8]) -> usize {
        let rest = &self.bytes[self.position..];
        let length = rest.len().min(buffer.len());
        buffer[..length].copy_from_slice(&rest[..length]);
        self.position += length;
        length
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heard(skipped: Duration) -> Vec<i16> {
        let sound = PreparedSound::from(Sound {
            rate: 1000,
            channels: 2,
            samples: (0..20).collect(),
        });
        let mut feed = Feed::new(sound.bytes, sound.rate, sound.channels, skipped);
        let mut heard = Vec::new();
        loop {
            let mut buffer = [0xee; 12];
            let length = feed.fill(&mut buffer);
            if length == 0 {
                return heard;
            }
            let samples = buffer[..length].as_chunks().0.iter();
            heard.extend(samples.map(|sample| i16::from_le_bytes(*sample)));
        }
    }

    #[test]
    fn fill_should_deliver_everything_once() {
        assert_eq!(
            heard(Duration::ZERO),
            (0..20).collect::<Vec<_>>(),
            "in pieces of any size"
        );
    }

    #[test]
    fn fill_should_catch_up_with_the_pictures() {
        assert_eq!(
            heard(Duration::from_micros(7_400)),
            [14, 15, 16, 17, 18, 19],
            "skips whole moments, so that left stays left"
        );
    }

    #[test]
    fn fill_should_be_silent_after_the_end() {
        assert!(
            heard(Duration::from_secs(9)).is_empty(),
            "the movie is over"
        );
    }
}
