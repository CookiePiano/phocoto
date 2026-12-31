//! Helper program that receives pictures on its standard input and answers with
//! masks on its standard output. See `phocoto_core::matting` for the protocol.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{RecvTimeoutError, sync_channel};
use std::time::Duration;

use anyhow::{Context as _, Result, bail};
use phocoto_core::matting::{Reply, read_request, write_reply};
use phocoto_matte::{Matte, Processor};

/// Unused memory is returned to the system after this time.
const IDLE_LIMIT: Duration = Duration::from_secs(30);
/// Idle delay after a burst of looks before releasing pooled GPU activation buffers.
const POOL_CLEANUP_DELAY: Duration = Duration::from_secs(1);

enum IdleState {
    Waiting,
    Warm,
    Cooled,
}

fn main() -> Result<()> {
    let options = Options::parse(std::env::args_os().skip(1))?;
    let mut network = Network::load(options)?;

    let (sender, requests) = sync_channel::<std::io::Result<Vec<u8>>>(1);
    std::thread::spawn(move || {
        let mut input = std::io::stdin().lock();
        loop {
            match read_request(&mut input) {
                Ok(Some(request)) => {
                    if sender.send(Ok(request)).is_err() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(error) => {
                    let _ = sender.send(Err(error));
                    break;
                }
            }
        }
    });
    let mut state = IdleState::Waiting;
    loop {
        let wait = match state {
            IdleState::Waiting => IDLE_LIMIT,
            IdleState::Warm => POOL_CLEANUP_DELAY,
            IdleState::Cooled => IDLE_LIMIT.saturating_sub(POOL_CLEANUP_DELAY),
        };
        match requests.recv_timeout(wait) {
            Ok(Ok(rgb)) => {
                write_reply(std::io::stdout().lock(), &network.answer(&rgb))?;
                state = IdleState::Warm;
            }
            Ok(Err(error)) => return Err(error).context("reading request"),
            Err(RecvTimeoutError::Timeout) if matches!(state, IdleState::Warm) => {
                network.cleanup();
                state = IdleState::Cooled;
            }
            Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => return Ok(()),
        }
    }
}

struct Options {
    model: PathBuf,
    /// `None` prefers the graphics card.
    processor: Option<Processor>,
}

impl Options {
    fn parse(mut arguments: impl Iterator<Item = OsString>) -> Result<Self> {
        let mut model = None;
        let mut processor = None;
        while let Some(name) = arguments.next() {
            let name_text = name.to_string_lossy();
            let value = arguments
                .next()
                .with_context(|| format!("{name_text} needs a value"))?;
            match name.to_str() {
                Some("--model") => model = Some(PathBuf::from(value)),
                Some("--processor") => match value.to_str() {
                    Some("auto") => processor = None,
                    Some("gpu") => processor = Some(Processor::Gpu),
                    Some("cpu") => processor = Some(Processor::Cpu),
                    _ => bail!("unknown option: {name_text} {}", value.to_string_lossy()),
                },
                _ => bail!("unknown option: {name_text} {}", value.to_string_lossy()),
            }
        }
        Ok(Self {
            model: model.context("--model is required")?,
            processor,
        })
    }
}

struct Network {
    matte: Option<Matte>,
    /// Model to load on the CPU when the graphics card fails.
    fallback: Option<PathBuf>,
}

impl Network {
    fn load(options: Options) -> Result<Self> {
        let load = |processor| Matte::load(&options.model, processor);
        let (matte, on_gpu) = match options.processor {
            Some(processor) => (load(processor)?, false),
            None => match load(Processor::Gpu) {
                Ok(matte) => (matte, true),
                Err(_) => (load(Processor::Cpu)?, false),
            },
        };
        Ok(Self {
            matte: Some(matte),
            fallback: on_gpu.then_some(options.model),
        })
    }

    fn cleanup(&self) {
        if let Some(matte) = &self.matte {
            matte.cleanup();
        }
    }

    fn answer(&mut self, rgb: &[u8]) -> Reply {
        if rgb.len() != phocoto_matte::RGB_BYTES {
            return Reply::Failed(phocoto_matte::Error::InputSize(rgb.len()).to_string());
        }
        let first = match &self.matte {
            Some(matte) => {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| matte.predict(rgb)))
                {
                    Ok(result) => result,
                    Err(_) => Err(phocoto_matte::Error::Inference(
                        "inference panicked".to_owned(),
                    )),
                }
            }
            None => Err(phocoto_matte::Error::Inference(
                "no model loaded".to_owned(),
            )),
        };
        let result = match first {
            Ok(mask) => Ok(mask),
            Err(error @ phocoto_matte::Error::InputSize(_)) => Err(error),
            Err(error) => {
                let Some(model) = self.fallback.take() else {
                    return Reply::Failed(error.to_string());
                };
                if let Some(previous) = self.matte.take() {
                    previous.cleanup();
                    drop(previous);
                }
                match Matte::load(Path::new(&model), Processor::Cpu) {
                    Ok(matte) => {
                        let predicted = matte.predict(rgb);
                        self.matte = Some(matte);
                        predicted
                    }
                    Err(load_error) => Err(load_error),
                }
            }
        };
        match result {
            Ok(mask) => Reply::Mask(mask),
            Err(error) => Reply::Failed(error.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Options> {
        Options::parse(line.split_whitespace().map(OsString::from))
    }

    #[test]
    fn options_should_prefer_the_graphics_card_by_default() {
        let options = parse("--model a.bin --processor auto").expect("valid");
        assert!(options.processor.is_none(), "decided while loading");
    }

    #[test]
    fn options_should_reject_unknown_processors() {
        assert!(
            parse("--model a.bin --processor tpu").is_err(),
            "no guessing"
        );
    }

    #[test]
    fn options_should_require_a_model() {
        assert!(parse("--processor cpu").is_err(), "nothing to load");
    }
}
