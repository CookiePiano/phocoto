//! Background removal for Phocoto: a pure Rust port of `BiRefNet` lite.

mod model;

use std::path::Path;
use std::sync::OnceLock;

use burn::tensor::{Device, DeviceKind};
use model::BiRefNet;

/// Width and height of the square image the network works on.
pub const INPUT_SIZE: usize = 1024;
/// Size of one interleaved RGB input image.
pub const RGB_BYTES: usize = INPUT_SIZE * INPUT_SIZE * 3;
/// Size of one 8-bit output mask.
pub const MASK_BYTES: usize = INPUT_SIZE * INPUT_SIZE;

/// Everything that can go wrong while removing a background.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("the model file could not be loaded: {0}")]
    Weights(String),
    #[error("expected {RGB_BYTES} bytes of RGB data, got {0}")]
    InputSize(usize),
    #[error("inference failed: {0}")]
    Inference(String),
    #[error("no usable GPU: {0}")]
    NoGpu(String),
}

/// Hardware that runs the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Processor {
    Gpu,
    Cpu,
}

/// A loaded background removal network.
#[derive(Debug)]
pub struct Matte {
    model: BiRefNet,
    device: Device,
}

impl Matte {
    /// Loads the weights onto the requested processor.
    ///
    /// # Errors
    ///
    /// Fails when the weights are unreadable or the processor is not available.
    pub fn load(path: &Path, processor: Processor) -> Result<Self, Error> {
        let device = match processor {
            Processor::Gpu => gpu()?,
            Processor::Cpu => Device::flex(),
        };
        let model = BiRefNet::load(path, &device)?;
        Ok(Self { model, device })
    }

    /// Returns one opacity value per pixel of a square [`INPUT_SIZE`] RGB image.
    ///
    /// # Errors
    ///
    /// Fails when `rgb` has the wrong size or the processor cannot run the network.
    pub fn predict(&self, rgb: &[u8]) -> Result<Vec<u8>, Error> {
        self.model.predict(rgb, &self.device)
    }

    /// Releases unused pooled memory on the active device.
    pub fn cleanup(&self) {
        self.device.memory_cleanup();
    }
}

/// Asks for real graphics cards only: the default device can be a software
/// renderer, which is far slower than the CPU version of the network.
fn gpu() -> Result<Device, Error> {
    static GPU: OnceLock<Result<Device, String>> = OnceLock::new();
    GPU.get_or_init(|| {
        let connect = |kind| Device::wgpu_options().device_kind(kind).init();
        connect(DeviceKind::DiscreteGpu(0))
            .or_else(|_| connect(DeviceKind::IntegratedGpu(0)))
            .map_err(|error| error.to_string())
    })
    .clone()
    .map_err(Error::NoGpu)
}
