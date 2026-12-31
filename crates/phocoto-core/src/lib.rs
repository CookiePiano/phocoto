//! Image decoding, thumbnails, editing and saving for Phocoto.
//!
//! This crate knows nothing about the user interface, so every feature can be
//! tested without opening a window.

pub mod animation;
mod cast;
pub mod color;
mod cutout;
pub mod decode;
pub mod edit;
mod error;
mod exif_patch;
pub mod export;
pub mod folder;
pub mod format;
pub mod live;
pub mod matting;
mod memory;
pub mod metadata;
mod pixels;
pub mod platform;
mod render;
pub mod thumbnail;
mod views;

pub use cutout::{MASK_EDGE, Mask, cut_out};
pub use error::{Cancel, Error, Result};
pub use memory::Patience;
pub use pixels::{Pixels, Size};
pub use render::render;
