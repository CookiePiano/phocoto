//! The preview on the graphics card must match the saved photo.

use iced::futures::executor::block_on;
use iced::widget::shader::{Pipeline as _, Primitive as _};
use phocoto_core::edit::{Crop, Tone};
use phocoto_core::{Cancel, render};

use super::*;
use crate::geometry::Zoom;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Gpu {
    /// Returns `None` on computers without any graphics driver.
    fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::default()
        });
        let adapter =
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
        let (device, queue) =
            block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
        Some(Self { device, queue })
    }

    /// Draws at one screen pixel per photo pixel.
    fn paint(&self, source: &Pixels, edit: Edit) -> Pixels {
        let mut painter = Painter::new(&self.device, &self.queue, FORMAT);
        self.paint_next(&mut painter, Picture::new(source.clone()), edit)
    }

    /// Draws one of several frames.
    fn paint_next(&self, painter: &mut Painter, picture: Picture, edit: Edit) -> Pixels {
        let size = edit.cropped_size(picture.size());
        let view = PhotoView {
            picture,
            size,
            camera: Camera::default(),
            edit,
            scale_factor: 1.0,
            checker: [[1.0; 3], [0.0; 3]],
        };
        assert_eq!(view.camera.zoom, Zoom::Fit, "the view has the same size");
        let bounds = Rectangle {
            x: 0.0,
            y: 0.0,
            width: real(size.width),
            height: real(size.height),
        };
        let painting = shader::Program::draw(
            &view,
            &Pointer::default(),
            mouse::Cursor::Unavailable,
            bounds,
        );
        let viewport = Viewport::with_physical_size(iced::Size::new(size.width, size.height), 1.0);
        painting.prepare(painter, &self.device, &self.queue, &bounds, &viewport);
        let pixels = self.read(&painting, painter, size);
        painter.trim();
        pixels
    }

    fn read(&self, painting: &Painting, painter: &Painter, size: Size) -> Pixels {
        let extent = wgpu::Extent3d {
            width: size.width,
            height: size.height,
            depth_or_array_layers: 1,
        };
        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let row = (size.width * 4).next_multiple_of(256);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row) * u64::from(size.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let view = target.create_view(&wgpu::TextureViewDescriptor::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations::default(),
                })],
                ..wgpu::RenderPassDescriptor::default()
            });
            assert!(painting.draw(painter, &mut pass), "draws in the main pass");
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            extent,
        );
        self.queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("finishes");
        let data = buffer.slice(..).get_mapped_range();
        let rgba = data
            .chunks_exact(usize::try_from(row).expect("small"))
            .flat_map(|line| line[..usize::try_from(size.width * 4).expect("small")].to_vec())
            .collect();
        Pixels::new(size, rgba).expect("complete")
    }
}

/// Deterministic noise that contains every brightness.
fn noise(width: u32, height: u32, alpha: impl Fn(u32) -> u8) -> Pixels {
    let mut state = 1_u32;
    let rgba = (0..width * height)
        .flat_map(|index| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let [_, red, green, blue] = state.to_be_bytes();
            [red, green, blue, alpha(index)]
        })
        .collect();
    Pixels::new(Size::new(width, height), rgba).expect("valid")
}

fn largest_difference(left: &Pixels, right: &Pixels) -> u8 {
    assert_eq!(left.size(), right.size(), "same dimensions");
    left.rgba()
        .iter()
        .zip(right.rgba())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

fn assert_preview_matches(source: &Pixels, edit: Edit) {
    let Some(gpu) = Gpu::new() else {
        eprintln!("skipped: no graphics driver");
        return;
    };
    let saved = render(source.clone(), edit, &Cancel::default()).expect("renders");
    let difference = largest_difference(&gpu.paint(source, edit), &saved);
    assert!(difference <= 2, "differs by {difference} for {edit:?}");
}

#[test]
fn preview_should_match_colours() {
    let source = noise(200, 120, |_| 255);
    for (brightness, contrast, saturation, warmth) in [
        (0.7, 0.0, 0.0, 0.0),
        (-0.8, 0.6, 0.4, -0.5),
        (0.3, -0.9, -1.0, 1.0),
        (1.0, 1.0, 1.0, 1.0),
    ] {
        let tone = Tone {
            brightness,
            contrast,
            saturation,
            warmth,
            sharpness: 0.0,
        };
        assert_preview_matches(
            &source,
            Edit {
                tone,
                ..Edit::default()
            },
        );
    }
}

#[test]
fn preview_should_match_sharpening() {
    let tone = Tone {
        sharpness: 0.8,
        contrast: 0.2,
        ..Tone::default()
    };
    assert_preview_matches(
        &noise(90, 70, |_| 255),
        Edit {
            tone,
            ..Edit::default()
        },
    );
}

#[test]
fn preview_should_match_turns_and_crop() {
    let crop = Crop {
        x: 0.25,
        y: 0.125,
        width: 0.5,
        height: 0.75,
    };
    for turns in 0..4 {
        for mirrored in [false, true] {
            let edit = Edit {
                turns,
                mirrored,
                crop,
                ..Edit::default()
            };
            assert_preview_matches(&noise(160, 80, |_| 255), edit);
        }
    }
}

#[test]
fn preview_should_match_straightening() {
    // Smooth content, because filtering differs in the last bits for noise.
    let rgba = (0..100_u32)
        .flat_map(|y| (0..150_u32).flat_map(move |x| [x, y * 2, x.midpoint(y), 255]))
        .map(|value| u8::try_from(value).expect("small"))
        .collect();
    let source = Pixels::new(Size::new(150, 100), rgba).expect("valid");
    assert_preview_matches(
        &source,
        Edit {
            straighten: -12.5,
            ..Edit::default()
        },
    );
}

#[test]
fn preview_should_match_a_new_background() {
    let source = noise(64, 64, |index| u8::try_from(index % 256).expect("small"));
    assert_preview_matches(
        &source,
        Edit {
            background: Background::Color([250, 240, 10]),
            ..Edit::default()
        },
    );
}

#[test]
fn tiles_should_join_without_seams() {
    assert_preview_matches(&noise(2300, 1100, |_| 255), Edit::default());
}

#[test]
fn editing_should_keep_all_of_a_large_photo() {
    let Some(gpu) = Gpu::new() else {
        eprintln!("skipped: no graphics driver");
        return;
    };
    let source = noise(2600, 40, |_| 255);
    let picture = Picture::new(source.clone());
    let edit = Edit::default().flipped_horizontally();
    let mut painter = Painter::new(&gpu.device, &gpu.queue, FORMAT);
    let _ = gpu.paint_next(&mut painter, picture.clone(), Edit::default());
    let preview = gpu.paint_next(&mut painter, picture, edit);
    let saved = render(source, edit, &Cancel::default()).expect("renders");
    let difference = largest_difference(&preview, &saved);
    assert!(
        difference <= 2,
        "differs by {difference} after the first edit"
    );
}

#[test]
fn preview_should_not_darken_edges_of_transparent_shapes() {
    let mut rgba = vec![0_u8; 100 * 100 * 4];
    for y in 25..75 {
        for x in 25..75 {
            let offset = (y * 100 + x) * 4;
            rgba[offset..offset + 4].copy_from_slice(&[240, 220, 60, 255]);
        }
    }
    let source = Pixels::new(Size::new(100, 100), rgba).expect("valid");
    assert_preview_matches(
        &source,
        Edit {
            straighten: 11.0,
            background: Background::Color([255, 255, 255]),
            ..Edit::default()
        },
    );
}
