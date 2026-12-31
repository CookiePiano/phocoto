//! Draws a photo with the graphics card.
//!
//! Only the visible part of a large photo is uploaded, in tiles, so graphics
//! memory depends on the size of the window and not on the size of the photo.

use std::collections::HashMap;
use std::sync::Arc;

use iced::advanced::mouse::{self, click};
use iced::wgpu;
use iced::widget::shader::{self, Action, Viewport};
use iced::{Event, Point, Rectangle};
use phocoto_core::edit::{Background, Edit};
use phocoto_core::{Pixels, Size};

use crate::geometry::{Camera, Rect, real};

/// Photos up to this size are uploaded as a whole.
const WHOLE_LIMIT: u32 = 2048;
const TILE: u32 = 1024;
const TILE_STEP: usize = 1024;
/// Overlap that lets filters read past the edge of a tile.
const GUTTER: u32 = 4;
const SHARPEN_GAIN: f32 = 2.0;
const LOOK_FLOATS: usize = 32;
const LOOK_BYTES: u64 = 128;
const CHECKER: f32 = 8.0;
const MAX_UNUSED_BYTES: usize = 64 * 1024 * 1024;
const MAX_UNUSED_FRAMES: u8 = 8;

/// Pixels with an identity, so that they are uploaded only once.
#[derive(Debug, Clone)]
pub(crate) struct Picture {
    id: u64,
    pixels: Arc<Pixels>,
}

impl Picture {
    pub(crate) fn new(pixels: Pixels) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            pixels: Arc::new(pixels),
        }
    }

    pub(crate) fn pixels(&self) -> &Pixels {
        &self.pixels
    }

    pub(crate) fn size(&self) -> Size {
        self.pixels.size()
    }
}

/// Something the user did with the photo. Positions are physical pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Gesture {
    /// Turned the wheel at a position.
    Wheel { steps: f32, cursor: [f32; 2] },
    /// Dragged the photo by a distance.
    Drag([f32; 2]),
    /// Pressed the button, which can become a click, a movement or a hold.
    Press,
    /// Let go of the button after [`Gesture::Press`].
    Release,
    /// Clicked twice at a position.
    DoubleClick([f32; 2]),
    /// The area that shows the photo has a new size.
    Area([f32; 2]),
}

/// Shows one photo.
#[derive(Debug, Clone)]
pub(crate) struct PhotoView {
    pub(crate) picture: Picture,
    /// Dimensions of the visible result in photo pixels.
    pub(crate) size: Size,
    pub(crate) camera: Camera,
    pub(crate) edit: Edit,
    /// Physical pixels per logical pixel.
    pub(crate) scale_factor: f32,
    pub(crate) checker: [[f32; 3]; 2],
}

#[derive(Debug, Default)]
pub(crate) struct Pointer {
    area: [f32; 2],
    grabbed: Option<Point>,
    last_click: Option<mouse::Click>,
}

impl shader::Program<Gesture> for PhotoView {
    type State = Pointer;
    type Primitive = Painting;

    fn update(
        &self,
        state: &mut Pointer,
        event: &Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<Action<Gesture>> {
        let physical = |x: f32, y: f32| [x * self.scale_factor, y * self.scale_factor];
        if let Event::Window(iced::window::Event::Unfocused) = event
            && state.grabbed.take().is_some()
        {
            return Some(Action::publish(Gesture::Release));
        }
        let area = physical(bounds.width, bounds.height);
        #[expect(clippy::float_cmp, reason = "every change of the size counts")]
        let is_resized = state.area != area;
        let is_priority_mouse = matches!(
            event,
            Event::Mouse(
                mouse::Event::WheelScrolled { .. }
                    | mouse::Event::ButtonPressed(mouse::Button::Left)
                    | mouse::Event::ButtonReleased(mouse::Button::Left)
            )
        );
        if is_resized && !is_priority_mouse {
            state.area = area;
            return Some(Action::publish(Gesture::Area(area)));
        }
        let Event::Mouse(event) = event else {
            return None;
        };
        match event {
            mouse::Event::WheelScrolled { delta } => {
                let at = cursor.position_in(bounds)?;
                let steps = match delta {
                    mouse::ScrollDelta::Lines { y, .. } => *y,
                    mouse::ScrollDelta::Pixels { y, .. } => *y / 60.0,
                };
                let cursor = physical(at.x, at.y);
                Some(Action::publish(Gesture::Wheel { steps, cursor }).and_capture())
            }
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let at = cursor.position_in(bounds)?;
                let click = mouse::Click::new(at, mouse::Button::Left, state.last_click);
                state.last_click = Some(click);
                if click.kind() == click::Kind::Double {
                    state.grabbed = None;
                    let gesture = Gesture::DoubleClick(physical(at.x, at.y));
                    return Some(Action::publish(gesture).and_capture());
                }
                state.grabbed = cursor.position();
                Some(Action::publish(Gesture::Press).and_capture())
            }
            mouse::Event::ButtonReleased(mouse::Button::Left) => {
                state.grabbed.take()?;
                Some(Action::publish(Gesture::Release).and_capture())
            }
            mouse::Event::CursorMoved { position } => {
                let start = state.grabbed?;
                state.grabbed = Some(*position);
                let distance = physical(position.x - start.x, position.y - start.y);
                Some(Action::publish(Gesture::Drag(distance)).and_capture())
            }
            _ => None,
        }
    }

    fn draw(&self, _state: &Pointer, _cursor: mouse::Cursor, bounds: Rectangle) -> Painting {
        let view = [
            bounds.width * self.scale_factor,
            bounds.height * self.scale_factor,
        ];
        Painting {
            picture: self.picture.clone(),
            place: self.camera.placement(self.size, view),
            edit: self.edit,
            checker: self.checker,
        }
    }

    fn mouse_interaction(
        &self,
        state: &Pointer,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> mouse::Interaction {
        let place = self.camera.placement(
            self.size,
            [
                bounds.width * self.scale_factor,
                bounds.height * self.scale_factor,
            ],
        );
        let movable = place.x < 0.0 || place.y < 0.0;
        if !movable || !cursor.is_over(bounds) {
            mouse::Interaction::default()
        } else if state.grabbed.is_some() {
            mouse::Interaction::Grabbing
        } else {
            mouse::Interaction::Grab
        }
    }
}

/// A photo at its final position on the screen.
#[derive(Debug)]
pub(crate) struct Painting {
    picture: Picture,
    place: Rect,
    edit: Edit,
    checker: [[f32; 3]; 2],
}

impl shader::Primitive for Painting {
    type Pipeline = Painter;

    fn prepare(
        &self,
        painter: &mut Painter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        let scale = viewport.scale_factor();
        let view = [bounds.width * scale, bounds.height * scale];
        painter.visible.clear();
        if self.picture.size().area() == 0 || view[0] <= 0.0 || view[1] <= 0.0 {
            return;
        }
        for part in self.parts(painter.max_texture_edge) {
            let place = Rect {
                x: self.place.x + part.shown.x * self.place.width,
                y: self.place.y + part.shown.y * self.place.height,
                width: part.shown.width * self.place.width,
                height: part.shown.height * self.place.height,
            };
            let hidden = place.x >= view[0]
                || place.y >= view[1]
                || place.x + place.width <= 0.0
                || place.y + place.height <= 0.0;
            if hidden {
                continue;
            }
            let key = TileKey {
                picture: self.picture.id,
                position: [part.x, part.y],
                size: [part.width, part.height],
            };
            painter.upload(device, queue, key, &self.picture.pixels, &part);
            let look = self.look(&part, place, view, scale, painter.converts_to_srgb);
            if let Some(tile) = painter.tiles.get_mut(&key) {
                tile.used = true;
                tile.unused_frames = 0;
                queue.write_buffer(&tile.look, 0, &look);
                painter.visible.push(key);
            }
        }
    }

    fn draw(&self, painter: &Painter, pass: &mut wgpu::RenderPass<'_>) -> bool {
        pass.set_pipeline(&painter.pipeline);
        for tile in painter
            .visible
            .iter()
            .filter_map(|key| painter.tiles.get(key))
        {
            pass.set_bind_group(0, &tile.bindings, &[]);
            pass.draw(0..4, 0..1);
        }
        true
    }
}

/// A rectangle of the photo that is uploaded as one texture.
struct Part {
    /// Position and size of the texture within the photo.
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    /// What the part covers without its overlap, as fractions of the photo.
    shown: Rect,
}

impl Painting {
    fn parts(&self, max_texture_edge: u32) -> Vec<Part> {
        let size = self.picture.size();
        let fits_device = size.width <= max_texture_edge && size.height <= max_texture_edge;
        let whole = fits_device
            && ((size.width <= WHOLE_LIMIT && size.height <= WHOLE_LIMIT)
                || self.edit != Edit::default());
        if whole {
            return vec![Part {
                x: 0,
                y: 0,
                width: size.width,
                height: size.height,
                shown: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1.0,
                    height: 1.0,
                },
            }];
        }
        let cols = usize::try_from(size.width.div_ceil(TILE)).unwrap_or(1);
        let rows = usize::try_from(size.height.div_ceil(TILE)).unwrap_or(1);
        let mut parts = Vec::with_capacity(cols.saturating_mul(rows));
        for top in (0..size.height).step_by(TILE_STEP) {
            for left in (0..size.width).step_by(TILE_STEP) {
                let right = (left + TILE).min(size.width);
                let bottom = (top + TILE).min(size.height);
                let (x, y) = (left.saturating_sub(GUTTER), top.saturating_sub(GUTTER));
                parts.push(Part {
                    x,
                    y,
                    width: (right + GUTTER).min(size.width) - x,
                    height: (bottom + GUTTER).min(size.height) - y,
                    shown: Rect {
                        x: real(left) / real(size.width),
                        y: real(top) / real(size.height),
                        width: real(right - left) / real(size.width),
                        height: real(bottom - top) / real(size.height),
                    },
                });
            }
        }
        parts
    }

    /// Values for the shader, in the order of its `Look` structure.
    fn look(
        &self,
        part: &Part,
        place: Rect,
        view: [f32; 2],
        scale: f32,
        converts_to_srgb: f32,
    ) -> [u8; LOOK_FLOATS * 4] {
        let size = self.picture.size();
        let full = [real(size.width), real(size.height)];
        let texture = [real(part.width), real(part.height)];
        let start = [real(part.x), real(part.y)];
        let mapping = self.edit.mapping(size);
        let corner = mapping.at(part.shown.x, part.shown.y);
        let origin: [f32; 2] =
            std::array::from_fn(|i| (corner[i] * full[i] - start[i]) / texture[i]);
        let step = |along: [f32; 2], share: f32| -> [f32; 2] {
            std::array::from_fn(|i| along[i] * share * full[i] / texture[i])
        };
        let across = step(mapping.along_x, part.shown.width);
        let down = step(mapping.along_y, part.shown.height);

        let texels = |along: [f32; 2], length: f32| {
            (along[0] * texture[0]).hypot(along[1] * texture[1]) / length
        };
        let density = texels(across, place.width).max(texels(down, place.height));
        let samples = (density - 0.05).ceil().clamp(1.0, 4.0);

        let clip = |x: f32, y: f32| [x / view[0] * 2.0 - 1.0, 1.0 - y / view[1] * 2.0];
        let [left, top] = clip(place.x, place.y);
        let [right, bottom] = clip(place.x + place.width, place.y + place.height);
        let tone = self.edit.tone;
        let backdrop = match self.edit.background {
            Background::Color([red, green, blue]) => [
                f32::from(red) / 255.0,
                f32::from(green) / 255.0,
                f32::from(blue) / 255.0,
                1.0,
            ],
            Background::Original | Background::Transparent => [0.0; 4],
        };
        let [light, dark] = self.checker;
        let is_opaque = f32::from(u8::from(self.picture.pixels().is_opaque()));
        let values: [f32; LOOK_FLOATS] = [
            left,
            top,
            right,
            bottom,
            across[0],
            across[1],
            down[0],
            down[1],
            origin[0],
            origin[1],
            1.0 / texture[0],
            1.0 / texture[1],
            (tone.brightness * 2.0).exp2(),
            tone.contrast,
            tone.saturation,
            tone.warmth,
            backdrop[0],
            backdrop[1],
            backdrop[2],
            backdrop[3],
            tone.sharpness * SHARPEN_GAIN,
            samples,
            (CHECKER * scale).round(),
            converts_to_srgb,
            light[0],
            light[1],
            light[2],
            is_opaque,
            dark[0],
            dark[1],
            dark[2],
            1.0,
        ];
        let mut bytes = [0_u8; LOOK_FLOATS * 4];
        for (chunk, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *chunk = value.to_ne_bytes();
        }
        bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TileKey {
    picture: u64,
    position: [u32; 2],
    /// An edited photo is one large part that starts where the first tile does.
    size: [u32; 2],
}

struct Tile {
    texture: wgpu::Texture,
    look: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    used: bool,
    unused_frames: u8,
}

/// Graphics resources shared by all frames.
pub(crate) struct Painter {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    tiles: HashMap<TileKey, Tile>,
    visible: Vec<TileKey>,
    /// 1 when writing to the target applies the sRGB curve, otherwise 0.
    converts_to_srgb: f32,
    max_texture_edge: u32,
}

impl std::fmt::Debug for Painter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Painter")
            .field("tiles", &self.tiles.len())
            .finish_non_exhaustive()
    }
}

impl Painter {
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: TileKey,
        pixels: &Pixels,
        part: &Part,
    ) {
        if self.tiles.contains_key(&key)
            || part.width > self.max_texture_edge
            || part.height > self.max_texture_edge
        {
            return;
        }
        // Animations show many frames of the same size, one after another.
        let outdated = self
            .tiles
            .iter()
            .filter(|(old, tile)| !tile.used && old.picture != key.picture && old.size == key.size)
            .max_by_key(|(_, tile)| tile.unused_frames)
            .map(|(old, _)| *old);
        let tile = outdated
            .and_then(|old| self.tiles.remove(&old))
            .unwrap_or_else(|| self.create_tile(device, part));
        queue.write_texture(
            tile.texture.as_image_copy(),
            pixels.rgba(),
            wgpu::TexelCopyBufferLayout {
                offset: (u64::from(part.y) * u64::from(pixels.size().width) + u64::from(part.x))
                    * 4,
                bytes_per_row: Some(pixels.size().width * 4),
                rows_per_image: None,
            },
            tile.texture.size(),
        );
        self.tiles.insert(key, tile);
    }

    fn create_tile(&self, device: &wgpu::Device, part: &Part) -> Tile {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("photo"),
            size: wgpu::Extent3d {
                width: part.width,
                height: part.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let look = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("photo look"),
            size: LOOK_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("photo"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: look.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        Tile {
            texture,
            look,
            bindings,
            used: false,
            unused_frames: 0,
        }
    }
}

impl shader::Pipeline for Painter {
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("photo"),
            entries: &[
                entry(
                    0,
                    wgpu::ShaderStages::VERTEX_FRAGMENT,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    2,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("photo"),
            source: wgpu::ShaderSource::Wgsl(include_str!("photo_view.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("photo"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("photo"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("corner"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("paint"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(format.into())],
            }),
            multiview: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("photo"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });
        Self {
            pipeline,
            layout,
            sampler,
            tiles: HashMap::new(),
            visible: Vec::new(),
            converts_to_srgb: f32::from(u8::from(format.is_srgb())),
            max_texture_edge: device.limits().max_texture_dimension_2d,
        }
    }

    /// Frees old tiles while keeping recent unused textures warm up to a bounded budget.
    fn trim(&mut self) {
        let mut unused: Vec<(u8, usize, TileKey)> = Vec::new();
        let mut unused_bytes = 0_usize;
        self.tiles.retain(|key, tile| {
            if std::mem::replace(&mut tile.used, false) {
                tile.unused_frames = 0;
                return true;
            }
            tile.unused_frames = tile.unused_frames.saturating_add(1);
            if tile.unused_frames > MAX_UNUSED_FRAMES {
                return false;
            }
            let bytes = usize::try_from(key.size[0])
                .unwrap_or(usize::MAX)
                .saturating_mul(usize::try_from(key.size[1]).unwrap_or(usize::MAX))
                .saturating_mul(4);
            unused_bytes = unused_bytes.saturating_add(bytes);
            unused.push((tile.unused_frames, bytes, *key));
            true
        });
        if unused_bytes > MAX_UNUSED_BYTES {
            unused.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
            for (_, bytes, key) in unused {
                if unused_bytes <= MAX_UNUSED_BYTES {
                    break;
                }
                unused_bytes = unused_bytes.saturating_sub(bytes);
                self.tiles.remove(&key);
            }
        }
    }
}

#[cfg(test)]
mod tests;
