//! Shows one photo and keeps its neighbours ready.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use iced::futures::{StreamExt as _, stream};
use iced::task::Handle;
use iced::widget::shader;
use iced::{Element, Fill, Task};
use phocoto_core::animation::Animation;
use phocoto_core::edit::Edit;
use phocoto_core::format::Format;
use phocoto_core::live::LivePhoto;
use phocoto_core::metadata::{self, PhotoInfo};
use phocoto_core::{Cancel, Error, Size, decode};

use crate::geometry::{Camera, Zoom, real, whole};
use crate::i18n::Strings;
use crate::icon::Icon;
use crate::jobs::{self, Problem};
use crate::photo_view::{Gesture, PhotoView, Picture};
use crate::sound;
use crate::widgets::notice;

/// How long the button is held before a Live Photo plays.
pub(crate) const HOLD: Duration = Duration::from_millis(200);
/// Pictures of a movie that are later than this are left out.
const LATE: Duration = Duration::from_millis(30);
/// Slow computers show at least one picture in this time.
const LONGEST_GAP: Duration = Duration::from_millis(120);
/// How long the last picture of a movie stays.
const LAST_PICTURE: Duration = Duration::from_millis(33);
const WHEEL_STEP: f32 = 1.2;
const BUTTON_STEP: f32 = 1.5;
/// Whether a picture is animated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Motion {
    Still,
    Moving,
}

/// Pause after which a resized window counts as finished.
const SETTLE: Duration = Duration::from_millis(180);
/// Photos above this size are magnified from a slightly reduced version.
const DETAIL_PIXELS: u64 = 120_000_000;

#[derive(Debug, Clone)]
pub(crate) enum Message {
    Loaded(PathBuf, u64, Result<Arc<Loaded>, Problem>),
    DetailLoaded(PathBuf, u64, Result<Arc<Loaded>, Problem>),
    InfoLoaded(PathBuf, Result<Arc<PhotoInfo>, Problem>),
    Frame(PathBuf, Picture),
    NotAnimated(PathBuf),
    LiveFound(PathBuf, Option<LivePhoto>),
    /// Plays the movie of a Live Photo once.
    PlayLive,
    /// The button was not released since the press with this number.
    Held(u64),
    LiveFrame(u64, Picture),
    LiveEnded(u64),
    Gesture(Gesture),
    ZoomIn,
    ZoomOut,
    Fit,
    ActualSize,
    /// The window kept its size since the message with this number was sent.
    Settled(u64),
}

/// A decoded photo.
#[derive(Debug)]
pub(crate) struct Loaded {
    pub(crate) picture: Picture,
    pub(crate) full_size: Size,
    pub(crate) format: Format,
    /// The space it was decoded for.
    bounds: Option<Size>,
    /// When the file was changed for the last time.
    modified: Option<SystemTime>,
}

impl Loaded {
    /// Decodes a photo, reduced to `bounds`.
    pub(crate) fn read(
        path: &Path,
        bounds: Option<Size>,
        cancel: &Cancel,
    ) -> phocoto_core::Result<Arc<Self>> {
        // Asked first, so that a change while decoding is noticed later.
        let modified = std::fs::metadata(path)
            .and_then(|file| file.modified())
            .ok();
        let photo = decode::decode(path, bounds, cancel)?;
        // Drawings have no natural resolution, so what was rendered is the photo.
        let full_size = if photo.format == Format::Svg {
            photo.pixels.size()
        } else {
            photo.full_size
        };
        Ok(Arc::new(Self {
            picture: Picture::new(photo.pixels),
            full_size,
            format: photo.format,
            bounds,
            modified,
        }))
    }

    /// Whether decoding again for `bounds` would change nothing.
    fn suits(&self, bounds: Size) -> bool {
        self.bounds == Some(bounds)
            || (self.format != Format::Svg
                && self.picture.size() == self.full_size.fit_within(bounds))
    }

    /// Available photo pixels per original pixel.
    fn density(&self) -> f32 {
        real(self.picture.size().width) / real(self.full_size.width.max(1))
    }
}

#[derive(Debug)]
enum Slot {
    /// Number of the request, how to stop it and the space it is decoded for.
    Loading(u64, Cancel, Option<Size>),
    Ready(Arc<Loaded>),
    Failed(Problem),
}

/// An animation that is played until this is dropped.
#[derive(Debug)]
struct Playback {
    _handle: Handle,
    /// The space its pictures are made for.
    bounds: Size,
    frame: Option<Picture>,
}

/// Why the movie of a Live Photo plays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Start {
    /// It stops when the button is released.
    Held,
    /// It plays to the end.
    Once,
}

/// The movie of a Live Photo that is played until this is dropped.
#[derive(Debug)]
struct LivePlayback {
    _handle: Handle,
    id: u64,
    start: Start,
    frame: Option<Picture>,
}

impl Slot {
    fn suits(&self, bounds: Size) -> bool {
        match self {
            Self::Loading(_, _, requested) => *requested == Some(bounds),
            Self::Ready(loaded) => loaded.suits(bounds),
            Self::Failed(_) => true,
        }
    }

    fn stop(&self) {
        if let Self::Loading(_, cancel, _) = self {
            cancel.cancel();
        }
    }
}

/// The state of the photo screen.
#[derive(Debug)]
pub(crate) struct Viewer {
    path: PathBuf,
    neighbours: [Option<PathBuf>; 2],
    /// What is on screen. Stays the previous photo until the next one is ready.
    shown: Option<(PathBuf, Arc<Loaded>)>,
    cache: HashMap<PathBuf, Slot>,
    detail: Option<Slot>,
    sharpening: Option<(u64, Cancel)>,
    requests: u64,
    animation: Option<Playback>,
    non_animated: Option<PathBuf>,
    live: Option<LivePhoto>,
    playing: Option<LivePlayback>,
    /// Number of the press that can become a hold.
    pressed: Option<u64>,
    hold_timer: Option<Handle>,
    info: Option<Arc<PhotoInfo>>,
    camera: Camera,
    area: [f32; 2],
    settling: u64,
    settle_timer: Option<Handle>,
}

impl Drop for Viewer {
    fn drop(&mut self) {
        self.cancel_sharpening();
        for slot in self.cache.values().chain(&self.detail) {
            slot.stop();
        }
    }
}

impl Viewer {
    /// Opens a photo in an area of the given size in physical pixels.
    pub(crate) fn new(path: PathBuf, area: [f32; 2]) -> (Self, Task<Message>) {
        let mut viewer = Self {
            path: path.clone(),
            neighbours: [None, None],
            shown: None,
            cache: HashMap::new(),
            detail: None,
            sharpening: None,
            requests: 0,
            animation: None,
            non_animated: None,
            live: None,
            playing: None,
            pressed: None,
            hold_timer: None,
            info: None,
            camera: Camera::default(),
            area,
            settling: 0,
            settle_timer: None,
        };
        let task = viewer.go_to(path, [None, None]);
        (viewer, task)
    }

    const fn next_request(&mut self) -> u64 {
        self.requests += 1;
        self.requests
    }

    fn cancel_sharpening(&mut self) {
        if let Some((_, cancel)) = self.sharpening.take() {
            cancel.cancel();
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn info(&self) -> Option<&PhotoInfo> {
        self.info.as_deref()
    }

    /// The current photo once it is decoded.
    pub(crate) fn loaded(&self) -> Option<&Arc<Loaded>> {
        match self.cache.get(&self.path) {
            Some(Slot::Ready(loaded)) => Some(loaded),
            _ => None,
        }
    }

    pub(crate) fn problem(&self) -> Option<&Problem> {
        match self.cache.get(&self.path) {
            Some(Slot::Failed(problem)) => Some(problem),
            _ => None,
        }
    }

    /// Shows another photo.
    pub(crate) fn go_to(
        &mut self,
        path: PathBuf,
        neighbours: [Option<PathBuf>; 2],
    ) -> Task<Message> {
        self.path = path;
        self.camera = Camera::default();
        self.stop_animation();
        self.non_animated = None;
        self.forget_live();
        self.drop_detail();
        self.cancel_sharpening();
        self.info = None;
        let task = self.set_neighbours(neighbours);
        Task::batch([self.request(self.path.clone()), self.present(), task])
    }

    /// Tells which photos are likely to be opened next.
    pub(crate) fn set_neighbours(&mut self, neighbours: [Option<PathBuf>; 2]) -> Task<Message> {
        self.neighbours = neighbours;
        let keep = |path: &PathBuf| {
            *path == self.path || self.neighbours.iter().flatten().any(|near| near == path)
        };
        self.cache.retain(|path, slot| {
            let keep = keep(path);
            if !keep {
                slot.stop();
            }
            keep
        });
        self.prefetch()
    }

    /// Decodes the current photo again after its file has changed.
    pub(crate) fn reload(&mut self) -> Task<Message> {
        self.cancel_sharpening();
        if let Some(slot) = self.cache.remove(&self.path) {
            slot.stop();
        }
        self.shown = None;
        self.go_to(self.path.clone(), self.neighbours.clone())
    }

    /// Neighbours wait for the current photo, so that they never slow it down.
    fn prefetch(&mut self) -> Task<Message> {
        if self.loaded().is_none() {
            return Task::none();
        }
        let paths: Vec<PathBuf> = self.neighbours.iter().flatten().cloned().collect();
        Task::batch(paths.into_iter().map(|path| self.request(path)))
    }

    /// Reads photos again that were changed by another program.
    pub(crate) fn refresh(
        &mut self,
        modified: impl Fn(&Path) -> Option<SystemTime>,
    ) -> Task<Message> {
        self.cache.retain(|path, slot| match slot {
            Slot::Ready(loaded) => modified(path).is_none_or(|now| loaded.modified == Some(now)),
            Slot::Loading(..) | Slot::Failed(_) => true,
        });
        if self.cache.contains_key(&self.path) {
            return self.prefetch();
        }
        self.stop_animation();
        self.non_animated = None;
        self.forget_live();
        self.drop_detail();
        self.cancel_sharpening();
        self.info = None;
        self.request(self.path.clone())
    }

    fn request(&mut self, path: PathBuf) -> Task<Message> {
        if self.cache.contains_key(&path) {
            return Task::none();
        }
        let id = self.next_request();
        let cancel = Cancel::default();
        let slot = Slot::Loading(id, cancel.clone(), Some(self.bounds()));
        self.cache.insert(path.clone(), slot);
        self.read(path, id, cancel)
    }

    fn read(&self, path: PathBuf, id: u64, cancel: Cancel) -> Task<Message> {
        let bounds = self.bounds();
        let file = path.clone();
        jobs::run(move || Loaded::read(&file, Some(bounds), &cancel))
            .map(move |result| Message::Loaded(path.clone(), id, result))
    }

    fn bounds(&self) -> Size {
        let [width, height] = self.area.map(|length| whole(length).max(1));
        Size::new(width, height)
    }

    /// Puts the current photo on screen when it is decoded.
    fn present(&mut self) -> Task<Message> {
        let Some(loaded) = self.loaded().cloned() else {
            return Task::none();
        };
        self.shown = Some((self.path.clone(), Arc::clone(&loaded)));
        Task::batch([
            self.play(&loaded),
            self.find_live(loaded.format),
            self.read_info(),
            self.prefetch(),
        ])
    }

    fn find_live(&self, format: Format) -> Task<Message> {
        if self.live.is_some() {
            return Task::none();
        }
        let path = self.path.clone();
        let file = path.clone();
        jobs::run(move || Ok(LivePhoto::find(&file, format)))
            .map(move |found| Message::LiveFound(path.clone(), found.ok().flatten()))
    }

    fn read_info(&self) -> Task<Message> {
        if self.info.is_some() {
            return Task::none();
        }
        let path = self.path.clone();
        let file = path.clone();
        jobs::run(move || metadata::read(&file).map(Arc::new))
            .map(move |result| Message::InfoLoaded(path.clone(), result))
    }

    /// Starts an animated picture.
    fn play(&mut self, loaded: &Loaded) -> Task<Message> {
        let animated = matches!(loaded.format, Format::Gif | Format::WebP | Format::Png);
        if !animated
            || self.animation.is_some()
            || self.non_animated.as_deref() == Some(self.path.as_path())
        {
            return Task::none();
        }
        let (path, format, bounds) = (self.path.clone(), loaded.format, self.bounds());
        let frames = jobs::produce(move |send| {
            let Ok(Some(animation)) = Animation::open(&path, format, bounds) else {
                let _ = send(Message::NotAnimated(path));
                return;
            };
            let mut due = Instant::now();
            while let Some(frame) = animation.next_frame() {
                std::thread::sleep(due.saturating_duration_since(Instant::now()));
                due = Instant::now().max(due) + frame.delay;
                let picture = Picture::new(frame.pixels);
                if !send(Message::Frame(path.clone(), picture)) {
                    return;
                }
            }
        });
        let (task, handle) = Task::stream(frames).abortable();
        self.animation = Some(Playback {
            _handle: handle.abort_on_drop(),
            bounds,
            frame: None,
        });
        task
    }

    fn stop_animation(&mut self) {
        self.animation = None;
    }

    /// Plays the movie of a Live Photo. A running one goes on.
    fn play_live(&mut self, start: Start) -> Task<Message> {
        let (Some(live), Some(size), None) = (&self.live, self.full_size(), &self.playing) else {
            return Task::none();
        };
        let live = live.clone();
        let bounds = if self.is_fitted() {
            self.bounds()
        } else {
            size
        };
        let id = self.next_request();
        let frames = jobs::produce(move |send| {
            play_movie(&live, size, bounds, &mut |picture| {
                send(Message::LiveFrame(id, picture))
            });
        });
        let end = stream::once(async move { Message::LiveEnded(id) });
        let (task, handle) = Task::stream(frames.chain(end)).abortable();
        self.playing = Some(LivePlayback {
            _handle: handle.abort_on_drop(),
            id,
            start,
            frame: None,
        });
        task
    }

    /// Goes back to the photo.
    pub(crate) fn stop_live(&mut self) {
        self.playing = None;
        self.pressed = None;
        let _ = self.hold_timer.take();
    }

    /// Updates the display area in physical pixels and schedules a debounced sharpen.
    pub(crate) fn set_area(&mut self, area: [f32; 2]) -> Task<Message> {
        if (self.area[0] - area[0]).abs() < 0.5 && (self.area[1] - area[1]).abs() < 0.5 {
            return Task::none();
        }
        self.area = area;
        self.settling += 1;
        let number = self.settling;
        let (task, handle) = jobs::after(SETTLE)
            .map(move |()| Message::Settled(number))
            .abortable();
        let _ = self.settle_timer.replace(handle.abort_on_drop());
        task
    }

    fn forget_live(&mut self) {
        self.stop_live();
        self.live = None;
    }

    fn drop_detail(&mut self) {
        if let Some(slot) = self.detail.take() {
            slot.stop();
        }
    }

    pub(crate) fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Loaded(path, id, result) => self.store(path, id, result),
            Message::DetailLoaded(path, id, result) => {
                let is_expected = matches!(
                    &self.detail,
                    Some(Slot::Loading(expected, ..)) if *expected == id
                );
                if path == self.path && is_expected {
                    self.detail = result.ok().map(Slot::Ready);
                }
                Task::none()
            }
            Message::InfoLoaded(path, result) => {
                if path == self.path {
                    self.info = result.ok();
                }
                Task::none()
            }
            Message::Frame(path, picture) => {
                if let Some(playback) = self.animation.as_mut()
                    && path == self.path
                {
                    playback.frame = Some(picture);
                }
                Task::none()
            }
            Message::NotAnimated(path) => {
                if path == self.path {
                    self.animation = None;
                    self.non_animated = Some(path);
                }
                Task::none()
            }
            Message::LiveFound(path, live) => {
                if path == self.path {
                    self.live = live;
                }
                Task::none()
            }
            Message::PlayLive => self.play_live(Start::Once),
            Message::Held(number) if self.pressed == Some(number) && self.is_fitted() => {
                let _ = self.hold_timer.take();
                self.play_live(Start::Held)
            }
            Message::LiveFrame(id, picture) => {
                if let Some(playing) = &mut self.playing
                    && playing.id == id
                {
                    playing.frame = Some(picture);
                }
                Task::none()
            }
            Message::LiveEnded(id) => {
                if let Some(ended) = self.playing.take_if(|playing| playing.id == id)
                    && ended.frame.is_none()
                {
                    // The movie is gone or damaged.
                    self.live = None;
                }
                Task::none()
            }
            Message::Gesture(gesture) => self.react(gesture),
            Message::ZoomIn => self.zoom(BUTTON_STEP),
            Message::ZoomOut => self.zoom(1.0 / BUTTON_STEP),
            Message::Fit => {
                self.camera = Camera::default();
                self.drop_detail();
                Task::none()
            }
            Message::ActualSize => self.zoom_to(1.0, self.middle()),
            Message::Settled(number) if number == self.settling => {
                let _ = self.settle_timer.take();
                self.sharpen()
            }
            Message::Held(_) | Message::Settled(_) => Task::none(),
        }
    }

    fn store(
        &mut self,
        path: PathBuf,
        id: u64,
        result: Result<Arc<Loaded>, Problem>,
    ) -> Task<Message> {
        let is_loading = matches!(
            self.cache.get(&path),
            Some(Slot::Loading(expected, ..)) if *expected == id
        );
        let is_sharpening = path == self.path
            && self
                .sharpening
                .as_ref()
                .is_some_and(|(expected, _)| *expected == id);
        if !is_loading && !is_sharpening {
            return Task::none();
        }
        if is_sharpening {
            self.sharpening = None;
        }
        let slot = match result {
            Ok(loaded) => Slot::Ready(loaded),
            Err(problem) if matches!(*problem, Error::Cancelled) => return Task::none(),
            // The picture on screen is only less sharp than it could be.
            Err(_) if is_sharpening => return self.prefetch(),
            Err(problem) => Slot::Failed(problem),
        };
        let current = path == self.path;
        self.cache.insert(path, slot);
        if !current {
            return Task::none();
        }
        if self.problem().is_some() {
            self.shown = None;
            return self.prefetch();
        }
        self.present()
    }

    fn react(&mut self, gesture: Gesture) -> Task<Message> {
        match gesture {
            Gesture::Wheel { steps, cursor } => {
                let factor = WHEEL_STEP.powf(steps.clamp(-3.0, 3.0));
                self.zoom_at(factor, cursor)
            }
            Gesture::Drag(distance) => {
                if let Some(size) = self.full_size() {
                    self.camera = self.camera.moved(size, self.area, distance);
                }
                Task::none()
            }
            Gesture::Press => {
                if self.live.is_none() {
                    return Task::none();
                }
                let number = self.next_request();
                self.pressed = Some(number);
                let (task, handle) = jobs::after(HOLD)
                    .map(move |()| Message::Held(number))
                    .abortable();
                let _ = self.hold_timer.replace(handle.abort_on_drop());
                task
            }
            Gesture::Release => {
                self.pressed = None;
                let _ = self.hold_timer.take();
                self.playing.take_if(|playing| playing.start == Start::Held);
                Task::none()
            }
            Gesture::DoubleClick(cursor) => {
                if self.camera.zoom == Zoom::Fit {
                    self.zoom_to(1.0, cursor)
                } else {
                    self.update(Message::Fit)
                }
            }
            Gesture::Area(area) => self.set_area(area),
        }
    }

    /// Decodes again what the window needs in a different size.
    fn sharpen(&mut self) -> Task<Message> {
        let bounds = self.bounds();
        self.cancel_sharpening();
        self.cache.retain(|path, slot| {
            let keep =
                slot.suits(bounds) || (*path == self.path && !matches!(slot, Slot::Loading(..)));
            if !keep {
                slot.stop();
            }
            keep
        });
        let animation = self.adjust_animation(bounds);
        let photo = match self.cache.get(&self.path) {
            None => self.request(self.path.clone()),
            Some(slot) if slot.suits(bounds) => self.prefetch(),
            Some(_) => {
                let id = self.next_request();
                let cancel = Cancel::default();
                self.sharpening = Some((id, cancel.clone()));
                self.read(self.path.clone(), id, cancel)
            }
        };
        Task::batch([animation, photo])
    }

    /// Plays an animation again if its pictures have the wrong size.
    fn adjust_animation(&mut self, bounds: Size) -> Task<Message> {
        let (Some(playback), Some(loaded)) = (&self.animation, self.loaded().cloned()) else {
            return Task::none();
        };
        let size = |bounds| loaded.full_size.fit_within(bounds);
        if size(playback.bounds) == size(bounds) {
            return Task::none();
        }
        self.stop_animation();
        self.play(&loaded)
    }

    fn full_size(&self) -> Option<Size> {
        self.loaded().map(|loaded| loaded.full_size)
    }

    fn middle(&self) -> [f32; 2] {
        self.area.map(|length| length / 2.0)
    }

    fn zoom(&mut self, factor: f32) -> Task<Message> {
        self.zoom_at(factor, self.middle())
    }

    fn zoom_to(&mut self, scale: f32, cursor: [f32; 2]) -> Task<Message> {
        let Some(size) = self.full_size() else {
            return Task::none();
        };
        self.zoom_at(scale / self.camera.scale(size, self.area), cursor)
    }

    fn zoom_at(&mut self, factor: f32, cursor: [f32; 2]) -> Task<Message> {
        let Some(loaded) = self.loaded().cloned() else {
            return Task::none();
        };
        self.camera = self
            .camera
            .zoomed(loaded.full_size, self.area, cursor, factor);
        if self.camera.zoom == Zoom::Fit {
            self.drop_detail();
            return Task::none();
        }
        let scale = self.camera.scale(loaded.full_size, self.area);
        let sharp = loaded.density() >= 1.0 || scale <= loaded.density() * 1.01;
        if sharp || self.detail.is_some() || self.animation_frame().is_some() {
            return Task::none();
        }
        let id = self.next_request();
        let cancel = Cancel::default();
        let bounds = detail_bounds(loaded.full_size);
        self.detail = Some(Slot::Loading(id, cancel.clone(), bounds));
        let path = self.path.clone();
        let file = path.clone();
        jobs::run(move || Loaded::read(&file, bounds, &cancel))
            .map(move |result| Message::DetailLoaded(path.clone(), id, result))
    }

    pub(crate) fn motion(&self) -> Motion {
        if self.animation_frame().is_some() {
            Motion::Moving
        } else {
            Motion::Still
        }
    }

    pub(crate) fn animation_frame(&self) -> Option<&Picture> {
        self.animation.as_ref()?.frame.as_ref()
    }

    /// Whether the movie of a Live Photo is shown. `None` for other photos.
    pub(crate) fn live(&self) -> Option<Motion> {
        self.live.as_ref()?;
        Some(if self.live_frame().is_some() {
            Motion::Moving
        } else {
            Motion::Still
        })
    }

    fn live_frame(&self) -> Option<&Picture> {
        self.playing.as_ref()?.frame.as_ref()
    }

    /// Screen pixels per photo pixel, for display.
    pub(crate) fn scale(&self) -> Option<f32> {
        Some(self.camera.scale(self.full_size()?, self.area))
    }

    pub(crate) fn is_fitted(&self) -> bool {
        self.camera.zoom == Zoom::Fit
    }

    pub(crate) fn view<'a>(
        &'a self,
        strings: &'static Strings,
        scale_factor: f32,
        checker: [[f32; 3]; 2],
    ) -> Element<'a, Message> {
        if let Some(problem) = self.problem() {
            let (title, help) = strings.problem(problem);
            return notice(Icon::CircleAlert, title, help);
        }
        let Some((path, loaded)) = &self.shown else {
            return notice(Icon::Clock, strings.loading, "");
        };
        let frame = self.live_frame().or_else(|| self.animation_frame());
        let picture = match (&self.detail, frame) {
            _ if *path != self.path => &loaded.picture,
            (_, Some(frame)) => frame,
            (Some(Slot::Ready(detail)), None) => &detail.picture,
            _ => &loaded.picture,
        };
        let view = PhotoView {
            picture: picture.clone(),
            size: loaded.full_size,
            camera: self.camera,
            edit: Edit::default(),
            scale_factor,
            checker,
        };
        Element::from(shader(view).width(Fill).height(Fill)).map(Message::Gesture)
    }
}

/// Sends the pictures of a movie at the right time, until one is not wanted.
fn play_movie(live: &LivePhoto, size: Size, bounds: Size, show: &mut dyn FnMut(Picture) -> bool) {
    let Ok(playback) = live.play() else {
        return;
    };
    let mut sound = None;
    let mut start = Instant::now();
    let mut shown = start;
    while let Some(frame) = playback.next_frame() {
        if sound.is_none() {
            // Decoding the first picture takes a moment that must not count.
            start = Instant::now();
            sound = Some(sound::play(live.clone(), start));
        }
        let due = start + frame.time();
        if due.elapsed() > LATE && shown.elapsed() < LONGEST_GAP {
            continue;
        }
        let Ok(pixels) = frame.pixels(size, bounds) else {
            return;
        };
        std::thread::sleep(due.saturating_duration_since(Instant::now()));
        if !show(Picture::new(pixels)) {
            return;
        }
        shown = Instant::now();
    }
    std::thread::sleep(LAST_PICTURE);
    if let Some(sound) = sound {
        sound.finish();
    }
}

/// Limits the memory needed to magnify gigantic photos.
fn detail_bounds(full: Size) -> Option<Size> {
    if full.area() <= DETAIL_PIXELS {
        return None;
    }
    let area = real(full.width) * real(full.height);
    let edge = (real(whole(120_000_000.0)) / area).sqrt() * real(full.width.max(full.height));
    Some(Size::new(whole(edge), whole(edge)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn photo(folder: &Path, name: &str, width: u32) -> PathBuf {
        let path = folder.join(name);
        let svg =
            format!(r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="100"/>"#);
        std::fs::write(&path, svg).expect("writable");
        path
    }

    fn deliver(viewer: &mut Viewer, path: &Path) {
        let id = match viewer.cache.get(path) {
            Some(Slot::Loading(id, ..)) => *id,
            _ => viewer.sharpening.as_ref().map_or(0, |(id, _)| *id),
        };
        let loaded = Loaded::read(path, Some(viewer.bounds()), &Cancel::default());
        let _ = viewer.update(Message::Loaded(
            path.to_path_buf(),
            id,
            loaded.map_err(Arc::new),
        ));
    }

    #[test]
    fn going_on_should_keep_the_old_photo_until_the_next_is_ready() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let first = photo(folder.path(), "1.svg", 100);
        let second = photo(folder.path(), "2.svg", 200);
        let (mut viewer, _) = Viewer::new(first.clone(), [400.0, 400.0]);
        deliver(&mut viewer, &first);
        let _ = viewer.go_to(second.clone(), [Some(first.clone()), None]);
        let during = viewer.shown.as_ref().map(|(path, _)| path.clone());
        deliver(&mut viewer, &second);
        let after = viewer.shown.as_ref().map(|(path, _)| path.clone());
        assert_eq!((during, after), (Some(first), Some(second)), "no flicker");
    }

    #[test]
    fn results_of_distant_photos_should_be_dropped() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let first = photo(folder.path(), "1.svg", 100);
        let second = photo(folder.path(), "2.svg", 200);
        let (mut viewer, _) = Viewer::new(first.clone(), [400.0, 400.0]);
        let _ = viewer.go_to(second, [None, None]);
        deliver(&mut viewer, &first);
        assert!(
            !viewer.cache.contains_key(&first),
            "memory is only used for the current photo and its neighbours"
        );
    }

    #[test]
    fn a_broken_photo_should_show_a_problem() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let path = folder.path().join("broken.png");
        std::fs::write(&path, b"\x89PNG\r\n\x1a\nnonsense").expect("writable");
        let (mut viewer, _) = Viewer::new(path.clone(), [400.0, 400.0]);
        deliver(&mut viewer, &path);
        assert!(
            viewer.problem().is_some() && viewer.shown.is_none(),
            "an explanation instead of the previous photo"
        );
    }

    #[test]
    fn detail_bounds_should_limit_gigantic_photos() {
        let full = Size::new(40_000, 12_000);
        let reduced = full.fit_within(detail_bounds(full).expect("reduced"));
        assert!(
            (110_000_000..=125_000_000).contains(&reduced.area()),
            "{reduced:?}"
        );
    }

    #[test]
    fn stale_sharpen_result_should_not_overwrite_newer_decode() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let first = photo(folder.path(), "1.svg", 200);
        let neighbour = photo(folder.path(), "2.svg", 200);
        let (mut viewer, _) = Viewer::new(first.clone(), [400.0, 400.0]);
        deliver(&mut viewer, &first);
        let _ = viewer.set_neighbours([None, Some(neighbour.clone())]);
        let neighbour_cancel = match viewer.cache.get(&neighbour) {
            Some(Slot::Loading(_, cancel, _)) => cancel.clone(),
            other => panic!("expected loading neighbour, got {other:?}"),
        };

        viewer.area = [600.0, 600.0];
        let _ = viewer.sharpen();
        let (first_id, first_cancel) = viewer.sharpening.clone().expect("first sharpen");
        let stale =
            Loaded::read(&first, Some(Size::new(600, 600)), &Cancel::default()).map_err(Arc::new);

        viewer.area = [800.0, 800.0];
        let _ = viewer.sharpen();
        let (second_id, _) = viewer.sharpening.clone().expect("second sharpen");
        let fresh =
            Loaded::read(&first, Some(Size::new(800, 800)), &Cancel::default()).map_err(Arc::new);

        let _ = viewer.update(Message::Loaded(first.clone(), second_id, fresh));
        let _ = viewer.update(Message::Loaded(first.clone(), first_id, stale));

        assert!(
            neighbour_cancel.is_cancelled()
                && first_cancel.is_cancelled()
                && viewer.loaded().expect("loaded").picture.size().width == 800,
            "superseded sharpen and neighbour decodes are cancelled and ignored"
        );
    }

    #[test]
    fn a_window_that_grows_while_a_photo_loads_should_show_it_sharp() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let path = folder.path().join("a.ppm");
        let mut picture = b"P6 900 600 255\n".to_vec();
        picture.resize(picture.len() + 900 * 600 * 3, 90);
        std::fs::write(&path, picture).expect("writable");
        let (mut viewer, _) = Viewer::new(path.clone(), [300.0, 300.0]);
        let small = Loaded::read(&path, Some(viewer.bounds()), &Cancel::default());
        let Some(Slot::Loading(id, ..)) = viewer.cache.get(&path) else {
            panic!("the photo is loading");
        };
        let early = Message::Loaded(path.clone(), *id, small.map_err(Arc::new));
        let _ = viewer.react(Gesture::Area([600.0, 600.0]));
        let _ = viewer.update(Message::Settled(viewer.settling));
        let _ = viewer.update(early);
        deliver(&mut viewer, &path);
        assert_eq!(
            viewer.loaded().map(|loaded| loaded.picture.size()),
            Some(Size::new(600, 400)),
            "decoded for the window as it is now"
        );
    }

    #[test]
    fn a_stale_detail_should_not_replace_the_one_that_is_loading() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let path = folder.path().join("a.ppm");
        let mut picture = b"P6 900 600 255\n".to_vec();
        picture.resize(picture.len() + 900 * 600 * 3, 90);
        std::fs::write(&path, picture).expect("writable");
        let (mut viewer, _) = Viewer::new(path.clone(), [300.0, 300.0]);
        deliver(&mut viewer, &path);
        let _ = viewer.update(Message::ActualSize);
        let Some(Slot::Loading(first, ..)) = viewer.detail else {
            panic!("the first detail is loading");
        };
        let _ = viewer.update(Message::Fit);
        let _ = viewer.update(Message::ActualSize);
        let cancelled = Err(Arc::new(Error::Cancelled));
        let _ = viewer.update(Message::DetailLoaded(path, first, cancelled));
        assert!(
            matches!(viewer.detail, Some(Slot::Loading(..))),
            "still waits for the second one"
        );
    }

    #[test]
    fn a_photo_should_stay_when_it_cannot_be_read_again() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let path = folder.path().join("a.ppm");
        let mut picture = b"P6 900 600 255\n".to_vec();
        picture.resize(picture.len() + 900 * 600 * 3, 90);
        std::fs::write(&path, picture).expect("writable");
        let (mut viewer, _) = Viewer::new(path.clone(), [300.0, 300.0]);
        deliver(&mut viewer, &path);
        let _ = viewer.react(Gesture::Area([600.0, 600.0]));
        let _ = viewer.update(Message::Settled(viewer.settling));
        std::fs::remove_file(&path).expect("own file");
        deliver(&mut viewer, &path);
        assert!(
            viewer.problem().is_none() && viewer.shown.is_some(),
            "the picture on screen is still good"
        );
    }
}
