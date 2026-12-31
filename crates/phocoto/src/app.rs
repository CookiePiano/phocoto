//! Connects all screens.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use iced::keyboard::{self, Key, key::Named};
use iced::task::Handle;
use iced::theme::Mode;
use iced::widget::{button, center, column, container, hover, opaque, row, space, stack, text};
use iced::{Bottom, Center, Element, Fill, Size as Extent, Subscription, Task, Theme, window};
use phocoto_core::edit::Edit;
use phocoto_core::export::{self, Job, Target};
use phocoto_core::folder;
use phocoto_core::matting::Remover;
use phocoto_core::{Cancel, Error, platform};

use crate::editor::{self, Editor, Progress};
use crate::gallery::{self, Gallery};
use crate::i18n::{Language, Strings, file_size};
use crate::icon::{Icon, icon};
use crate::jobs::{self, Problem};
use crate::settings::{Appearance, Settings};
use crate::sidebar::{self, Sidebar};
use crate::style::{self, Activity};
use crate::viewer::Loaded;
use crate::viewer::{self, Viewer};
use crate::widgets::{
    Input, divider, filler, gate, heading, hint, icon_button, icon_toggle, labelled, separator,
    wide,
};

const TOP_BAR: f32 = 52.0;
const BOTTOM_BAR: f32 = 46.0;
const INFO_PANEL: f32 = 280.0;
const TOAST_TIME: Duration = Duration::from_secs(4);

/// What the user wants to do next, delayed by a question.
#[derive(Debug, Clone)]
pub(crate) enum Next {
    CloseEditor,
    Open(PathBuf),
    Quit,
}

#[derive(Debug, Clone)]
pub(crate) enum Message {
    WindowOpened(window::Id),
    WindowResized(Extent),
    ScaleFactor(f32),
    WindowFocused,
    CloseRequested,
    SystemTheme(Mode),
    Key(keyboard::Key, keyboard::key::Physical, keyboard::Modifiers),
    OpenPath(PathBuf),
    ChooseFolder,
    Gallery(gallery::Message),
    Sidebar(sidebar::Message),
    Viewer(viewer::Message),
    Editor(editor::Message),
    ShowSidebar,
    ShowGallery,
    Previous,
    Next,
    ToggleInfo,
    ToggleFullscreen,
    StartEditing,
    /// Starts editing with a quarter turn.
    StartTurned,
    AskTrash,
    Trash,
    Trashed(PathBuf, Result<(), Problem>),
    Replace,
    Saved(u64, Result<PathBuf, Problem>),
    Discard(Next),
    CloseDialog,
    ToastExpired(u64),
    SetLanguage(Language),
    SetAppearance(Appearance),
    /// Clicks that must not reach what is below.
    Ignored,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Screen {
    Welcome,
    Gallery,
    Settings,
    Photo,
}

#[derive(Debug, Clone)]
enum Dialog {
    Trash(PathBuf),
    Replace,
    Discard(Next),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowMode {
    Normal,
    Fullscreen,
}

/// The whole application.
#[derive(Debug)]
pub(crate) struct App {
    settings: Settings,
    settings_file: Option<PathBuf>,
    language: Language,
    system_theme: Mode,
    window: Option<window::Id>,
    window_size: Extent,
    window_mode: WindowMode,
    scale_factor: f32,
    screen: Screen,
    gallery: Gallery,
    sidebar: Sidebar,
    viewer: Option<Viewer>,
    shows_info: bool,
    editor: Option<Editor>,
    saving: Option<(u64, Cancel)>,
    saves: u64,
    trashing: Option<PathBuf>,
    remover: Option<Arc<Remover>>,
    dialog: Option<Dialog>,
    toast: Option<(u64, String)>,
    toasts: u64,
    toast_timer: Option<Handle>,
}

impl App {
    /// Starts with the folder or photo from the command line, if any.
    pub(crate) fn new(
        settings: Settings,
        settings_file: Option<PathBuf>,
        target: Option<PathBuf>,
    ) -> (Self, Task<Message>) {
        let language = settings.language.unwrap_or_else(Language::of_system);
        let [width, height] = settings.window;
        let mut app = Self {
            gallery: Gallery::new(settings.sort, settings.cell),
            language,
            system_theme: Mode::None,
            window: None,
            window_size: Extent::new(width, height),
            window_mode: WindowMode::Normal,
            scale_factor: 1.0,
            screen: if settings.language.is_some() {
                Screen::Gallery
            } else {
                Screen::Welcome
            },
            settings,
            settings_file,
            sidebar: Sidebar::default(),
            viewer: None,
            shows_info: false,
            editor: None,
            saving: None,
            saves: 0,
            trashing: None,
            remover: Remover::locate().map(Arc::new),
            dialog: None,
            toast: None,
            toasts: 0,
            toast_timer: None,
        };
        let open = match target {
            Some(path) => app.open_path(&path),
            None if app.screen == Screen::Gallery => {
                let folder = app
                    .settings
                    .last_folder
                    .clone()
                    .filter(|folder| folder.is_dir())
                    .or_else(platform::pictures_folder);
                folder.map_or_else(Task::none, |folder| app.open_folder(folder))
            }
            None => Task::none(),
        };
        let theme = iced::system::theme().map(Message::SystemTheme);
        (app, Task::batch([open, theme]))
    }

    pub(crate) fn title(&self) -> String {
        match (&self.screen, &self.viewer) {
            (Screen::Photo, Some(viewer)) => window_title(&folder::display_name(viewer.path())),
            _ => "Phocoto".to_owned(),
        }
    }

    pub(crate) fn theme(&self) -> Theme {
        style::theme(match self.settings.appearance {
            Appearance::System => self.system_theme,
            Appearance::Light => Mode::Light,
            Appearance::Dark => Mode::Dark,
        })
    }

    pub(crate) fn subscription(_app: &Self) -> Subscription<Message> {
        Subscription::batch([
            iced::event::listen_with(|event, status, id| match event {
                iced::Event::Window(event) => match event {
                    window::Event::Opened { .. } => Some(Message::WindowOpened(id)),
                    window::Event::Resized(size) => Some(Message::WindowResized(size)),
                    window::Event::Rescaled(factor) => Some(Message::ScaleFactor(factor)),
                    window::Event::Focused => Some(Message::WindowFocused),
                    window::Event::CloseRequested => Some(Message::CloseRequested),
                    window::Event::FileDropped(path) => Some(Message::OpenPath(path)),
                    _ => None,
                },
                iced::Event::Keyboard(keyboard::Event::KeyPressed {
                    key,
                    physical_key,
                    modifiers,
                    ..
                }) if status == iced::event::Status::Ignored => {
                    Some(Message::Key(key, physical_key, modifiers))
                }
                _ => None,
            }),
            iced::system::theme_changes().map(Message::SystemTheme),
        ])
    }

    const fn strings(&self) -> &'static Strings {
        self.language.strings()
    }

    pub(crate) fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::WindowOpened(id) => {
                self.window = Some(id);
                window::scale_factor(id).map(Message::ScaleFactor)
            }
            Message::WindowResized(size) => {
                self.window_size = size;
                self.arrange()
            }
            Message::ScaleFactor(factor) => {
                self.scale_factor = factor;
                self.arrange()
            }
            Message::WindowFocused => Task::batch([
                self.gallery.refresh().map(Message::Gallery),
                self.sidebar.refresh().map(Message::Sidebar),
            ]),
            Message::CloseRequested => self.leave(Next::Quit),
            Message::SystemTheme(mode) => {
                self.system_theme = mode;
                Task::none()
            }
            Message::Key(key, physical, modifiers) => self.press(&key, physical, modifiers),
            Message::OpenPath(path) => self.leave(Next::Open(path)),
            Message::ChooseFolder => self.choose_folder(),
            Message::Gallery(message) => self.update_gallery(message),
            Message::Sidebar(message) => self.update_sidebar(message),
            Message::Viewer(message) => self.with_viewer(|viewer| viewer.update(message)),
            Message::Editor(message) => self.update_editor(message),
            Message::ShowSidebar => {
                self.settings.sidebar = true;
                self.save_settings();
                self.arrange()
            }
            Message::ShowGallery => self.show_gallery(),
            Message::Previous => self.browse(-1),
            Message::Next => self.browse(1),
            Message::ToggleInfo => {
                self.shows_info = !self.shows_info;
                self.sync_viewer_area()
            }
            Message::ToggleFullscreen => self.toggle_fullscreen(),
            Message::StartEditing => self.start_editing(Edit::default()),
            Message::StartTurned => self.start_editing(Edit::default().turned_right()),
            Message::AskTrash => {
                if self.trashing.is_none()
                    && let Some(viewer) = &self.viewer
                {
                    self.dialog = Some(Dialog::Trash(viewer.path().to_path_buf()));
                }
                Task::none()
            }
            Message::Trash => self.trash(),
            Message::Trashed(path, result) => self.finish_trash(&path, result),
            Message::Replace => {
                self.dialog = None;
                self.save(Target::Replace)
            }
            Message::Saved(id, result) => self.finish_saving(id, result),
            Message::Discard(next) => {
                self.dialog = None;
                self.cancel_saving();
                self.editor = None;
                self.leave(next)
            }
            Message::CloseDialog => {
                self.dialog = None;
                Task::none()
            }
            Message::ToastExpired(number) => {
                if self
                    .toast
                    .as_ref()
                    .is_some_and(|(shown, _)| *shown == number)
                {
                    self.toast = None;
                    let _ = self.toast_timer.take();
                }
                Task::none()
            }
            Message::SetLanguage(language) => {
                self.language = language;
                if self.screen != Screen::Welcome {
                    self.settings.language = Some(language);
                    self.save_settings();
                }
                Task::none()
            }
            Message::SetAppearance(appearance) => {
                self.settings.appearance = appearance;
                self.save_settings();
                Task::none()
            }
            Message::Ignored => Task::none(),
        }
    }

    fn save_settings(&self) {
        if let Some(file) = &self.settings_file {
            // The app works without saved settings, for example on a full disk.
            let _ = self.settings.save(file);
        }
    }

    /// Tells the gallery and viewer how much space they have.
    fn arrange(&mut self) -> Task<Message> {
        let side = if self.settings.sidebar {
            sidebar::WIDTH
        } else {
            0.0
        };
        let area = Extent::new(
            (self.window_size.width - side).max(1.0),
            self.window_size.height,
        );
        Task::batch([
            self.gallery
                .resize(area, self.scale_factor)
                .map(Message::Gallery),
            self.sync_viewer_area(),
        ])
    }

    fn sync_viewer_area(&mut self) -> Task<Message> {
        let area = self.photo_area();
        self.with_viewer(|viewer| viewer.set_area(area))
    }

    /// The area of a photo without panels, in physical pixels.
    fn photo_area(&self) -> [f32; 2] {
        let (side, bars) = match self.window_mode {
            WindowMode::Normal => (
                if self.shows_info {
                    INFO_PANEL + 1.0
                } else {
                    0.0
                },
                TOP_BAR + BOTTOM_BAR + 2.0,
            ),
            WindowMode::Fullscreen => (0.0, 0.0),
        };
        [
            (self.window_size.width - side).max(1.0) * self.scale_factor,
            (self.window_size.height - bars).max(1.0) * self.scale_factor,
        ]
    }

    fn open_path(&mut self, path: &Path) -> Task<Message> {
        let Ok(path) = std::path::absolute(path) else {
            return Task::none();
        };
        if path.is_dir() {
            return self.open_folder(path);
        }
        let folder = path.parent().map(Path::to_path_buf);
        if let Some(folder) = &folder {
            self.settings.language = Some(self.language);
            self.settings.visit(folder);
            self.save_settings();
        }
        let photo = self.open_photo(path);
        let list = match folder {
            Some(folder) if self.gallery.folder() != Some(&folder) => {
                self.gallery.open(folder).map(Message::Gallery)
            }
            _ => Task::none(),
        };
        Task::batch([photo, list])
    }

    fn open_folder(&mut self, folder: PathBuf) -> Task<Message> {
        self.settings.language = Some(self.language);
        self.settings.visit(&folder);
        self.save_settings();
        self.screen = Screen::Gallery;
        self.cancel_saving();
        self.viewer = None;
        self.editor = None;
        let open = self.gallery.open(folder).map(Message::Gallery);
        Task::batch([self.arrange(), open])
    }

    fn open_photo(&mut self, path: PathBuf) -> Task<Message> {
        self.screen = Screen::Photo;
        self.cancel_saving();
        self.editor = None;
        let (viewer, task) = Viewer::new(path, self.photo_area());
        self.viewer = Some(viewer);
        Task::batch([task.map(Message::Viewer), self.update_neighbours()])
    }

    fn with_viewer(
        &mut self,
        change: impl FnOnce(&mut Viewer) -> Task<viewer::Message>,
    ) -> Task<Message> {
        self.viewer
            .as_mut()
            .map_or_else(Task::none, change)
            .map(Message::Viewer)
    }

    fn neighbours(&self, path: &Path) -> [Option<PathBuf>; 2] {
        let Some(index) = self.gallery.index_of(path) else {
            return [None, None];
        };
        let entry = |index: Option<usize>| {
            let entry = self.gallery.entries().get(index?)?;
            Some(entry.path.clone())
        };
        [entry(index.checked_sub(1)), entry(index.checked_add(1))]
    }

    fn neighbours_without(&self, target: &Path, excluded: &Path) -> [Option<PathBuf>; 2] {
        let entries = self.gallery.entries();
        let Some(index) = self.gallery.index_of(target) else {
            return [None, None];
        };
        let previous = entries[..index]
            .iter()
            .rev()
            .find(|entry| entry.path != excluded)
            .map(|entry| entry.path.clone());
        let next = entries[index + 1..]
            .iter()
            .find(|entry| entry.path != excluded)
            .map(|entry| entry.path.clone());
        [previous, next]
    }

    fn update_neighbours(&mut self) -> Task<Message> {
        let Some(viewer) = &self.viewer else {
            return Task::none();
        };
        let neighbours = self.neighbours(viewer.path());
        self.with_viewer(|viewer| viewer.set_neighbours(neighbours))
    }

    fn browse(&mut self, direction: isize) -> Task<Message> {
        if self.editor.is_some() {
            return Task::none();
        }
        let Some(viewer) = &self.viewer else {
            return Task::none();
        };
        let target = self
            .gallery
            .index_of(viewer.path())
            .and_then(|index| index.checked_add_signed(direction))
            .and_then(|index| self.gallery.entries().get(index))
            .map(|entry| entry.path.clone());
        target.map_or_else(Task::none, |path| {
            let neighbours = self.neighbours(&path);
            self.with_viewer(|viewer| viewer.go_to(path, neighbours))
        })
    }

    fn show_gallery(&mut self) -> Task<Message> {
        let index = self
            .viewer
            .as_ref()
            .and_then(|viewer| self.gallery.index_of(viewer.path()));
        self.cancel_saving();
        self.viewer = None;
        self.editor = None;
        self.screen = Screen::Gallery;
        let leave = match self.window_mode {
            WindowMode::Fullscreen => self.toggle_fullscreen(),
            WindowMode::Normal => Task::none(),
        };
        if let Some(folder) = self.gallery.folder().map(Path::to_path_buf) {
            self.settings.visit(&folder);
            self.settings.language = Some(self.language);
            self.save_settings();
        }
        let arrange = self.arrange();
        let scroll = match index {
            Some(index) => self.gallery.select(index),
            None => self.gallery.restore(),
        };
        Task::batch([leave, arrange, scroll.map(Message::Gallery)])
    }

    fn toggle_fullscreen(&mut self) -> Task<Message> {
        let Some(id) = self.window else {
            return Task::none();
        };
        let (next, mode) = match self.window_mode {
            WindowMode::Normal => (WindowMode::Fullscreen, window::Mode::Fullscreen),
            WindowMode::Fullscreen => (WindowMode::Normal, window::Mode::Windowed),
        };
        self.window_mode = next;
        Task::batch([window::set_mode(id, mode), self.sync_viewer_area()])
    }

    fn update_gallery(&mut self, message: gallery::Message) -> Task<Message> {
        match self.gallery.update(message) {
            gallery::Action::None => Task::none(),
            gallery::Action::Run(task) => task.map(Message::Gallery),
            gallery::Action::Listed(task) => {
                let gallery = &self.gallery;
                let refresh = self.viewer.as_mut().map_or_else(Task::none, |viewer| {
                    viewer.refresh(|path| gallery.modified(path))
                });
                Task::batch([
                    task.map(Message::Gallery),
                    refresh.map(Message::Viewer),
                    self.update_neighbours(),
                ])
            }
            gallery::Action::Open(path) => self.open_photo(path),
            gallery::Action::TogglePin => {
                if let Some(folder) = self.gallery.folder() {
                    self.settings.toggle_pin(folder);
                    self.save_settings();
                }
                Task::none()
            }
            gallery::Action::SortChanged(sort) => {
                self.settings.sort = sort;
                self.save_settings();
                self.gallery.load_visible().map(Message::Gallery)
            }
            gallery::Action::CellChanged(cell) => {
                self.settings.cell = cell;
                self.save_settings();
                Task::none()
            }
        }
    }

    fn update_sidebar(&mut self, message: sidebar::Message) -> Task<Message> {
        match message {
            sidebar::Message::Open(folder) => self.open_folder(folder),
            sidebar::Message::Toggle(folder) => self.sidebar.toggle(folder).map(Message::Sidebar),
            sidebar::Message::Listed(folder, children) => {
                self.sidebar.store(folder, children);
                Task::none()
            }
            sidebar::Message::ChooseFolder => self.choose_folder(),
            sidebar::Message::ShowSettings => {
                if self.screen == Screen::Settings {
                    return self.close_settings();
                }
                self.screen = Screen::Settings;
                Task::none()
            }
            sidebar::Message::Hide => {
                self.settings.sidebar = false;
                self.save_settings();
                self.arrange()
            }
        }
    }

    fn close_settings(&mut self) -> Task<Message> {
        self.screen = Screen::Gallery;
        self.gallery.restore().map(Message::Gallery)
    }

    fn choose_folder(&self) -> Task<Message> {
        let mut dialog = rfd::AsyncFileDialog::new().set_title(self.strings().choose_folder);
        if let Some(folder) = self.gallery.folder() {
            dialog = dialog.set_directory(folder);
        }
        Task::perform(dialog.pick_folder(), |choice| {
            choice.map_or(Message::Ignored, |folder| {
                Message::OpenPath(folder.path().to_path_buf())
            })
        })
    }

    fn start_editing(&mut self, first: Edit) -> Task<Message> {
        if self.editor.is_some() || self.trashing.is_some() {
            return Task::none();
        }
        let Some(viewer) = &mut self.viewer else {
            return Task::none();
        };
        viewer.stop_live();
        let Some(loaded) = viewer.loaded() else {
            return Task::none();
        };
        let (editor, task) =
            Editor::new(viewer.path().to_path_buf(), loaded, viewer.motion(), first);
        self.editor = Some(editor);
        self.shows_info = false;
        let leave = match self.window_mode {
            WindowMode::Fullscreen => self.toggle_fullscreen(),
            WindowMode::Normal => Task::none(),
        };
        Task::batch([task.map(Message::Editor), leave])
    }

    fn update_editor(&mut self, message: editor::Message) -> Task<Message> {
        let strings = self.strings();
        let Some(editor) = &mut self.editor else {
            return Task::none();
        };
        match editor.update(message, self.remover.as_ref(), strings) {
            editor::Action::None => Task::none(),
            editor::Action::Run(task) => task.map(Message::Editor),
            editor::Action::SaveCopy(target) => self.save(target),
            editor::Action::ConfirmReplace => {
                self.dialog = Some(Dialog::Replace);
                Task::none()
            }
            editor::Action::Close => self.leave(Next::CloseEditor),
        }
    }

    /// Closes the editor or the app or opens something else, but asks before
    /// edits are lost.
    fn leave(&mut self, next: Next) -> Task<Message> {
        if self.saving.is_some() || self.editor.as_ref().is_some_and(Editor::has_changes) {
            self.dialog = Some(Dialog::Discard(next));
            return Task::none();
        }
        self.cancel_saving();
        self.editor = None;
        match next {
            Next::CloseEditor => self.sync_viewer_area(),
            Next::Open(path) => {
                self.dialog = None;
                self.open_path(&path)
            }
            Next::Quit => {
                if self.window_mode == WindowMode::Normal {
                    self.settings.window = [self.window_size.width, self.window_size.height];
                }
                self.settings.cell = self.gallery.cell();
                self.save_settings();
                iced::exit()
            }
        }
    }

    fn cancel_saving(&mut self) {
        if let Some((_, cancel)) = self.saving.take() {
            cancel.cancel();
        }
    }

    fn save(&mut self, target: Target) -> Task<Message> {
        if self.saving.is_some() {
            return Task::none();
        }
        let Some(editor) = &mut self.editor else {
            return Task::none();
        };
        editor.set_progress(Progress::Saving);
        self.saves += 1;
        let id = self.saves;
        let cancel = Cancel::default();
        self.saving = Some((id, cancel.clone()));
        let job = Job {
            source: editor.path().to_path_buf(),
            edit: editor.edit(),
            mask: editor.mask(),
            drawing_size: editor.drawing_size(),
            quality: Editor::quality(),
            target,
        };
        jobs::run(move || export::save(&job, &cancel)).map(move |result| Message::Saved(id, result))
    }

    fn finish_saving(&mut self, id: u64, result: Result<PathBuf, Problem>) -> Task<Message> {
        if self.saving.as_ref().is_none_or(|(active, _)| *active != id) {
            let Ok(path) = result else {
                return Task::none();
            };
            self.gallery.invalidate(&path);
            let reload = if self
                .viewer
                .as_ref()
                .is_some_and(|viewer| viewer.path() == path)
            {
                self.with_viewer(Viewer::reload)
            } else {
                Task::none()
            };
            let refresh = self.gallery.refresh().map(Message::Gallery);
            return Task::batch([reload, refresh]);
        }
        self.saving = None;
        let strings = self.strings();
        let path = match result {
            Ok(path) => path,
            Err(problem) => {
                if let Some(editor) = &mut self.editor {
                    editor.set_progress(Progress::Editing);
                }
                if matches!(*problem, Error::Cancelled) {
                    return Task::none();
                }
                return self.report(&problem);
            }
        };
        self.editor = None;
        if matches!(self.dialog, Some(Dialog::Discard(_))) {
            self.dialog = None;
        }
        self.gallery.invalidate(&path);
        let is_original = self
            .viewer
            .as_ref()
            .is_some_and(|viewer| viewer.path() == path);
        let (text, show) = if is_original {
            (
                strings.replaced.to_owned(),
                self.with_viewer(Viewer::reload),
            )
        } else {
            let text = strings.saved_as(&folder::display_name(&path));
            (text, self.open_photo(path))
        };
        let refresh = self.gallery.refresh().map(Message::Gallery);
        Task::batch([self.tell(text), show, refresh])
    }

    fn trash(&mut self) -> Task<Message> {
        if self.trashing.is_some() {
            return Task::none();
        }
        let Some(Dialog::Trash(path)) = self.dialog.take() else {
            return Task::none();
        };
        self.trashing = Some(path.clone());
        let file = path.clone();
        jobs::run(move || platform::move_to_trash(&file))
            .map(move |result| Message::Trashed(path.clone(), result))
    }

    fn finish_trash(&mut self, path: &Path, result: Result<(), Problem>) -> Task<Message> {
        if self.trashing.as_deref() == Some(path) {
            self.trashing = None;
        }
        if let Err(problem) = result {
            return self.report(&problem);
        }
        if matches!(&self.dialog, Some(Dialog::Trash(asked)) if asked == path) {
            self.dialog = None;
        }
        if self
            .editor
            .as_ref()
            .is_some_and(|editor| editor.path() == path)
        {
            self.cancel_saving();
            self.editor = None;
        }
        let told = self.tell(self.strings().moved_to_trash.to_owned());
        let [previous, next] = self.neighbours(path);
        let target = next.or(previous);
        let target_neighbours = target
            .as_deref()
            .map_or([None, None], |target| self.neighbours_without(target, path));
        self.gallery.invalidate(path);
        let is_shown = self
            .viewer
            .as_ref()
            .is_some_and(|viewer| viewer.path() == path);
        let show = match target {
            _ if !is_shown => Task::none(),
            Some(next_path) => {
                self.with_viewer(|viewer| viewer.go_to(next_path, target_neighbours))
            }
            None => self.show_gallery(),
        };
        let refresh = self.gallery.refresh().map(Message::Gallery);
        Task::batch([told, show, refresh])
    }

    fn report(&mut self, problem: &Error) -> Task<Message> {
        let (title, help) = self.strings().problem(problem);
        self.tell(format!("{title}\n{help}"))
    }

    fn tell(&mut self, text: String) -> Task<Message> {
        self.toasts += 1;
        let number = self.toasts;
        self.toast = Some((number, text));
        let (task, handle) = jobs::after(TOAST_TIME)
            .map(move |()| Message::ToastExpired(number))
            .abortable();
        let _ = self.toast_timer.replace(handle.abort_on_drop());
        task
    }

    fn press(
        &mut self,
        key: &Key,
        physical: keyboard::key::Physical,
        modifiers: keyboard::Modifiers,
    ) -> Task<Message> {
        if self.dialog.is_some() {
            return match key {
                Key::Named(Named::Escape) => self.update(Message::CloseDialog),
                _ => Task::none(),
            };
        }
        // Shortcuts also work while the keyboard is set to Korean.
        let letter = key
            .to_latin(physical)
            .map(|letter| letter.to_ascii_lowercase());
        if modifiers.command() && !modifiers.alt() && letter == Some('o') {
            return self.choose_folder();
        }
        let message = match self.screen {
            Screen::Photo if self.editor.is_some() => editor_shortcut(key, letter, modifiers),
            Screen::Photo => self.viewer_shortcut(key, letter, modifiers),
            Screen::Gallery => return self.press_in_gallery(key, modifiers),
            Screen::Settings => match key {
                Key::Named(Named::Escape) if !has_shortcut_modifier(modifiers) => {
                    Some(Message::ShowGallery)
                }
                _ => None,
            },
            Screen::Welcome => None,
        };
        message.map_or_else(Task::none, |message| self.update(message))
    }

    fn viewer_shortcut(
        &self,
        key: &Key,
        letter: Option<char>,
        modifiers: keyboard::Modifiers,
    ) -> Option<Message> {
        if modifiers.command() && !modifiers.alt() {
            return Some(match letter? {
                '+' | '=' => Message::Viewer(viewer::Message::ZoomIn),
                '-' => Message::Viewer(viewer::Message::ZoomOut),
                '0' => Message::Viewer(viewer::Message::Fit),
                '1' => Message::Viewer(viewer::Message::ActualSize),
                _ => return None,
            });
        }
        if has_shortcut_modifier(modifiers) {
            return None;
        }
        Some(match key {
            Key::Named(Named::ArrowLeft | Named::PageUp) => Message::Previous,
            Key::Named(Named::ArrowRight | Named::PageDown | Named::Space) => Message::Next,
            Key::Named(Named::Delete) => Message::AskTrash,
            Key::Named(Named::F11) => Message::ToggleFullscreen,
            Key::Named(Named::Escape) => match self.window_mode {
                WindowMode::Fullscreen => Message::ToggleFullscreen,
                WindowMode::Normal => Message::ShowGallery,
            },
            _ => match letter? {
                '+' | '=' => Message::Viewer(viewer::Message::ZoomIn),
                '-' => Message::Viewer(viewer::Message::ZoomOut),
                '0' => Message::Viewer(viewer::Message::Fit),
                '1' => Message::Viewer(viewer::Message::ActualSize),
                'f' => Message::ToggleFullscreen,
                'i' => Message::ToggleInfo,
                'e' => Message::StartEditing,
                'r' => Message::StartTurned,
                'l' => Message::Viewer(viewer::Message::PlayLive),
                _ => return None,
            },
        })
    }

    fn press_in_gallery(&mut self, key: &Key, modifiers: keyboard::Modifiers) -> Task<Message> {
        if has_shortcut_modifier(modifiers) {
            return Task::none();
        }
        let task = match key {
            Key::Named(Named::ArrowLeft) => self.gallery.step(-1, 0),
            Key::Named(Named::ArrowRight) => self.gallery.step(1, 0),
            Key::Named(Named::ArrowUp) => self.gallery.step(0, -1),
            Key::Named(Named::ArrowDown) => self.gallery.step(0, 1),
            Key::Named(Named::Enter | Named::Space) => {
                let selected = self.gallery.selected().map(|entry| entry.path.clone());
                return selected.map_or_else(Task::none, |path| self.open_photo(path));
            }
            _ => return Task::none(),
        };
        task.map(Message::Gallery)
    }

    pub(crate) fn view(&self) -> Element<'_, Message> {
        let content = match self.screen {
            Screen::Welcome => self.view_welcome(),
            Screen::Photo => self.view_photo(),
            Screen::Gallery | Screen::Settings => self.view_browser(),
        };
        let input = if self.dialog.is_some() {
            Input::Blocked
        } else {
            Input::Active
        };
        let mut layers = stack![gate(
            container(content)
                .width(Fill)
                .height(Fill)
                .style(style::surface),
            input,
        )];
        if let Some((_, message)) = &self.toast {
            let toast = container(text(message).align_x(Center))
                .padding([10, 18])
                .style(style::toast);
            layers = layers.push(
                container(toast)
                    .width(Fill)
                    .height(Fill)
                    .align_x(Center)
                    .align_y(Bottom)
                    .padding(64),
            );
        }
        if let Some(dialog) = &self.dialog {
            layers = layers.push(opaque(center(self.view_dialog(dialog)).style(style::shade)));
        }
        layers.into()
    }

    fn view_welcome(&self) -> Element<'_, Message> {
        let strings = self.strings();
        let languages = row(Language::ALL.map(|language| {
            button(text(language.name()))
                .padding([8, 18])
                .style(style::chip((language == self.language).into()))
                .on_press(Message::SetLanguage(language))
                .into()
        }))
        .spacing(8);
        let pictures = platform::pictures_folder().map(Message::OpenPath);
        center(
            column![
                icon(Icon::Images, 44.0).style(style::accent),
                text(strings.welcome).size(26).font(style::BOLD),
                text(strings.welcome_text)
                    .style(style::muted)
                    .align_x(Center)
                    .line_height(1.6),
                languages,
                column![
                    labelled(Icon::Images, strings.use_pictures)
                        .width(Fill)
                        .style(style::primary)
                        .on_press_maybe(pictures),
                    labelled(Icon::FolderOpen, strings.choose_folder)
                        .width(Fill)
                        .style(style::secondary)
                        .on_press(Message::ChooseFolder),
                ]
                .spacing(8)
                .width(280),
            ]
            .spacing(22)
            .align_x(Center),
        )
        .into()
    }

    fn view_browser(&self) -> Element<'_, Message> {
        let strings = self.strings();
        let is_pinned = self
            .gallery
            .folder()
            .is_some_and(|folder| self.settings.pinned.iter().any(|pinned| pinned == folder));
        let in_settings = Activity::from(self.screen == Screen::Settings);
        let content = match self.screen {
            Screen::Settings => self.view_settings(),
            _ => self
                .gallery
                .view(strings, is_pinned.into())
                .map(Message::Gallery),
        };
        if self.settings.sidebar {
            let side = self
                .sidebar
                .view(&self.settings, self.gallery.folder(), strings, in_settings)
                .map(Message::Sidebar);
            return row![side, content].into();
        }
        let show = container(icon_button(
            Icon::PanelLeft,
            strings.toggle_sidebar,
            Some(Message::ShowSidebar),
        ))
        .padding(iced::Padding::from(15).right(0));
        row![show, content].into()
    }

    fn view_settings(&self) -> Element<'_, Message> {
        let strings = self.strings();
        let languages = row(Language::ALL.map(|language| {
            button(text(language.name()))
                .padding([8, 16])
                .style(style::chip((language == self.language).into()))
                .on_press(Message::SetLanguage(language))
                .into()
        }))
        .spacing(8);
        let appearances = row([
            (Appearance::System, Icon::Monitor, strings.theme_system),
            (Appearance::Light, Icon::Sun, strings.theme_light),
            (Appearance::Dark, Icon::Moon, strings.theme_dark),
        ]
        .map(|(appearance, symbol, label)| {
            labelled(symbol, label)
                .style(style::chip((appearance == self.settings.appearance).into()))
                .on_press(Message::SetAppearance(appearance))
                .into()
        }))
        .spacing(8);
        let shortcuts = column(
            [
                (strings.shortcut_browse, "← →"),
                (strings.shortcut_zoom, "+ −"),
                (strings.shortcut_fit, "0 · 1"),
                (strings.shortcut_fullscreen, "F"),
                (strings.shortcut_live, "L"),
                (strings.shortcut_edit, "E · R"),
                (strings.shortcut_info, "I"),
                (strings.shortcut_delete, "Del"),
                (strings.shortcut_save, "Ctrl+S · Ctrl+Z"),
            ]
            .map(|(label, keys)| {
                row![text(label).width(260), text(keys).style(style::muted)].into()
            }),
        )
        .spacing(9);
        let about = column![
            text(concat!("Phocoto ", env!("CARGO_PKG_VERSION"))),
            text(strings.about_text).style(style::muted),
        ]
        .spacing(6);
        iced::widget::scrollable(
            column![
                text(strings.settings).size(20).font(style::BOLD),
                column![heading(strings.choose_language), languages].spacing(10),
                column![heading(strings.appearance), appearances].spacing(10),
                column![heading(strings.shortcuts), shortcuts].spacing(12),
                column![heading(strings.about), about].spacing(10),
            ]
            .spacing(32)
            .padding(24)
            .width(Fill),
        )
        .style(style::scroll)
        .height(Fill)
        .into()
    }

    fn view_photo(&self) -> Element<'_, Message> {
        let Some(viewer) = &self.viewer else {
            return space().into();
        };
        let strings = self.strings();
        let checker = style::colors(&self.theme()).checker;
        if let Some(editor) = &self.editor {
            let photo = editor.view_photo(self.scale_factor, checker);
            let panel = editor.view_panel(strings);
            return Element::from(row![photo, divider(), panel]).map(Message::Editor);
        }
        let photo = viewer
            .view(strings, self.scale_factor, checker)
            .map(Message::Viewer);
        let live = viewer.live().map(|_| live_label(strings.play_live));
        if self.window_mode == WindowMode::Fullscreen {
            return hover(photo, stack![self.view_arrows(viewer)].push(live));
        }
        let photo: Element<'_, Message> = stack![hover(photo, self.view_arrows(viewer))]
            .push(live)
            .into();
        let body: Element<'_, Message> = if self.shows_info {
            row![photo, divider(), self.view_info(viewer)].into()
        } else {
            photo
        };
        column![
            self.view_top_bar(viewer),
            separator(),
            body,
            separator(),
            Self::view_bottom_bar(viewer, strings),
        ]
        .into()
    }

    /// Buttons at the sides of the photo that lead to its neighbours.
    fn view_arrows(&self, viewer: &Viewer) -> Element<'_, Message> {
        let [previous, next] = self.neighbours(viewer.path());
        let arrow = |symbol, target: Option<PathBuf>, label, message| -> Element<'_, Message> {
            if target.is_none() {
                return space().into();
            }
            over_photo(symbol, label, message)
        };
        let strings = self.strings();
        let arrows = container(
            row![
                arrow(
                    Icon::ChevronLeft,
                    previous,
                    strings.previous,
                    Message::Previous
                ),
                filler(),
                arrow(Icon::ChevronRight, next, strings.next, Message::Next),
            ]
            .align_y(Center),
        )
        .center_y(Fill)
        .padding(16);
        if self.window_mode == WindowMode::Normal {
            return arrows.into();
        }
        let leave = over_photo(
            Icon::Minimize,
            strings.leave_fullscreen,
            Message::ToggleFullscreen,
        );
        stack![arrows, container(leave).align_right(Fill).padding(16)].into()
    }

    fn view_top_bar(&self, viewer: &Viewer) -> Element<'_, Message> {
        let strings = self.strings();
        let name = folder::display_name(viewer.path());
        let place = self
            .gallery
            .index_of(viewer.path())
            .map(|index| format!("{} / {}", index + 1, self.gallery.entries().len()))
            .unwrap_or_default();
        let has_photo = viewer.loaded().is_some();
        let title = row![
            text(name)
                .font(style::MEDIUM)
                .wrapping(text::Wrapping::None),
            text(place).size(13).style(style::muted),
        ]
        .spacing(10)
        .align_y(Center);
        let actions = row![
            icon_button(
                Icon::Maximize,
                strings.fullscreen,
                Some(Message::ToggleFullscreen)
            ),
            icon_toggle(
                Icon::Info,
                strings.info,
                Message::ToggleInfo,
                self.shows_info.into()
            ),
            icon_button(Icon::Trash2, strings.delete, Some(Message::AskTrash)),
            labelled(Icon::SlidersHorizontal, strings.edit)
                .padding([7, 12])
                .style(style::primary)
                .on_press_maybe(has_photo.then_some(Message::StartEditing)),
        ]
        .spacing(6)
        .align_y(Center);
        let back = labelled(Icon::ArrowLeft, strings.back)
            .padding([7, 10])
            .style(style::quiet)
            .on_press(Message::ShowGallery);
        container(
            row![
                container(back).width(Fill),
                container(title).max_width(520).clip(true),
                container(actions).align_right(Fill),
            ]
            .spacing(12)
            .align_y(Center),
        )
        .center_y(TOP_BAR)
        .padding([0, 12])
        .into()
    }

    fn view_bottom_bar<'a>(viewer: &Viewer, strings: &'static Strings) -> Element<'a, Message> {
        let percent = viewer
            .scale()
            .map(|scale| format!("{:.0}%", scale * 100.0))
            .unwrap_or_default();
        let controls = row![
            icon_button(
                Icon::Minus,
                strings.zoom_out,
                (!viewer.is_fitted()).then_some(viewer::Message::ZoomOut)
            ),
            hint(
                button(text(percent).size(13).width(Fill).align_x(Center))
                    .width(64)
                    .padding([7, 4])
                    .style(style::quiet)
                    .on_press(viewer::Message::ActualSize),
                strings.actual_size
            ),
            icon_button(Icon::Plus, strings.zoom_in, Some(viewer::Message::ZoomIn)),
            hint(
                button(text(strings.fit_short).size(13))
                    .padding([7, 10])
                    .style(style::quiet)
                    .on_press_maybe((!viewer.is_fitted()).then_some(viewer::Message::Fit)),
                strings.fit
            ),
        ]
        .spacing(4)
        .align_y(Center);
        container(Element::from(controls).map(Message::Viewer))
            .center_x(Fill)
            .center_y(BOTTOM_BAR)
            .into()
    }

    fn view_info(&self, viewer: &Viewer) -> Element<'_, Message> {
        let strings = self.strings();
        let mut lines: Vec<(&str, String)> =
            vec![(strings.info_name, folder::display_name(viewer.path()))];
        if let Some(loaded) = viewer.loaded() {
            let Loaded {
                full_size, format, ..
            } = &**loaded;
            lines.push((strings.info_kind, format.label().to_owned()));
            lines.push((
                strings.info_dimensions,
                format!("{} × {}", full_size.width, full_size.height),
            ));
        }
        if let Some(index) = self.gallery.index_of(viewer.path()) {
            let bytes = self.gallery.entries()[index].bytes;
            lines.push((strings.info_bytes, file_size(bytes)));
        }
        if let Some(info) = viewer.info() {
            for (label, value) in [
                (strings.info_taken, &info.taken),
                (strings.info_camera, &info.camera),
                (strings.info_lens, &info.lens),
                (strings.info_exposure, &info.exposure),
                (strings.info_aperture, &info.aperture),
                (strings.info_iso, &info.iso),
                (strings.info_focal_length, &info.focal_length),
            ] {
                if let Some(value) = value {
                    lines.push((label, value.clone()));
                }
            }
        }
        if let Some(folder) = viewer.path().parent() {
            lines.push((strings.info_folder, folder.display().to_string()));
        }
        let lines = lines.into_iter().map(|(label, value)| {
            column![
                heading(label),
                text(value).wrapping(text::Wrapping::WordOrGlyph)
            ]
            .spacing(4)
            .into()
        });
        container(iced::widget::scrollable(
            column![
                text(strings.details).size(16).font(style::BOLD),
                column(lines).spacing(16),
            ]
            .spacing(20)
            .padding(18)
            .width(Fill),
        ))
        .width(INFO_PANEL)
        .height(Fill)
        .style(style::side)
        .into()
    }

    fn view_dialog(&self, dialog: &Dialog) -> Element<'_, Message> {
        let strings = self.strings();
        let (title, help, keep, action, message) = match dialog {
            Dialog::Trash(_) => (
                strings.confirm_trash,
                strings.confirm_trash_help,
                strings.cancel,
                strings.confirm_trash_action,
                Message::Trash,
            ),
            Dialog::Replace => (
                strings.confirm_replace,
                strings.confirm_replace_help,
                strings.cancel,
                strings.confirm_replace_action,
                Message::Replace,
            ),
            Dialog::Discard(next) => (
                strings.confirm_discard,
                strings.confirm_discard_help,
                strings.keep_editing,
                strings.confirm_discard_action,
                Message::Discard(next.clone()),
            ),
        };
        let loss = match dialog {
            Dialog::Replace => self
                .editor
                .as_ref()
                .and_then(|editor| editor.replace_loss(strings)),
            Dialog::Trash(_) | Dialog::Discard(_) => None,
        };
        container(
            column![
                text(title).size(17).font(style::BOLD),
                text(help).style(style::muted),
                loss.map(text),
                row![
                    wide(keep)
                        .style(style::secondary)
                        .on_press(Message::CloseDialog),
                    wide(action).style(style::danger).on_press(message),
                ]
                .spacing(8),
            ]
            .spacing(16),
        )
        .padding(22)
        .width(400)
        .style(style::dialog)
        .into()
    }
}

/// The title bar on Wayland has a single font, which often lacks other scripts.
fn window_title(name: &str) -> String {
    if name.chars().all(|letter| letter < '\u{250}') {
        format!("{name} – Phocoto")
    } else {
        "Phocoto".to_owned()
    }
}

/// A round button that stays readable on every photo.
fn over_photo(symbol: Icon, label: &str, message: Message) -> Element<'_, Message> {
    let content = button(container(icon(symbol, 22.0)).center(Fill))
        .width(40)
        .height(40)
        .padding(0)
        .style(style::over_photo)
        .on_press(message);
    hint(content, label)
}

/// Marks a Live Photo and plays it.
fn live_label(explanation: &str) -> Element<'_, Message> {
    let label = button(text("LIVE").size(12).font(style::BOLD))
        .padding([5, 11])
        .style(style::over_photo)
        .on_press(Message::Viewer(viewer::Message::PlayLive));
    container(hint(label, explanation)).padding(16).into()
}

fn has_shortcut_modifier(modifiers: keyboard::Modifiers) -> bool {
    modifiers.command() || modifiers.alt() || modifiers.logo()
}

fn editor_shortcut(
    key: &Key,
    letter: Option<char>,
    modifiers: keyboard::Modifiers,
) -> Option<Message> {
    let message = match (key, letter) {
        (Key::Named(Named::Escape), _) if !has_shortcut_modifier(modifiers) => {
            editor::Message::Escape
        }
        (_, Some('z')) if modifiers.command() && !modifiers.alt() && modifiers.shift() => {
            editor::Message::Redo
        }
        (_, Some('z')) if modifiers.command() && !modifiers.alt() => editor::Message::Undo,
        (_, Some('y')) if modifiers.command() && !modifiers.alt() => editor::Message::Redo,
        (_, Some('s')) if modifiers.command() && !modifiers.alt() => editor::Message::SaveCopy,
        (_, Some('r')) if !has_shortcut_modifier(modifiers) => editor::Message::TurnRight,
        _ => return None,
    };
    Some(Message::Editor(message))
}

#[cfg(test)]
mod tests;
