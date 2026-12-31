//! Shows the photos of a folder. Only visible photos exist as widgets.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use iced::advanced::widget::Id;
use iced::widget::{
    button, column, container, image, pick_list, row, scrollable, slider, space, text,
};
use iced::{Center, ContentFit, Element, Fill, Size as Extent, Task};
use phocoto_core::folder::{self, Entry};
use phocoto_core::{Cancel, Patience, Size, thumbnail};

use crate::geometry::{count, position, whole};
use crate::i18n::Strings;
use crate::icon::Icon;
use crate::jobs::{self, Pool, Problem};
use crate::settings::Sort;
use crate::style::{self, Activity};
use crate::widgets::{filler, icon_button, notice};

const GAP: f32 = 8.0;
const MARGIN: f32 = 24.0;
const HEADER: f32 = 64.0;
/// Border around a photo that is highlighted under the cursor.
const FRAME: f32 = 4.0;
/// Memory for thumbnails that are not visible at the moment.
const CACHE_BYTES: usize = 48 * 1024 * 1024;
/// Rows that are prepared before they become visible.
const ROWS_AHEAD: usize = 2;

#[derive(Debug, Clone)]
pub(crate) enum Message {
    Listed(PathBuf, u64, Result<Arc<[Entry]>, Problem>),
    Scrolled(f32),
    Loaded(PathBuf, u32, Result<image::Handle, Problem>),
    Sorted(Sort),
    Resized(f32),
    ResizeDone,
    OpenIndex(usize),
    TogglePin,
}

/// What the app has to do after a message.
#[derive(Debug)]
pub(crate) enum Action {
    None,
    Run(Task<Message>),
    /// The photos of the folder may be different ones now.
    Listed(Task<Message>),
    Open(PathBuf),
    TogglePin,
    SortChanged(Sort),
    CellChanged(f32),
}

#[derive(Debug)]
enum Status {
    Loading,
    Ready,
    Failed,
}

#[derive(Debug)]
enum Thumbnail {
    Loading {
        edge: u32,
        cancel: Cancel,
    },
    Ready {
        handle: image::Handle,
        edge: u32,
        used: u64,
        upgrading: Option<(u32, Cancel)>,
    },
    Failed,
}

impl Thumbnail {
    fn stop(&self) {
        match self {
            Self::Loading { cancel, .. }
            | Self::Ready {
                upgrading: Some((_, cancel)),
                ..
            } => cancel.cancel(),
            Self::Ready {
                upgrading: None, ..
            }
            | Self::Failed => {}
        }
    }
}

/// The photos of one folder.
#[derive(Debug)]
pub(crate) struct Gallery {
    folder: Option<PathBuf>,
    entries: Vec<Entry>,
    status: Status,
    sort: Sort,
    cell: f32,
    offset: f32,
    area: Extent,
    scale_factor: f32,
    selected: Option<usize>,
    thumbnails: HashMap<PathBuf, Thumbnail>,
    clock: u64,
    pool: Pool,
    scroll_id: Id,
    /// Number of the latest request to read the folder.
    listings: u64,
    last_wanted: Option<(Range<usize>, u32)>,
}

/// Arrangement of equally large cells.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Grid {
    columns: usize,
    /// Edge of a cell including the space after it.
    step: f32,
    rows: usize,
}

impl Grid {
    fn new(width: f32, cell: f32, items: usize) -> Self {
        let usable = (width - 2.0 * MARGIN + GAP).max(cell + GAP);
        let columns = count(usable / (cell + GAP)).max(1);
        Self {
            columns,
            step: usable / position(columns),
            rows: items.div_ceil(columns),
        }
    }

    /// Edge of a cell without the space after it.
    fn cell(self) -> f32 {
        self.step - GAP
    }

    fn visible_rows(self, offset: f32, height: f32) -> Range<usize> {
        let first = count(offset / self.step).min(self.rows);
        let last = (count((offset + height) / self.step) + 1).min(self.rows);
        first..last.max(first)
    }

    /// Scroll position that shows the last row at the bottom of the window.
    fn last_offset(self, height: f32) -> f32 {
        (position(self.rows) * self.step + MARGIN - height).max(0.0)
    }

    /// Scroll position that makes an item visible with the least movement.
    fn reveal(self, item: usize, offset: f32, height: f32) -> f32 {
        let top = position(item / self.columns) * self.step;
        let bottom = top + self.step;
        if top < offset {
            top
        } else if bottom > offset + height {
            bottom - height
        } else {
            offset
        }
    }
}

impl Gallery {
    pub(crate) fn new(sort: Sort, cell: f32) -> Self {
        // Leaves some processor cores to the photo that is being opened.
        let threads = std::thread::available_parallelism().map_or(2, |cores| cores.get() / 2);
        Self {
            folder: None,
            entries: Vec::new(),
            status: Status::Ready,
            sort,
            cell,
            offset: 0.0,
            area: Extent::new(1200.0, 700.0),
            scale_factor: 1.0,
            selected: None,
            thumbnails: HashMap::new(),
            clock: 0,
            pool: Pool::new("thumbnail", threads.clamp(1, 6)),
            scroll_id: Id::unique(),
            listings: 0,
            last_wanted: None,
        }
    }

    pub(crate) const fn cell(&self) -> f32 {
        self.cell
    }

    pub(crate) fn folder(&self) -> Option<&Path> {
        self.folder.as_deref()
    }

    pub(crate) fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub(crate) fn index_of(&self, path: &Path) -> Option<usize> {
        // Comparing paths takes much longer than comparing names.
        let name = path.file_name()?.to_string_lossy();
        self.entries
            .iter()
            .position(|entry| entry.name == name && entry.path == path)
    }

    /// Shows another folder.
    pub(crate) fn open(&mut self, folder: PathBuf) -> Task<Message> {
        self.stop_loading();
        self.thumbnails.clear();
        self.entries.clear();
        self.offset = 0.0;
        self.selected = None;
        self.last_wanted = None;
        self.status = Status::Loading;
        self.folder = Some(folder);
        Task::batch([self.refresh(), self.scroll_to(0.0)])
    }

    /// Reads the folder again after something may have changed.
    pub(crate) fn refresh(&mut self) -> Task<Message> {
        let Some(folder) = self.folder.clone() else {
            return Task::none();
        };
        self.listings += 1;
        list(folder, self.listings)
    }

    /// Forgets the picture of a file that was changed.
    pub(crate) fn invalidate(&mut self, path: &Path) {
        self.last_wanted = None;
        if let Some(thumbnail) = self.thumbnails.remove(path) {
            thumbnail.stop();
        }
    }

    /// Scrolls a list that was just created to where the last one was.
    pub(crate) fn restore(&self) -> Task<Message> {
        self.scroll_to(self.offset)
    }

    /// When a photo was changed for the last time.
    pub(crate) fn modified(&self, path: &Path) -> Option<SystemTime> {
        Some(self.entries.get(self.index_of(path)?)?.modified)
    }

    /// Tells the size of the area that shows the gallery.
    pub(crate) fn resize(&mut self, area: Extent, scale_factor: f32) -> Task<Message> {
        if self.area == area && (self.scale_factor - scale_factor).abs() < f32::EPSILON {
            return Task::none();
        }
        self.area = area;
        self.scale_factor = scale_factor;
        self.last_wanted = None;
        self.load_visible()
    }

    /// Marks a photo and makes it visible.
    pub(crate) fn select(&mut self, index: usize) -> Task<Message> {
        if self.entries.is_empty() {
            return Task::none();
        }
        let index = index.min(self.entries.len() - 1);
        self.selected = Some(index);
        let target = self.grid().reveal(index, self.offset, self.height());
        self.offset = target;
        Task::batch([self.scroll_to(target), self.load_visible()])
    }

    /// Moves the mark with the arrow keys.
    pub(crate) fn step(&mut self, columns: isize, rows: isize) -> Task<Message> {
        let Some(current) = self.selected else {
            return self.select(self.visible().start);
        };
        let wide = self.grid().columns.max(1);
        if rows != 0 && columns == 0 {
            let delta = rows.saturating_mul(isize::try_from(wide).unwrap_or(1));
            let Some(target) = current.checked_add_signed(delta) else {
                return Task::none();
            };
            if target >= self.entries.len() {
                return Task::none();
            }
            return self.select(target);
        }
        let wide = isize::try_from(wide).unwrap_or(1);
        let target = current.saturating_add_signed(columns + rows * wide);
        self.select(target)
    }

    pub(crate) fn selected(&self) -> Option<&Entry> {
        self.entries.get(self.selected?)
    }

    pub(crate) fn update(&mut self, message: Message) -> Action {
        match message {
            Message::Listed(folder, number, result) => {
                if self.folder.as_deref() != Some(&folder) || number != self.listings {
                    return Action::None;
                }
                if let Ok(entries) = result {
                    return Action::Listed(self.show(entries.to_vec()));
                }
                self.status = Status::Failed;
                self.entries.clear();
                self.last_wanted = None;
                Action::Listed(Task::none())
            }
            Message::Scrolled(offset) => {
                self.offset = offset;
                let edge = whole(self.grid().cell() * self.scale_factor);
                let wanted = self.wanted();
                if self.last_wanted.as_ref() == Some(&(wanted, edge)) {
                    return Action::None;
                }
                Action::Run(self.load_visible())
            }
            Message::Loaded(path, edge, result) => {
                self.store(&path, edge, result);
                Action::None
            }
            Message::Sorted(sort) => {
                self.sort = sort;
                let selected = self.selected().map(|entry| entry.path.clone());
                folder::sort(&mut self.entries, sort.into());
                self.selected = selected.and_then(|path| self.index_of(&path));
                self.last_wanted = None;
                Action::SortChanged(sort)
            }
            Message::Resized(cell) => {
                self.cell = cell;
                self.last_wanted = None;
                Action::Run(self.load_visible())
            }
            Message::ResizeDone => Action::CellChanged(self.cell),
            Message::OpenIndex(index) => self
                .entries
                .get(index)
                .map_or(Action::None, |entry| Action::Open(entry.path.clone())),
            Message::TogglePin => Action::TogglePin,
        }
    }

    /// Starts loading the visible thumbnails, for example after sorting.
    pub(crate) fn load_visible(&mut self) -> Task<Message> {
        self.offset = self.offset.min(self.grid().last_offset(self.height()));
        self.clock += 1;
        let edge = whole(self.grid().cell() * self.scale_factor);
        let wanted = self.wanted();
        self.last_wanted = Some((wanted.clone(), edge));
        let mut jobs = Vec::new();
        for entry in &self.entries[wanted.clone()] {
            match self.thumbnails.get_mut(&entry.path) {
                Some(Thumbnail::Ready {
                    edge: ready,
                    used,
                    upgrading,
                    ..
                }) => {
                    *used = self.clock;
                    // A little scaling is invisible, but blurry pictures are not.
                    if *ready * 10 >= edge * 9 {
                        continue;
                    }
                    if upgrading
                        .as_ref()
                        .is_some_and(|(target, _)| *target >= edge)
                    {
                        continue;
                    }
                    if let Some((_, old_cancel)) = upgrading.take() {
                        old_cancel.cancel();
                    }
                    let cancel = Cancel::default();
                    *upgrading = Some((edge, cancel.clone()));
                    jobs.push((entry.path.clone(), cancel));
                }
                Some(Thumbnail::Loading {
                    edge: loading_edge,
                    cancel,
                }) => {
                    if *loading_edge * 10 >= edge * 9 {
                        continue;
                    }
                    cancel.cancel();
                    let next_cancel = Cancel::default();
                    *loading_edge = edge;
                    *cancel = next_cancel.clone();
                    jobs.push((entry.path.clone(), next_cancel));
                }
                Some(Thumbnail::Failed) => {}
                None => {
                    let cancel = Cancel::default();
                    let waiting = Thumbnail::Loading {
                        edge,
                        cancel: cancel.clone(),
                    };
                    self.thumbnails.insert(entry.path.clone(), waiting);
                    jobs.push((entry.path.clone(), cancel));
                }
            }
        }
        self.forget_distant(&wanted);
        Task::batch(jobs.into_iter().map(|(path, cancel)| {
            let file = path.clone();
            self.pool
                .run(move |patience| load(&file, edge, patience, &cancel))
                .map(move |result| Message::Loaded(path.clone(), edge, result))
        }))
    }

    pub(crate) fn view<'a>(
        &'a self,
        strings: &'static Strings,
        pinned: Activity,
    ) -> Element<'a, Message> {
        let Some(folder) = &self.folder else {
            return notice(Icon::Images, strings.no_photos, strings.no_photos_help);
        };
        let pin = if pinned == Activity::On {
            icon_button(Icon::PinOff, strings.unpin, Some(Message::TogglePin))
        } else {
            icon_button(Icon::Pin, strings.pin, Some(Message::TogglePin))
        };
        let header = row![
            text(folder::display_name(folder))
                .size(20)
                .font(style::BOLD),
            text(strings.photo_count(self.entries.len())).style(style::muted),
            pin,
            filler(),
            text(strings.size).size(13).style(style::muted),
            slider(110.0..=300.0, self.cell, Message::Resized)
                .on_release(Message::ResizeDone)
                .step(10.0_f32)
                .width(110)
                .style(style::range),
            pick_list(
                Sort::ALL.map(|sort| SortLabel(sort, strings)),
                Some(SortLabel(self.sort, strings)),
                |choice| Message::Sorted(choice.0),
            )
            .text_size(13)
            .padding([6, 10])
            .style(style::select)
            .menu_style(style::select_menu),
        ]
        .spacing(12)
        .align_y(Center)
        .height(HEADER)
        .padding([0.0, MARGIN]);

        let content = match &self.status {
            Status::Loading => notice(Icon::Clock, strings.loading, ""),
            Status::Failed => notice(
                Icon::CircleAlert,
                strings.folder_unreadable,
                strings.folder_unreadable_help,
            ),
            Status::Ready if self.entries.is_empty() => {
                notice(Icon::Images, strings.no_photos, strings.no_photos_help)
            }
            Status::Ready => self.grid_view(),
        };
        column![header, content].into()
    }

    fn grid_view(&self) -> Element<'_, Message> {
        let grid = self.grid();
        let rows = grid.visible_rows(self.offset, self.height());
        let above = position(rows.start) * grid.step;
        let below = position(grid.rows - rows.end) * grid.step + MARGIN;
        let visible = rows.map(|line| {
            let start = line * grid.columns;
            let end = (start + grid.columns).min(self.entries.len());
            row((start..end).map(|index| self.cell_view(index, grid.cell())))
                .spacing(GAP)
                .height(grid.step)
                .into()
        });
        let content = column![
            space().height(above),
            column(visible),
            space().height(below)
        ]
        .padding([0.0, MARGIN])
        .width(Fill);
        scrollable(content)
            .id(self.scroll_id.clone())
            .on_scroll(|viewport| Message::Scrolled(viewport.absolute_offset().y))
            .style(style::scroll)
            .height(Fill)
            .into()
    }

    fn cell_view(&self, index: usize, edge: f32) -> Element<'_, Message> {
        let entry = &self.entries[index];
        let inner = edge - 2.0 * FRAME;
        let content: Element<'_, Message> = match self.thumbnails.get(&entry.path) {
            Some(Thumbnail::Ready { handle, .. }) => image(handle)
                .width(inner)
                .height(inner)
                .content_fit(ContentFit::Cover)
                .border_radius(6)
                .into(),
            Some(Thumbnail::Failed) => container(
                column![
                    crate::icon::icon(Icon::CircleAlert, 22.0).style(style::muted),
                    text(&entry.name).size(12).style(style::muted),
                ]
                .spacing(6)
                .align_x(Center),
            )
            .center(inner)
            .clip(true)
            .style(style::placeholder)
            .into(),
            Some(Thumbnail::Loading { .. }) | None => container(space())
                .center(inner)
                .style(style::placeholder)
                .into(),
        };
        button(content)
            .padding(FRAME)
            .style(style::cell((self.selected == Some(index)).into()))
            .on_press(Message::OpenIndex(index))
            .into()
    }

    fn grid(&self) -> Grid {
        Grid::new(self.area.width, self.cell, self.entries.len())
    }

    fn height(&self) -> f32 {
        (self.area.height - HEADER).max(1.0)
    }

    fn visible(&self) -> Range<usize> {
        let grid = self.grid();
        let rows = grid.visible_rows(self.offset, self.height());
        self.items(grid, rows)
    }

    fn wanted(&self) -> Range<usize> {
        let grid = self.grid();
        let rows = grid.visible_rows(self.offset, self.height());
        self.items(
            grid,
            rows.start.saturating_sub(ROWS_AHEAD)..(rows.end + ROWS_AHEAD).min(grid.rows),
        )
    }

    fn items(&self, grid: Grid, rows: Range<usize>) -> Range<usize> {
        let end = (rows.end * grid.columns).min(self.entries.len());
        (rows.start * grid.columns).min(end)..end
    }

    fn show(&mut self, mut entries: Vec<Entry>) -> Task<Message> {
        folder::sort(&mut entries, self.sort.into());
        self.status = Status::Ready;
        let selected = self.selected().map(|entry| entry.path.clone());
        let before: HashMap<&Path, SystemTime> = self
            .entries
            .iter()
            .map(|entry| (entry.path.as_path(), entry.modified))
            .collect();
        let changed: Vec<PathBuf> = entries
            .iter()
            .filter(|entry| {
                before
                    .get(entry.path.as_path())
                    .is_some_and(|before| *before != entry.modified)
            })
            .map(|entry| entry.path.clone())
            .collect();
        for path in changed {
            self.invalidate(&path);
        }
        self.entries = entries;
        self.selected = selected.and_then(|path| self.index_of(&path));
        self.last_wanted = None;
        self.load_visible()
    }

    fn store(&mut self, path: &Path, edge: u32, result: Result<image::Handle, Problem>) {
        let Some(current) = self.thumbnails.get_mut(path) else {
            return;
        };
        self.last_wanted = None;
        match result {
            Ok(handle) => match current {
                Thumbnail::Ready {
                    edge: existing,
                    upgrading,
                    ..
                } if *existing > edge => {
                    if upgrading
                        .as_ref()
                        .is_some_and(|(target, _)| *target <= edge)
                    {
                        *upgrading = None;
                    }
                }
                Thumbnail::Loading {
                    edge: expected,
                    cancel,
                } if *expected > edge => {
                    let next = (*expected, cancel.clone());
                    *current = Thumbnail::Ready {
                        handle,
                        edge,
                        used: self.clock,
                        upgrading: Some(next),
                    };
                }
                _ => {
                    *current = Thumbnail::Ready {
                        handle,
                        edge,
                        used: self.clock,
                        upgrading: None,
                    };
                }
            },
            Err(problem) if matches!(*problem, phocoto_core::Error::Cancelled) => {}
            Err(_) => match current {
                Thumbnail::Ready { upgrading, .. } => {
                    if upgrading
                        .as_ref()
                        .is_some_and(|(target, _)| *target == edge)
                    {
                        *upgrading = None;
                    }
                }
                Thumbnail::Loading { edge: expected, .. } if *expected == edge => {
                    *current = Thumbnail::Failed;
                }
                Thumbnail::Loading { .. } | Thumbnail::Failed => {}
            },
        }
    }

    fn stop_loading(&self) {
        self.thumbnails.values().for_each(Thumbnail::stop);
    }

    /// Cancels loading of photos that scrolled away and limits the memory use.
    fn forget_distant(&mut self, wanted: &Range<usize>) {
        let near: std::collections::HashSet<&Path> = self.entries[wanted.clone()]
            .iter()
            .map(|entry| entry.path.as_path())
            .collect();
        let mut bytes = 0_usize;
        self.thumbnails.retain(|path, thumbnail| match thumbnail {
            Thumbnail::Loading { cancel, .. } if !near.contains(path.as_path()) => {
                cancel.cancel();
                false
            }
            Thumbnail::Failed if !near.contains(path.as_path()) => false,
            Thumbnail::Ready {
                edge, upgrading, ..
            } => {
                let edge = usize::try_from(*edge).unwrap_or(usize::MAX);
                bytes = bytes.saturating_add(edge.saturating_mul(edge).saturating_mul(4));
                if !near.contains(path.as_path())
                    && let Some((_, cancel)) = upgrading.take()
                {
                    cancel.cancel();
                }
                true
            }
            _ => true,
        });
        if bytes <= CACHE_BYTES {
            return;
        }
        let mut oldest: Vec<(u64, usize, PathBuf)> = self
            .thumbnails
            .iter()
            .filter_map(|(path, thumbnail)| match thumbnail {
                Thumbnail::Ready { edge, used, .. } if !near.contains(path.as_path()) => {
                    let edge = usize::try_from(*edge).unwrap_or(usize::MAX);
                    Some((
                        *used,
                        edge.saturating_mul(edge).saturating_mul(4),
                        path.clone(),
                    ))
                }
                _ => None,
            })
            .collect();
        oldest.sort_unstable();
        for (_, size, path) in oldest {
            if bytes <= CACHE_BYTES {
                break;
            }
            bytes = bytes.saturating_sub(size);
            self.thumbnails.remove(&path);
        }
    }

    fn scroll_to(&self, offset: f32) -> Task<Message> {
        iced::widget::operation::scroll_to(
            self.scroll_id.clone(),
            scrollable::AbsoluteOffset { x: 0.0, y: offset },
        )
    }
}

fn list(folder: PathBuf, number: u64) -> Task<Message> {
    let target = folder.clone();
    jobs::run(move || folder::photos(&target).map(Arc::from))
        .map(move |result| Message::Listed(folder.clone(), number, result))
}

/// Loads a square picture with exactly the size it is shown with.
fn load(
    path: &Path,
    edge: u32,
    patience: Patience,
    cancel: &Cancel,
) -> phocoto_core::Result<image::Handle> {
    // The shorter side has to fill the cell.
    let class = thumbnail::Class::for_edge(edge * 3 / 2);
    let picture = thumbnail::load(path, class, patience, cancel)?;
    cancel.check()?;
    let square = picture.square_thumbnail(edge)?;
    let Size { width, height } = square.size();
    Ok(image::Handle::from_rgba(width, height, square.into_rgba()))
}

/// A sort order with its name in the language of the app.
#[derive(Debug, Clone, Copy)]
struct SortLabel(Sort, &'static Strings);

impl PartialEq for SortLabel {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl std::fmt::Display for SortLabel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self.0 {
            Sort::Name => self.1.sort_name,
            Sort::Newest => self.1.sort_newest,
            Sort::Oldest => self.1.sort_oldest,
            Sort::Largest => self.1.sort_largest,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_should_fill_the_width() {
        let grid = Grid::new(1000.0, 180.0, 11);
        let used = grid.step * position(grid.columns) - GAP + 2.0 * MARGIN;
        assert!(
            grid.columns == 5 && grid.rows == 3 && (used - 1000.0).abs() < 0.01,
            "{grid:?} uses {used}"
        );
    }

    #[test]
    fn grid_should_only_show_rows_inside_the_window() {
        let grid = Grid::new(1000.0, 180.0, 5000);
        let rows = grid.visible_rows(grid.step * 10.5, grid.step * 3.0);
        assert_eq!(rows, 10..14, "partly visible rows count");
    }

    #[test]
    fn grid_should_survive_a_tiny_window() {
        let grid = Grid::new(10.0, 180.0, 3);
        assert_eq!((grid.columns, grid.rows), (1, 3), "one photo per row");
    }

    #[test]
    fn reveal_should_scroll_as_little_as_possible() {
        let grid = Grid {
            columns: 4,
            step: 100.0,
            rows: 50,
        };
        assert_eq!(
            [
                grid.reveal(0, 250.0, 300.0),
                grid.reveal(14, 250.0, 300.0),
                grid.reveal(40, 250.0, 300.0)
            ],
            [0.0, 250.0, 800.0],
            "above, inside and below the window"
        );
    }

    #[test]
    fn load_should_return_a_square() {
        let folder = tempfile::tempdir().expect("temporary folder");
        let path = folder.path().join("a.ppm");
        let mut picture = b"P6 240 90 255\n".to_vec();
        picture.resize(picture.len() + 240 * 90 * 3, 90);
        std::fs::write(&path, picture).expect("writable");
        let handle = load(&path, 80, Patience::Wait, &Cancel::default()).expect("loads");
        assert!(
            matches!(
                handle,
                image::Handle::Rgba {
                    width: 80,
                    height: 80,
                    ..
                }
            ),
            "{handle:?}"
        );
    }

    #[test]
    fn resizing_cells_should_cancel_superseded_upgrades_and_ignore_stale_results() {
        let mut gallery = Gallery::new(Sort::Name, 120.0);
        let path = PathBuf::from("/tmp/a.jpg");
        gallery.entries.push(Entry {
            path: path.clone(),
            name: "a.jpg".to_owned(),
            modified: SystemTime::UNIX_EPOCH,
            bytes: 1,
        });
        let small = image::Handle::from_rgba(1, 1, vec![0, 0, 0, 255]);
        let sharp = image::Handle::from_rgba(2, 2, vec![255; 16]);
        gallery.thumbnails.insert(
            path.clone(),
            Thumbnail::Ready {
                handle: small.clone(),
                edge: 120,
                used: 0,
                upgrading: None,
            },
        );

        gallery.cell = 180.0;
        let _ = gallery.load_visible();
        let first_cancel = match gallery.thumbnails.get(&path) {
            Some(Thumbnail::Ready {
                upgrading: Some((_, cancel)),
                ..
            }) => cancel.clone(),
            other => panic!("expected upgrading thumbnail, got {other:?}"),
        };

        gallery.cell = 260.0;
        let _ = gallery.load_visible();
        assert!(
            first_cancel.is_cancelled(),
            "superseded upgrade should be cancelled"
        );

        gallery.store(&path, 260, Ok(sharp));
        gallery.store(&path, 180, Ok(small.clone()));
        gallery.store(Path::new("/other/b.jpg"), 260, Ok(small));

        let stored_edge = match gallery.thumbnails.get(&path) {
            Some(Thumbnail::Ready { edge, .. }) => *edge,
            other => panic!("expected ready thumbnail, got {other:?}"),
        };
        assert!(
            stored_edge == 260 && !gallery.thumbnails.contains_key(Path::new("/other/b.jpg")),
            "sharper thumbnail stays and unrelated folder entries are ignored"
        );
    }

    fn entries(count: usize) -> Vec<Entry> {
        (0..count)
            .map(|number| {
                let name = format!("{number:05}.jpg");
                Entry {
                    path: Path::new("/tmp/photos").join(&name),
                    name,
                    modified: SystemTime::UNIX_EPOCH,
                    bytes: 1,
                }
            })
            .collect()
    }

    #[test]
    fn an_older_listing_should_not_replace_a_newer_one() {
        let mut gallery = Gallery::new(Sort::Name, 120.0);
        let folder = PathBuf::from("/tmp/photos");
        let _ = gallery.open(folder.clone());
        let _ = gallery.refresh();
        for (number, count) in [(2, 3), (1, 4)] {
            let listing = Ok(Arc::from(entries(count)));
            gallery.update(Message::Listed(folder.clone(), number, listing));
        }
        assert_eq!(gallery.entries().len(), 3, "a deleted photo stays away");
    }

    #[test]
    fn a_scrolled_gallery_should_not_be_empty_after_most_photos_are_gone() {
        let mut gallery = Gallery::new(Sort::Name, 120.0);
        let _ = gallery.show(entries(5000));
        gallery.update(Message::Scrolled(50_000.0));
        let _ = gallery.show(entries(40));
        assert!(
            gallery.visible().contains(&39),
            "ends at the last photo: {:?}",
            gallery.visible()
        );
    }

    #[test]
    fn rescaling_should_upgrade_in_flight_loading_thumbnails() {
        let mut gallery = Gallery::new(Sort::Name, 150.0);
        let _ = gallery.resize(Extent::new(1000.0, 700.0), 1.0);
        let items = entries(1);
        let path = items[0].path.clone();
        let _ = gallery.show(items);
        let (first_edge, first_cancel) = match gallery.thumbnails.get(&path) {
            Some(Thumbnail::Loading { edge, cancel }) => (*edge, cancel.clone()),
            other => panic!("expected loading thumbnail, got {other:?}"),
        };
        let _ = gallery.resize(Extent::new(1000.0, 700.0), 2.0);
        let second_edge = match gallery.thumbnails.get(&path) {
            Some(Thumbnail::Loading { edge, .. }) => *edge,
            other => panic!("expected upgraded loading thumbnail, got {other:?}"),
        };
        assert!(
            first_cancel.is_cancelled() && second_edge > first_edge,
            "1x in-flight load ({first_edge}) is cancelled and replaced by 2x ({second_edge})"
        );
    }

    #[test]
    fn stepping_vertically_at_bounds_should_not_jump_sideways() {
        let mut gallery = Gallery::new(Sort::Name, 180.0);
        let _ = gallery.resize(Extent::new(1000.0, 700.0), 1.0);
        let _ = gallery.show(entries(12));
        let _ = gallery.select(2);
        let _ = gallery.step(0, -1);
        let after_top = gallery.selected;
        let _ = gallery.select(11);
        let _ = gallery.step(0, 1);
        let after_bottom = gallery.selected;
        assert_eq!(
            (after_top, after_bottom),
            (Some(2), Some(11)),
            "vertical arrow keys stay put on the first and last rows"
        );
    }
}
