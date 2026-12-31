//! Lists favourite and recent folders as a tree.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use iced::widget::{button, column, container, row, scrollable, space, text};
use iced::{Center, Element, Fill, Task};
use phocoto_core::folder;

use crate::i18n::Strings;
use crate::icon::{Icon, icon};
use crate::jobs::{self, Problem};
use crate::settings::Settings;
use crate::style::{self, Activity};
use crate::widgets::{heading, icon_button, icon_toggle, labelled};

pub(crate) const WIDTH: f32 = 248.0;
const INDENT: f32 = 14.0;

#[derive(Debug, Clone)]
pub(crate) enum Message {
    Open(PathBuf),
    Toggle(PathBuf),
    Listed(PathBuf, Result<Arc<[PathBuf]>, Problem>),
    ChooseFolder,
    ShowSettings,
    Hide,
}

/// Which folders are unfolded.
#[derive(Debug, Default)]
pub(crate) struct Sidebar {
    open: HashSet<PathBuf>,
    children: HashMap<PathBuf, Arc<[PathBuf]>>,
}

impl Sidebar {
    /// Folds or unfolds a folder.
    pub(crate) fn toggle(&mut self, path: PathBuf) -> Task<Message> {
        if self.open.remove(&path) {
            return Task::none();
        }
        self.open.insert(path.clone());
        let target = path.clone();
        jobs::run(move || folder::subfolders(&target).map(Arc::from))
            .map(move |result| Message::Listed(path.clone(), result))
    }

    pub(crate) fn store(&mut self, path: PathBuf, children: Result<Arc<[PathBuf]>, Problem>) {
        self.children.insert(path, children.unwrap_or_default());
    }

    /// Refreshes the children of all currently unfolded folders.
    pub(crate) fn refresh(&self) -> Task<Message> {
        Task::batch(self.open.iter().cloned().map(|path| {
            let target = path.clone();
            jobs::run(move || folder::subfolders(&target).map(Arc::from))
                .map(move |result| Message::Listed(path.clone(), result))
        }))
    }

    pub(crate) fn view<'a>(
        &'a self,
        settings: &'a Settings,
        current: Option<&'a Path>,
        strings: &'static Strings,
        in_settings: Activity,
    ) -> Element<'a, Message> {
        let header = row![
            text("Phocoto").size(16).font(style::BOLD),
            space().width(Fill),
            icon_toggle(
                Icon::Settings,
                strings.settings,
                Message::ShowSettings,
                in_settings
            ),
            icon_button(Icon::PanelLeft, strings.toggle_sidebar, Some(Message::Hide)),
        ]
        .align_y(Center)
        .padding(iced::Padding::ZERO.left(8));

        let open = labelled(Icon::FolderOpen, strings.open_folder)
            .width(Fill)
            .style(style::secondary)
            .on_press(Message::ChooseFolder);

        let mut folders = column![].spacing(1);
        for (title, paths) in [
            (strings.pinned, &settings.pinned),
            (strings.recent, &settings.recent),
        ] {
            if paths.is_empty() {
                continue;
            }
            folders = folders.push(container(heading(title)).padding([8, 8]));
            for path in paths {
                folders = self.push_folder(folders, path, 0.0, current);
            }
            folders = folders.push(space().height(8));
        }
        container(
            column![
                header,
                open,
                scrollable(folders).style(style::scroll).height(Fill)
            ]
            .spacing(12)
            .padding(12),
        )
        .width(WIDTH)
        .height(Fill)
        .style(style::side)
        .into()
    }

    fn push_folder<'a>(
        &'a self,
        mut list: iced::widget::Column<'a, Message>,
        path: &'a PathBuf,
        indent: f32,
        current: Option<&'a Path>,
    ) -> iced::widget::Column<'a, Message> {
        let open = self.open.contains(path);
        let selected = current == Some(path);
        let children = self.children.get(path);
        let childless = children.is_some_and(|children| children.is_empty());
        let arrow: Element<'a, Message> = if open && childless {
            space().width(20).into()
        } else {
            let symbol = if open {
                Icon::ChevronDown
            } else {
                Icon::ChevronRight
            };
            button(icon(symbol, 14.0).style(style::muted))
                .padding(3)
                .style(style::quiet)
                .on_press_with(move || Message::Toggle(path.clone()))
                .into()
        };
        let name = text(folder::display_name(path))
            .size(14)
            .wrapping(text::Wrapping::None);
        let symbol = if selected {
            icon(Icon::FolderOpen, 16.0).style(style::accent)
        } else {
            icon(Icon::Folder, 16.0).style(style::muted)
        };
        list = list.push(
            button(row![arrow, symbol, name].spacing(6).align_y(Center))
                .width(Fill)
                .clip(true)
                .padding(iced::Padding::from([4, 4]).left(4.0 + indent))
                .style(style::choice(selected.into()))
                .on_press_with(move || Message::Open(path.clone())),
        );
        if let (true, Some(children)) = (open, children) {
            for child in children.iter() {
                list = self.push_folder(list, child, indent + INDENT, current);
            }
        }
        list
    }
}
