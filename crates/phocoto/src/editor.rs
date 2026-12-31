//! Changes a photo: colours, crop, background and size.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use iced::widget::{
    button, canvas, column, container, mouse_area, pick_list, row, scrollable, shader, slider,
    space, stack, text, text_input,
};
use iced::{Center, Element, Fill, Task, mouse};
use phocoto_core::edit::{Background, Crop, Edit, History, Tone};
use phocoto_core::export::{Output, Target};
use phocoto_core::format::Format;
use phocoto_core::matting::Remover;
use phocoto_core::{Cancel, Error, Mask, Size, cut_out};

use crate::crop_tool::{self, CropCache, CropTool, Shape};
use crate::geometry::Camera;
use crate::i18n::Strings;
use crate::icon::{Icon, icon};
use crate::jobs::{self, Problem};
use crate::photo_view::{Gesture, PhotoView, Picture};
use crate::style;
use crate::viewer::{Loaded, Motion};
use crate::widgets::{filler, heading, hint, icon_button, labelled, separator, wide};

pub(crate) const PANEL: f32 = 304.0;
/// Resolution of the preview. Enough to judge details, a fraction of the memory.
const PREVIEW: Size = Size::new(3200, 3200);
const JPEG_QUALITY: u8 = 92;
/// Subjects smaller than this share of the photo are most likely mistakes.
const SMALLEST_SUBJECT: f32 = 0.002;
const SWATCHES: [[u8; 3]; 9] = [
    [255, 255, 255],
    [242, 242, 240],
    [0, 0, 0],
    [214, 232, 250],
    [47, 111, 222],
    [214, 240, 222],
    [253, 236, 200],
    [250, 221, 226],
    [201, 60, 55],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tab {
    Adjust,
    Crop,
    Background,
    Size,
}

/// One slider of the colour tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Control {
    Brightness,
    Contrast,
    Saturation,
    Warmth,
    Sharpness,
}

impl Control {
    const ALL: [Self; 5] = [
        Self::Brightness,
        Self::Contrast,
        Self::Saturation,
        Self::Warmth,
        Self::Sharpness,
    ];

    const fn value(self, tone: &mut Tone) -> &mut f32 {
        match self {
            Self::Brightness => &mut tone.brightness,
            Self::Contrast => &mut tone.contrast,
            Self::Saturation => &mut tone.saturation,
            Self::Warmth => &mut tone.warmth,
            Self::Sharpness => &mut tone.sharpness,
        }
    }

    const fn label(self, strings: &'static Strings) -> (Icon, &'static str) {
        match self {
            Self::Brightness => (Icon::Sun, strings.brightness),
            Self::Contrast => (Icon::Contrast, strings.contrast),
            Self::Saturation => (Icon::Droplet, strings.saturation),
            Self::Warmth => (Icon::Thermometer, strings.warmth),
            Self::Sharpness => (Icon::Sparkles, strings.sharpness),
        }
    }
}

/// Shape of the crop frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Ratio {
    Free,
    Original,
    /// Width and height, turned to match the orientation of the photo.
    Fixed(u8, u8),
}

impl Ratio {
    const ALL: [Self; 6] = [
        Self::Free,
        Self::Original,
        Self::Fixed(1, 1),
        Self::Fixed(4, 3),
        Self::Fixed(3, 2),
        Self::Fixed(16, 9),
    ];

    fn label(self, strings: &'static Strings) -> String {
        match self {
            Self::Free => strings.ratio_free.to_owned(),
            Self::Original => strings.ratio_original.to_owned(),
            Self::Fixed(1, 1) => strings.ratio_square.to_owned(),
            Self::Fixed(width, height) => format!("{width}:{height}"),
        }
    }

    /// Width divided by height for a photo of the given size.
    fn value(self, frame: Size) -> Option<f32> {
        let own = crop_tool::ratio(frame);
        match self {
            Self::Free => None,
            Self::Original => Some(own),
            Self::Fixed(width, height) => {
                let ratio = f32::from(width) / f32::from(height);
                Some(if own < 1.0 { 1.0 / ratio } else { ratio })
            }
        }
    }
}

/// Whether the unedited photo is shown for comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Comparison {
    Original,
    Edited,
}

#[derive(Debug, Clone)]
pub(crate) enum Message {
    SourceLoaded(Result<Arc<Loaded>, Problem>),
    ShowTab(Tab),
    Tone(Control, f32),
    /// A slider or the crop frame was released.
    GestureDone,
    ResetTone,
    TurnLeft,
    TurnRight,
    FlipHorizontal,
    FlipVertical,
    Straighten(f32),
    Shape(Ratio),
    Frame(crop_tool::Message),
    RemoveBackground,
    CancelRemoval,
    Removed(Result<Subject, Problem>),
    Background(Background),
    LongestEdge(Option<u32>),
    CustomEdge(String),
    Undo,
    Redo,
    Compare(Comparison),
    ChooseOutput(Output),
    SaveCopy,
    SaveOver,
    Close,
    /// Stops what is running, or closes the editor.
    Escape,
    /// The preview has nothing to do with this gesture.
    Ignored,
}

impl Message {
    /// Whether the message changes what is saved.
    const fn is_edit(&self) -> bool {
        matches!(
            self,
            Self::Tone(..)
                | Self::ResetTone
                | Self::TurnLeft
                | Self::TurnRight
                | Self::FlipHorizontal
                | Self::FlipVertical
                | Self::Straighten(_)
                | Self::Shape(_)
                | Self::Frame(crop_tool::Message::Changed(_))
                | Self::RemoveBackground
                | Self::Background(_)
                | Self::LongestEdge(_)
                | Self::CustomEdge(_)
                | Self::Undo
                | Self::Redo
        )
    }
}

/// What the app has to do after a message.
#[derive(Debug)]
pub(crate) enum Action {
    None,
    Run(Task<Message>),
    SaveCopy(Target),
    ConfirmReplace,
    Close,
}

/// The person or object that stays when the background is removed.
#[derive(Debug, Clone)]
pub(crate) struct Subject {
    mask: Arc<Mask>,
    /// The preview without its background.
    preview: Picture,
}

#[derive(Debug)]
enum Removal {
    Idle,
    Working(Cancel),
    Done(Subject),
    Failed(Problem),
    NothingFound,
    Unavailable,
}

/// The state of the editor.
#[derive(Debug)]
pub(crate) struct Editor {
    path: PathBuf,
    format: Format,
    motion: Motion,
    full_size: Size,
    source: Picture,
    source_cancel: Cancel,
    is_source_ready: bool,
    history: History,
    /// The edit before the current slider movement.
    before_gesture: Option<Edit>,
    tab: Tab,
    ratio: Ratio,
    comparison: Comparison,
    removal: Removal,
    output: Option<Output>,
    custom_edge: String,
    progress: Progress,
    crop_cache: CropCache,
}

/// Whether the photo is being saved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Progress {
    Editing,
    Saving,
}

impl Drop for Editor {
    fn drop(&mut self) {
        self.source_cancel.cancel();
        if let Removal::Working(cancel) = &self.removal {
            cancel.cancel();
        }
    }
}

impl Editor {
    /// Starts editing the photo that is on screen.
    pub(crate) fn new(
        path: PathBuf,
        loaded: &Loaded,
        motion: Motion,
        first: Edit,
    ) -> (Self, Task<Message>) {
        let file = path.clone();
        let source_cancel = Cancel::default();
        let cancel = source_cancel.clone();
        let load = jobs::run(move || Loaded::read(&file, Some(PREVIEW), &cancel))
            .map(Message::SourceLoaded);
        let source = if loaded.picture.size().width > PREVIEW.width
            || loaded.picture.size().height > PREVIEW.height
        {
            loaded
                .picture
                .pixels()
                .clone()
                .fitted(PREVIEW)
                .map_or_else(|_| loaded.picture.clone(), Picture::new)
        } else {
            loaded.picture.clone()
        };
        let mut history = History::default();
        history.apply(first);
        let editor = Self {
            path,
            format: loaded.format,
            motion,
            full_size: loaded.full_size,
            source,
            source_cancel,
            is_source_ready: false,
            history,
            before_gesture: None,
            tab: Tab::Adjust,
            ratio: Ratio::Free,
            comparison: Comparison::Edited,
            removal: Removal::Idle,
            output: None,
            custom_edge: String::new(),
            progress: Progress::Editing,
            crop_cache: CropCache::default(),
        };
        (editor, load)
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn edit(&self) -> Edit {
        self.history.current()
    }

    pub(crate) fn mask(&self) -> Option<Arc<Mask>> {
        match &self.removal {
            Removal::Done(subject) => Some(Arc::clone(&subject.mask)),
            _ => None,
        }
    }

    /// Drawings are saved as large as they are shown.
    pub(crate) fn drawing_size(&self) -> Option<Size> {
        (self.format == Format::Svg).then_some(self.full_size)
    }

    pub(crate) const fn quality() -> u8 {
        JPEG_QUALITY
    }

    /// Whether leaving would lose something.
    pub(crate) fn has_changes(&self) -> bool {
        self.edit() != Edit::default()
    }

    /// What replacing the original loses. Turning a JPEG keeps its image data.
    pub(crate) fn replace_loss(&self, strings: &'static Strings) -> Option<&'static str> {
        match Output::same_as(self.format)? {
            Output::Jpeg if self.edit().only_turns() => None,
            Output::Jpeg => Some(strings.replace_loss_jpeg),
            Output::Png => Some(strings.replace_loss_png),
            Output::WebP => Some(strings.replace_loss_webp),
        }
    }

    pub(crate) const fn set_progress(&mut self, progress: Progress) {
        self.progress = progress;
    }

    #[cfg(test)]
    pub(crate) const fn progress(&self) -> Progress {
        self.progress
    }

    #[cfg(test)]
    pub(crate) const fn is_source_ready(&self) -> bool {
        self.is_source_ready
    }

    /// Size of the saved photo as the panel shows it.
    #[cfg(test)]
    pub(crate) fn size(&self) -> Size {
        self.edit().output_size(self.full_size)
    }

    #[cfg(test)]
    pub(crate) const fn ratio(&self) -> Ratio {
        self.ratio
    }

    /// Delivers a subject that covers the whole photo.
    #[cfg(test)]
    pub(crate) fn finish_with_everything(&mut self) {
        let mask = Mask::new(vec![255; 1024 * 1024]).expect("square");
        self.finish_removal(Ok(Subject {
            mask: Arc::new(mask),
            preview: self.source.clone(),
        }));
    }

    /// The chosen file type, or the best one for the current edit.
    fn output(&self) -> Output {
        self.output.unwrap_or_else(|| {
            let is_transparent = self.edit().can_be_transparent(self.source.pixels());
            match Output::same_as(self.format) {
                Some(Output::Jpeg) | None if is_transparent => Output::Png,
                Some(output) => output,
                None => Output::Jpeg,
            }
        })
    }

    /// Applies the undo and redo shortcuts and buttons.
    pub(crate) fn update(
        &mut self,
        message: Message,
        remover: Option<&Arc<Remover>>,
        strings: &'static Strings,
    ) -> Action {
        // The editor closes after saving, which would lose the change.
        if self.progress == Progress::Saving && message.is_edit() {
            return Action::None;
        }
        let edit = self.edit();
        match message {
            Message::SourceLoaded(result) => {
                if let Ok(loaded) = result {
                    self.source = loaded.picture.clone();
                }
                self.is_source_ready = true;
            }
            Message::ShowTab(tab) => {
                self.flush_gesture();
                self.tab = tab;
                if tab == Tab::Background
                    && matches!(self.removal, Removal::Idle)
                    && let Some(remover) = remover.map(Arc::clone)
                {
                    let prepare = move || {
                        remover.prepare();
                        Ok(())
                    };
                    return Action::Run(jobs::run(prepare).map(|_| Message::Ignored));
                }
            }
            Message::Tone(control, value) => {
                let mut tone = edit.tone;
                *control.value(&mut tone) = value / 100.0;
                self.preview(Edit { tone, ..edit });
            }
            Message::Straighten(degrees) => self.preview(Edit {
                straighten: degrees,
                ..edit
            }),
            Message::Frame(crop_tool::Message::Changed(crop)) => {
                self.preview(Edit { crop, ..edit });
            }
            Message::GestureDone | Message::Frame(crop_tool::Message::Done) => {
                self.flush_gesture();
            }
            Message::ResetTone => self.apply_edit(Edit {
                tone: Tone::default(),
                ..edit
            }),
            Message::TurnLeft => self.turn(edit.turned_left()),
            Message::TurnRight => self.turn(edit.turned_right()),
            Message::FlipHorizontal => self.apply_edit(edit.flipped_horizontally()),
            Message::FlipVertical => self.apply_edit(edit.flipped_vertically()),
            Message::Shape(ratio) => {
                self.ratio = ratio;
                let frame = edit.frame(self.full_size);
                if let Some(ratio) = ratio.value(frame) {
                    let crop = Crop::centered(frame, ratio);
                    self.apply_edit(Edit { crop, ..edit });
                }
            }
            Message::RemoveBackground => return self.remove_background(remover),
            Message::CancelRemoval => self.stop_removal(),
            Message::Removed(result) => self.finish_removal(result),
            Message::Background(background) => self.apply_edit(Edit { background, ..edit }),
            Message::LongestEdge(longest_edge) => {
                self.custom_edge.clear();
                self.apply_edit(Edit {
                    longest_edge,
                    ..edit
                });
            }
            Message::CustomEdge(input) => self.type_edge(input),
            Message::Undo => {
                self.flush_gesture();
                self.history.undo();
                self.sync_custom_edge();
                self.sync_ratio();
            }
            Message::Redo => {
                self.flush_gesture();
                self.history.redo();
                self.sync_custom_edge();
                self.sync_ratio();
            }
            Message::Compare(comparison) => self.comparison = comparison,
            Message::ChooseOutput(output) => self.output = Some(output),
            Message::SaveCopy if self.progress != Progress::Saving => {
                self.flush_gesture();
                return Action::SaveCopy(Target::Copy {
                    output: self.output(),
                    label: strings.copy_label.to_owned(),
                });
            }
            Message::SaveOver if self.progress != Progress::Saving => {
                self.flush_gesture();
                return Action::ConfirmReplace;
            }
            Message::SaveCopy | Message::SaveOver | Message::Ignored => {}
            Message::Escape if matches!(self.removal, Removal::Working(_)) => self.stop_removal(),
            Message::Escape | Message::Close => return Action::Close,
        }
        Action::None
    }

    fn flush_gesture(&mut self) {
        if let Some(before) = self.before_gesture.take() {
            self.history.commit(before);
        }
    }

    fn apply_edit(&mut self, edit: Edit) {
        self.flush_gesture();
        self.history.apply(edit);
    }

    fn sync_custom_edge(&mut self) {
        match self.edit().longest_edge {
            Some(edge) if self.custom_edge.parse::<u32>().ok() == Some(edge) => {}
            None | Some(2560 | 1600 | 1080) => self.custom_edge.clear(),
            Some(edge) => self.custom_edge = edge.to_string(),
        }
    }

    fn sync_ratio(&mut self) {
        let edit = self.edit();
        let frame = edit.frame(self.full_size);
        let Some(expected) = self.ratio.value(frame) else {
            return;
        };
        let actual =
            (edit.crop.width * crop_tool::ratio(frame)) / edit.crop.height.max(f32::EPSILON);
        if (actual / expected - 1.0).abs() > 1e-2 {
            self.ratio = Ratio::Free;
        }
    }

    fn preview(&mut self, edit: Edit) {
        let before = self.edit();
        self.before_gesture.get_or_insert(before);
        self.history.preview(edit);
    }

    /// A turned frame has a turned shape, which no longer fits the selection.
    fn turn(&mut self, edit: Edit) {
        self.ratio = Ratio::Free;
        self.apply_edit(edit);
    }

    fn type_edge(&mut self, input: String) {
        if !input.chars().all(|character| character.is_ascii_digit()) || input.len() > 5 {
            return;
        }
        self.custom_edge = input;
        let edge = self
            .custom_edge
            .parse()
            .ok()
            .filter(|edge: &u32| *edge >= 16);
        let edit = self.edit();
        if edit.longest_edge != edge {
            self.preview(Edit {
                longest_edge: edge,
                ..edit
            });
        }
    }

    fn remove_background(&mut self, remover: Option<&Arc<Remover>>) -> Action {
        let Some(remover) = remover.map(Arc::clone) else {
            self.removal = Removal::Unavailable;
            return Action::None;
        };
        let cancel = Cancel::default();
        self.removal = Removal::Working(cancel.clone());
        let source = self.source.clone();
        Action::Run(
            jobs::run(move || {
                let mask = remover.find_subject(source.pixels(), &cancel)?;
                let cut = cut_out(source.pixels().clone(), &mask)?;
                Ok(Subject {
                    mask: Arc::new(mask),
                    preview: Picture::new(cut),
                })
            })
            .map(Message::Removed),
        )
    }

    fn stop_removal(&mut self) {
        if let Removal::Working(cancel) = &self.removal {
            cancel.cancel();
        }
        self.removal = Removal::Idle;
    }

    fn finish_removal(&mut self, result: Result<Subject, Problem>) {
        // Cancelled work can still deliver a result, even after new work started.
        if !matches!(self.removal, Removal::Working(_)) {
            return;
        }
        self.removal = match result {
            Err(problem) if matches!(*problem, Error::Cancelled) => return,
            Ok(subject) if subject.mask.coverage() < SMALLEST_SUBJECT => Removal::NothingFound,
            Ok(subject) => {
                self.apply_edit(Edit {
                    background: Background::Transparent,
                    ..self.edit()
                });
                Removal::Done(subject)
            }
            Err(problem) => Removal::Failed(problem),
        };
    }

    /// The edited photo.
    pub(crate) fn view_photo(
        &self,
        scale_factor: f32,
        checker: [[f32; 3]; 2],
    ) -> Element<'_, Message> {
        let is_cropping = self.tab == Tab::Crop && self.comparison == Comparison::Edited;
        let edit = match self.comparison {
            Comparison::Original => Edit::default(),
            Comparison::Edited if is_cropping => Edit {
                crop: Crop::FULL,
                ..self.edit()
            },
            Comparison::Edited => self.edit(),
        };
        let picture = match (&self.removal, edit.background) {
            (_, Background::Original) => &self.source,
            (Removal::Done(subject), _) => &subject.preview,
            _ => &self.source,
        };
        let size = edit.cropped_size(self.full_size);
        let photo = shader(PhotoView {
            picture: picture.clone(),
            size,
            camera: Camera::default(),
            edit,
            scale_factor,
            checker,
        })
        .width(Fill)
        .height(Fill);
        let photo = Element::from(photo).map(|_: Gesture| Message::Ignored);
        let photo = container(photo).padding(crop_tool::MARGIN);
        if !is_cropping {
            return photo.into();
        }
        let tool = canvas(CropTool {
            crop: self.edit().crop,
            size,
            shape: match self.ratio {
                Ratio::Free => Shape::Free,
                _ => Shape::Locked,
            },
            scale_factor,
            cache: &self.crop_cache,
        })
        .width(Fill)
        .height(Fill);
        stack![photo, Element::from(tool).map(Message::Frame)].into()
    }

    /// The controls next to the photo.
    pub(crate) fn view_panel<'a>(&'a self, strings: &'static Strings) -> Element<'a, Message> {
        let compare = mouse_area(hint(
            container(icon(Icon::Eye, 18.0))
                .center(34)
                .style(style::pressable(
                    (self.comparison == Comparison::Original).into(),
                )),
            strings.compare,
        ))
        .interaction(mouse::Interaction::Pointer)
        .on_press(Message::Compare(Comparison::Original))
        .on_release(Message::Compare(Comparison::Edited))
        .on_exit(Message::Compare(Comparison::Edited));
        let has_pending = self
            .before_gesture
            .is_some_and(|before| before != self.edit());
        let undo = (self.history.can_undo() || has_pending).then_some(Message::Undo);
        let redo = self.history.can_redo().then_some(Message::Redo);
        let header = row![
            text(strings.edit).size(16).font(style::BOLD),
            filler(),
            compare,
            icon_button(Icon::Undo2, strings.undo, undo),
            icon_button(Icon::Redo2, strings.redo, redo),
            icon_button(Icon::X, strings.close_editor, Some(Message::Close)),
        ]
        .align_y(Center)
        .spacing(2);

        let tabs = row([
            (Tab::Adjust, Icon::SlidersHorizontal, strings.tab_adjust),
            (Tab::Crop, Icon::Crop, strings.tab_crop),
            (Tab::Background, Icon::WandSparkles, strings.tab_background),
            (Tab::Size, Icon::Scaling, strings.tab_size),
        ]
        .map(|(tab, symbol, label)| {
            button(
                column![icon(symbol, 18.0), text(label).size(12)]
                    .spacing(5)
                    .align_x(Center)
                    .width(Fill),
            )
            .width(Fill)
            .padding([8, 2])
            .style(style::choice((self.tab == tab).into()))
            .on_press(Message::ShowTab(tab))
            .into()
        }))
        .spacing(4);

        let content = match self.tab {
            Tab::Adjust => self.view_adjust(strings),
            Tab::Crop => self.view_crop(strings),
            Tab::Background => self.view_background(strings),
            Tab::Size => self.view_size(strings),
        };
        container(column![
            container(column![header, tabs].spacing(12)).padding(14),
            separator(),
            scrollable(container(content).padding(18).width(Fill))
                .style(style::scroll)
                .height(Fill),
            separator(),
            container(self.view_save(strings)).padding(14),
        ])
        .width(PANEL)
        .height(Fill)
        .style(style::side)
        .into()
    }

    fn view_adjust<'a>(&self, strings: &'static Strings) -> Element<'a, Message> {
        let mut tone = self.edit().tone;
        let sliders = Control::ALL.map(|control| {
            let value = (*control.value(&mut tone) * 100.0).round();
            let lowest = if control == Control::Sharpness {
                0.0
            } else {
                -100.0
            };
            let (symbol, label) = control.label(strings);
            column![
                row![
                    icon(symbol, 15.0).style(style::muted),
                    text(label),
                    filler(),
                    text(value.to_string()).style(style::muted),
                ]
                .spacing(8)
                .align_y(Center),
                slider(lowest..=100.0, value, move |value| Message::Tone(
                    control, value
                ))
                .default(0.0_f32)
                .on_release(Message::GestureDone)
                .style(style::range),
            ]
            .spacing(8)
            .into()
        });
        let reset = (self.edit().tone != Tone::default()).then_some(Message::ResetTone);
        column![
            column(sliders).spacing(20),
            wide(strings.reset)
                .style(style::secondary)
                .on_press_maybe(reset),
        ]
        .spacing(22)
        .into()
    }

    fn view_crop<'a>(&self, strings: &'static Strings) -> Element<'a, Message> {
        let turns = row![
            icon_button(Icon::RotateCcw, strings.turn_left, Some(Message::TurnLeft)),
            icon_button(Icon::RotateCw, strings.turn_right, Some(Message::TurnRight)),
            icon_button(
                Icon::FlipHorizontal2,
                strings.flip_horizontal,
                Some(Message::FlipHorizontal)
            ),
            icon_button(
                Icon::FlipVertical2,
                strings.flip_vertical,
                Some(Message::FlipVertical)
            ),
        ]
        .spacing(8);
        let shapes = row(Ratio::ALL.map(|ratio| {
            button(text(ratio.label(strings)).size(13))
                .padding([6, 10])
                .style(style::chip((self.ratio == ratio).into()))
                .on_press(Message::Shape(ratio))
                .into()
        }))
        .spacing(6)
        .wrap();
        let degrees = self.edit().straighten;
        column![
            text(strings.crop_help).size(13).style(style::muted),
            column![heading(strings.ratio), shapes].spacing(10),
            column![heading(strings.turn_and_flip), turns].spacing(8),
            column![
                row![
                    heading(strings.straighten),
                    filler(),
                    text(format!("{degrees:.1}°")).size(13).style(style::muted),
                ],
                slider(-45.0..=45.0, degrees, Message::Straighten)
                    .step(0.5_f32)
                    .default(0.0_f32)
                    .on_release(Message::GestureDone)
                    .style(style::range),
            ]
            .spacing(10),
        ]
        .spacing(24)
        .into()
    }

    fn view_background<'a>(&self, strings: &'static Strings) -> Element<'a, Message> {
        let start = |note: Option<&'a str>| -> Element<'a, Message> {
            let ready = self.is_source_ready.then_some(Message::RemoveBackground);
            let mut content = column![
                text(strings.remove_background_help).style(style::muted),
                labelled(Icon::WandSparkles, strings.remove_background)
                    .width(Fill)
                    .style(style::primary)
                    .on_press_maybe(ready),
            ]
            .spacing(16);
            if let Some(note) = note {
                content = content.push(
                    container(text(note).size(13))
                        .padding(12)
                        .width(Fill)
                        .style(style::note),
                );
            }
            content.into()
        };
        match &self.removal {
            Removal::Idle => start(None),
            Removal::NothingFound => start(Some(strings.no_subject)),
            Removal::Unavailable => start(Some(strings.removal_unavailable)),
            Removal::Failed(problem) => start(Some(strings.problem(problem).1)),
            Removal::Working(_) => column![
                row![
                    icon(Icon::WandSparkles, 16.0).style(style::accent),
                    text(strings.removing_background)
                ]
                .spacing(8)
                .align_y(Center),
                wide(strings.cancel)
                    .style(style::secondary)
                    .on_press(Message::CancelRemoval),
            ]
            .spacing(16)
            .into(),
            Removal::Done(_) => self.view_new_background(strings),
        }
    }

    fn view_new_background<'a>(&self, strings: &'static Strings) -> Element<'a, Message> {
        let current = self.edit().background;
        let choice = |label: &'a str, background: Background| {
            wide(label)
                .style(style::chip((current == background).into()))
                .on_press(Message::Background(background))
        };
        let colors = row(SWATCHES.map(|color| {
            let background = Background::Color(color);
            button(space())
                .width(32)
                .height(32)
                .style(style::swatch(color, (current == background).into()))
                .on_press(Message::Background(background))
                .into()
        }))
        .spacing(10)
        .wrap()
        .vertical_spacing(10);
        column![
            heading(strings.new_background),
            choice(strings.background_transparent, Background::Transparent),
            colors,
            choice(strings.background_original, Background::Original),
        ]
        .spacing(14)
        .into()
    }

    fn view_size<'a>(&self, strings: &'static Strings) -> Element<'a, Message> {
        let edit = self.edit();
        let choices = [
            (strings.size_original, None),
            (strings.size_large, Some(2560)),
            (strings.size_medium, Some(1600)),
            (strings.size_small, Some(1080)),
        ]
        .map(|(label, edge)| {
            button(text(label))
                .width(Fill)
                .padding([9, 12])
                .style(style::chip(
                    (edit.longest_edge == edge && self.custom_edge.is_empty()).into(),
                ))
                .on_press(Message::LongestEdge(edge))
                .into()
        });
        let result = edit.output_size(self.full_size);
        column![
            column(choices).spacing(6),
            column![
                heading(strings.size_custom),
                text_input("1200", &self.custom_edge)
                    .on_input(Message::CustomEdge)
                    .padding([9, 12])
                    .style(style::field),
            ]
            .spacing(8),
            row![
                text(strings.size_result).style(style::muted),
                filler(),
                text(format!("{} × {}", result.width, result.height)).font(style::MEDIUM),
            ],
        ]
        .spacing(20)
        .into()
    }

    fn view_save<'a>(&self, strings: &'static Strings) -> Element<'a, Message> {
        let output = self.output();
        let label = |output| OutputLabel {
            output,
            text: match output {
                Output::Jpeg => strings.type_jpeg,
                Output::Png => strings.type_png,
                Output::WebP => strings.type_webp,
            },
        };
        let types = pick_list(
            [Output::Jpeg, Output::Png, Output::WebP].map(label),
            Some(label(output)),
            |choice| Message::ChooseOutput(choice.output),
        )
        .width(Fill)
        .text_size(13)
        .padding([8, 12])
        .style(style::select)
        .menu_style(style::select_menu);
        let mut content = column![heading(strings.file_type), types].spacing(8);
        let is_transparent = self.edit().can_be_transparent(self.source.pixels());
        if is_transparent && !output.supports_transparency() {
            content = content.push(text(strings.jpeg_is_opaque).size(12).style(style::muted));
        }
        if self.motion == Motion::Moving {
            content = content.push(text(strings.only_first_frame).size(12).style(style::muted));
        }
        if self.progress == Progress::Saving {
            return content
                .push(wide(strings.saving).style(style::primary))
                .into();
        }
        let can_save = self.has_changes() || self.output.is_some();
        content = content.push(
            wide(strings.save_copy)
                .style(style::primary)
                .on_press_maybe(can_save.then_some(Message::SaveCopy)),
        );
        if self.motion == Motion::Still && Output::same_as(self.format).is_some() {
            content = content.push(
                wide(strings.save_over)
                    .style(style::quiet)
                    .on_press_maybe(self.has_changes().then_some(Message::SaveOver)),
            );
        }
        content.into()
    }
}

/// A file type with its explanation.
#[derive(Debug, Clone, Copy)]
struct OutputLabel {
    output: Output,
    text: &'static str,
}

impl PartialEq for OutputLabel {
    fn eq(&self, other: &Self) -> bool {
        self.output == other.output
    }
}

impl std::fmt::Display for OutputLabel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.text)
    }
}
