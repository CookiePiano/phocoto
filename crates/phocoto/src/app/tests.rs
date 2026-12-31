//! Uses the app like a person: looks for texts, clicks them and presses keys.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use iced::futures::StreamExt as _;
use iced::futures::executor::block_on;
use iced::keyboard::Modifiers;
use iced::keyboard::key::{Code, Physical};
use iced_test::Simulator;
use iced_test::runtime::{Action, task};
use phocoto_core::{Pixels, Size};
use tempfile::TempDir;

use super::*;
use crate::editor::Control;
use crate::viewer::Motion;

const PATIENCE: Duration = Duration::from_secs(20);

struct Person {
    app: App,
    results: Receiver<Message>,
    sender: Sender<Message>,
    folder: TempDir,
}

impl Person {
    /// Opens the app for the first time.
    fn new() -> Self {
        Self::start(Settings::default(), |_| None)
    }

    /// Opens a folder with three photos.
    fn in_gallery(language: Language) -> Self {
        Self::start(known(language), |folder| Some(folder.to_path_buf()))
    }

    /// Opens the second of three photos.
    fn at_photo(language: Language) -> Self {
        let mut person = Self::start(known(language), |folder| Some(folder.join("2.png")));
        person.wait_for("the photo", |app| {
            app.viewer().loaded().is_some() && app.gallery.entries().len() == 3
        });
        person
    }

    fn start(settings: Settings, target: impl FnOnce(&Path) -> Option<PathBuf>) -> Self {
        let folder = tempfile::tempdir().expect("temporary folder");
        let photos = folder.path().join("photos");
        std::fs::create_dir(&photos).expect("writable");
        for (name, color) in [
            ("1.png", [200, 30, 30, 255]),
            ("2.png", [30, 200, 30, 255]),
            ("3.png", [30, 30, 200, 255]),
        ] {
            let job = Job {
                source: write_svg(&folder, color),
                edit: Edit::default(),
                mask: None,
                drawing_size: None,
                quality: 90,
                target: Target::Copy {
                    output: phocoto_core::export::Output::Png,
                    label: "photo".to_owned(),
                },
            };
            let photo = export::save(&job, &Cancel::default()).expect("saves");
            std::fs::rename(photo, photos.join(name)).expect("same disk");
        }
        let file = folder.path().join("settings.toml");
        let target = target(&photos);
        let (app, task) = App::new(settings, Some(file), target);
        let (sender, results) = channel();
        let person = Self {
            app,
            results,
            sender,
            folder,
        };
        person.run(task);
        person
    }

    fn photos(&self) -> PathBuf {
        self.folder.path().join("photos")
    }

    fn run(&self, task: Task<Message>) {
        let Some(mut stream) = task::into_stream(task) else {
            return;
        };
        let sender = self.sender.clone();
        std::thread::spawn(move || {
            block_on(async {
                while let Some(action) = stream.next().await {
                    if let Action::Output(message) = action
                        && sender.send(message).is_err()
                    {
                        return;
                    }
                }
            });
        });
    }

    fn send(&mut self, message: Message) {
        let task = self.app.update(message);
        self.run(task);
    }

    fn wait_for(&mut self, what: &str, done: impl Fn(&App) -> bool) {
        let end = Instant::now() + PATIENCE;
        while !done(&self.app) {
            let rest = end.saturating_duration_since(Instant::now());
            let message = self
                .results
                .recv_timeout(rest)
                .unwrap_or_else(|_| panic!("waited too long for {what}"));
            self.send(message);
        }
    }

    fn screen(&self) -> Simulator<'_, Message> {
        let settings = iced::Settings {
            fonts: style::FONTS
                .into_iter()
                .chain([crate::icon::FONT])
                .map(Into::into)
                .collect(),
            default_font: style::REGULAR,
            ..iced::Settings::default()
        };
        Simulator::with_size(settings, self.app.window_size, self.app.view())
    }

    fn sees(&self, text: &str) -> bool {
        self.screen().find(text).is_ok()
    }

    fn click(&mut self, text: &str) {
        let mut screen = self.screen();
        screen
            .click(text)
            .unwrap_or_else(|error| panic!("cannot click {text}: {error}"));
        let messages: Vec<_> = screen.into_messages().collect();
        for message in messages {
            self.send(message);
        }
    }

    fn press(&mut self, key: Named) {
        self.send(Message::Key(
            Key::Named(key),
            Physical::Code(Code::Fn),
            Modifiers::empty(),
        ));
    }
}

fn known(language: Language) -> Settings {
    Settings {
        language: Some(language),
        ..Settings::default()
    }
}

fn write_svg(folder: &TempDir, [red, green, blue, _]: [u8; 4]) -> PathBuf {
    let path = folder.path().join("source.svg");
    let svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="90" height="60"><rect width="90" height="60" fill="rgb({red},{green},{blue})"/></svg>"#
    );
    std::fs::write(&path, svg).expect("writable");
    path
}

fn open(path: &Path) -> Pixels {
    phocoto_core::decode::decode(path, None, &Cancel::default())
        .expect("decodes")
        .pixels
}

impl App {
    fn viewer(&self) -> &Viewer {
        self.viewer.as_ref().expect("a photo is open")
    }
}

#[test]
fn first_start_should_remember_language_and_folder() {
    let mut person = Person::new();
    person.click("English");
    assert!(person.sees("Welcome to Phocoto"), "changes at once");
    person.send(Message::OpenPath(person.photos()));
    person.wait_for("the photos", |app| app.gallery.entries().len() == 3);
    let saved = Settings::load(&person.folder.path().join("settings.toml"));
    assert_eq!(
        (saved.language, saved.last_folder),
        (Some(Language::English), Some(person.photos())),
        "asks only once"
    );
}

#[test]
fn keys_should_open_photos_and_go_through_them() {
    let mut person = Person::in_gallery(Language::Korean);
    person.wait_for("the photos", |app| app.gallery.entries().len() == 3);
    person.press(Named::ArrowRight);
    person.press(Named::ArrowRight);
    person.press(Named::Enter);
    let mut names = vec![person.app.title()];
    person.press(Named::ArrowRight);
    names.push(person.app.title());
    person.press(Named::ArrowRight);
    names.push(person.app.title());
    person.press(Named::Escape);
    names.push(person.app.title());
    assert_eq!(
        names,
        [
            "2.png – Phocoto",
            "3.png – Phocoto",
            "3.png – Phocoto",
            "Phocoto"
        ],
        "stops at the last photo, and escape goes back"
    );
}

#[test]
fn saving_a_copy_should_keep_the_original() {
    let mut person = Person::at_photo(Language::Korean);
    let original = std::fs::read(person.photos().join("2.png")).expect("readable");
    person.click("편집");
    person.click("크기");
    person.send(Message::Editor(editor::Message::CustomEdge(
        "45".to_owned(),
    )));
    person.click("사본으로 저장");
    let copy = person.photos().join("2 (편집).png");
    person.wait_for("the copy", |app| {
        app.editor.is_none() && app.viewer().path() == copy
    });
    assert_eq!(
        (
            open(&copy).size(),
            std::fs::read(person.photos().join("2.png")).expect("readable"),
        ),
        (Size::new(45, 30), original),
        "a smaller copy next to the unchanged original"
    );
}

#[test]
fn leaving_the_editor_should_ask_before_edits_are_lost() {
    let mut person = Person::at_photo(Language::English);
    person.click("Edit");
    person.send(Message::Editor(editor::Message::Tone(
        Control::Brightness,
        40.0,
    )));
    person.press(Named::Escape);
    person.click("Keep editing");
    let kept = person.app.editor.is_some();
    person.send(Message::CloseRequested);
    let asks = person.app.dialog.is_some();
    person.click("Leave without saving");
    assert_eq!(
        (kept, asks, person.app.editor.is_some()),
        (true, true, false),
        "edits only disappear after a clear answer"
    );
}

#[test]
fn shortcuts_should_work_with_a_korean_keyboard() {
    let mut person = Person::at_photo(Language::Korean);
    person.send(Message::Key(
        Key::Character("ㄷ".into()),
        Physical::Code(Code::KeyE),
        Modifiers::empty(),
    ));
    assert!(person.app.editor.is_some(), "the E key opens the editor");
}

#[test]
fn undo_should_treat_a_slider_movement_as_one_step() {
    let mut person = Person::at_photo(Language::Korean);
    person.click("편집");
    for value in [10.0, 25.0, 40.0] {
        let message = editor::Message::Tone(Control::Contrast, value);
        person.send(Message::Editor(message));
    }
    person.send(Message::Editor(editor::Message::GestureDone));
    person.send(Message::Editor(editor::Message::Undo));
    let editor = person.app.editor.as_ref().expect("still editing");
    assert!(!editor.has_changes(), "back to the photo as it was");
}

#[test]
fn deleted_photos_should_disappear_when_the_window_is_used_again() {
    let mut person = Person::in_gallery(Language::English);
    person.wait_for("the photos", |app| app.gallery.entries().len() == 3);
    std::fs::remove_file(person.photos().join("1.png")).expect("exists");
    person.send(Message::WindowFocused);
    person.wait_for("the change", |app| app.gallery.entries().len() == 2);
    assert!(person.sees("2 photos"), "the count is correct again");
}

#[test]
fn every_screen_should_exist_in_both_languages() {
    for (language, texts) in [
        (
            Language::Korean,
            ["화면 모드", "색감", "자르기", "배경 지우기", "저장될 크기"],
        ),
        (
            Language::English,
            [
                "Appearance",
                "Brightness",
                "Straighten",
                "Remove background",
                "Saved size",
            ],
        ),
    ] {
        let mut person = Person::at_photo(language);
        person.send(Message::StartEditing);
        let mut missing = Vec::new();
        for (tab, text) in [
            editor::Tab::Adjust,
            editor::Tab::Crop,
            editor::Tab::Background,
            editor::Tab::Size,
        ]
        .into_iter()
        .zip(&texts[1..])
        {
            person.send(Message::Editor(editor::Message::ShowTab(tab)));
            if !person.sees(text) {
                missing.push(*text);
            }
        }
        person.send(Message::ShowGallery);
        person.send(Message::Sidebar(sidebar::Message::ShowSettings));
        if !person.sees(texts[0]) {
            missing.push(texts[0]);
        }
        assert!(missing.is_empty(), "{language:?} lacks {missing:?}");
    }
}

/// Turns a photo of the given type and asks to replace the original.
fn replacing(output: phocoto_core::export::Output) -> Person {
    let mut person = Person::at_photo(Language::English);
    let job = Job {
        source: person.photos().join("1.png"),
        edit: Edit::default(),
        mask: None,
        drawing_size: None,
        quality: 90,
        target: Target::Copy {
            output,
            label: "copy".to_owned(),
        },
    };
    let path = export::save(&job, &Cancel::default()).expect("saves");
    person.send(Message::OpenPath(path.clone()));
    person.wait_for("the copy", |app| {
        app.viewer
            .as_ref()
            .is_some_and(|viewer| viewer.path() == path && viewer.loaded().is_some())
    });
    person.send(Message::StartEditing);
    person.send(Message::Editor(editor::Message::TurnRight));
    person
}

#[test]
fn replacing_should_tell_what_gets_lost() {
    use phocoto_core::export::Output;
    let strings = Language::English.strings();
    for (output, loss) in [
        (Output::Jpeg, strings.replace_loss_jpeg),
        (Output::Png, strings.replace_loss_png),
        (Output::WebP, strings.replace_loss_webp),
    ] {
        let mut person = replacing(output);
        person.send(Message::Editor(editor::Message::Tone(
            Control::Brightness,
            40.0,
        )));
        person.send(Message::Editor(editor::Message::SaveOver));
        assert!(person.sees(strings.confirm_replace_help), "{output:?}");
        assert!(person.sees(loss), "{output:?}");
    }
}

#[test]
fn replacing_should_not_warn_when_a_jpeg_is_only_turned() {
    let strings = Language::English.strings();
    let mut person = replacing(phocoto_core::export::Output::Jpeg);
    person.send(Message::Editor(editor::Message::SaveOver));
    assert!(person.sees(strings.confirm_replace_help), "still asks");
    assert!(!person.sees(strings.replace_loss_jpeg), "nothing is lost");
}

/// Starts to remove a background with a helper that never answers.
#[cfg(unix)]
/// Installs a helper program that never answers.
fn install_helper(person: &mut Person) {
    use std::os::unix::fs::PermissionsExt;
    let helper = person.folder.path().join("helper.sh");
    let script = "#!/bin/sh\ntouch \"$0.started\"\nexec sleep 30\n";
    std::fs::write(&helper, script).expect("writable");
    std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o755)).expect("own file");
    let remover = phocoto_core::matting::Remover::new(helper, PathBuf::new());
    person.app.remover = Some(Arc::new(remover));
}

fn removing_background() -> Person {
    let mut person = Person::at_photo(Language::English);
    person.click("Edit");
    person.click("Background");
    install_helper(&mut person);
    person.send(Message::Editor(editor::Message::RemoveBackground));
    person
}

#[cfg(unix)]
#[test]
fn escape_should_first_stop_a_running_background_removal() {
    let mut person = removing_background();
    let was_running = person.sees("Removing the background…");
    person.press(Named::Escape);
    let is_editing = person.app.editor.is_some();
    assert_eq!(
        (was_running, is_editing, person.sees("Remove background")),
        (true, true, true),
        "the editor stays open without the removal"
    );
}

#[cfg(unix)]
#[test]
fn a_stopped_background_removal_should_not_stop_the_next_one() {
    let mut person = removing_background();
    person.send(Message::Editor(editor::Message::CancelRemoval));
    person.send(Message::Editor(editor::Message::RemoveBackground));
    let stopped = editor::Message::Removed(Err(Arc::new(Error::Cancelled)));
    person.send(Message::Editor(stopped));
    assert!(
        person.sees("Removing the background…"),
        "the second removal is still running"
    );
}

#[test]
fn editing_an_animation_should_explain_what_is_saved() {
    let folder = tempfile::tempdir().expect("temporary folder");
    let path = folder.path().join("moving.gif");
    let frame = b"\x21\xf9\x04\0\x0a\0\0\0\x2c\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0";
    let mut picture = b"GIF89a\x01\0\x01\0\x80\0\0\xff\xff\xff\0\0\0".to_vec();
    picture.extend([frame.as_slice(), frame, b"\x3b"].concat());
    std::fs::write(&path, picture).expect("writable");
    let mut person = Person::start(known(Language::English), |_| Some(path));
    person.wait_for("the animation", |app| {
        app.viewer().motion() == Motion::Moving
    });
    person.click("Edit");
    assert!(
        person.sees("Only the first picture of an animation is saved."),
        "a copy of an animation does not move"
    );
}

#[test]
fn clearing_custom_edge_should_restore_original_size() {
    let mut person = Person::at_photo(Language::English);
    person.click("Edit");
    person.click("Size");
    person.send(Message::Editor(editor::Message::CustomEdge(
        "45".to_owned(),
    )));
    let resized = person
        .app
        .editor
        .as_ref()
        .expect("editing")
        .edit()
        .longest_edge;
    person.send(Message::Editor(editor::Message::CustomEdge(String::new())));
    let cleared = person
        .app
        .editor
        .as_ref()
        .expect("editing")
        .edit()
        .longest_edge;
    assert_eq!(
        (resized, cleared),
        (Some(45), None),
        "clearing the custom size restores original resolution"
    );
}

#[test]
fn ctrl_s_during_saving_should_not_start_a_second_save() {
    let mut person = Person::at_photo(Language::English);
    person.click("Edit");
    person.send(Message::Editor(editor::Message::TurnRight));
    if let Some(editor) = &mut person.app.editor {
        editor.set_progress(Progress::Saving);
    }
    person.app.saves = 1;
    person.app.saving = Some((1, Cancel::default()));
    person.send(Message::Key(
        Key::Character("s".into()),
        Physical::Code(Code::KeyS),
        Modifiers::COMMAND,
    ));
    assert_eq!(
        (
            person.app.saves,
            person.app.editor.as_ref().expect("editing").progress()
        ),
        (1, Progress::Saving),
        "duplicate save shortcuts while saving are ignored"
    );
}

fn brighten(person: &mut Person) {
    person.click("Edit");
    person.send(Message::Editor(editor::Message::Tone(
        Control::Brightness,
        40.0,
    )));
    person.send(Message::Editor(editor::Message::GestureDone));
}

#[test]
fn opening_something_else_should_ask_before_edits_are_lost() {
    let mut person = Person::at_photo(Language::English);
    brighten(&mut person);
    let other = person.photos().join("3.png");
    person.send(Message::OpenPath(other.clone()));
    let asks = person.app.dialog.is_some() && person.app.editor.is_some();
    person.click("Leave without saving");
    assert_eq!(
        (
            asks,
            person.app.editor.is_some(),
            person.app.viewer().path()
        ),
        (true, false, other.as_path()),
        "the dropped photo opens after a clear answer"
    );
}

#[test]
fn edits_during_saving_should_not_be_lost() {
    let mut person = Person::at_photo(Language::English);
    brighten(&mut person);
    person.send(Message::Editor(editor::Message::SaveCopy));
    let saved = person.app.editor.as_ref().expect("still editing").edit();
    person.send(Message::Editor(editor::Message::TurnRight));
    assert_eq!(
        person.app.editor.as_ref().expect("still editing").edit(),
        saved,
        "nothing can be changed that would not be saved"
    );
}

#[test]
fn a_question_about_unsaved_edits_should_disappear_when_they_are_saved() {
    let mut person = Person::at_photo(Language::English);
    brighten(&mut person);
    person.send(Message::Editor(editor::Message::SaveCopy));
    person.send(Message::Editor(editor::Message::Close));
    let asked = person.app.dialog.is_some();
    person.wait_for("the copy", |app| app.editor.is_none());
    assert_eq!(
        (asked, person.app.dialog.is_some()),
        (true, false),
        "there is nothing left to lose"
    );
}

#[test]
fn a_drawing_should_be_saved_in_the_size_that_is_shown() {
    let mut person = Person::at_photo(Language::English);
    let drawing = write_svg(&person.folder, [9, 90, 9, 255]);
    person.send(Message::OpenPath(drawing));
    person.wait_for("the drawing", |app| app.viewer().loaded().is_some());
    brighten(&mut person);
    person.wait_for("the preview", |app| {
        app.editor.as_ref().is_some_and(Editor::is_source_ready)
    });
    let shown = person.app.editor.as_ref().expect("still editing").size();
    person.send(Message::Editor(editor::Message::SaveCopy));
    person.wait_for("the copy", |app| app.editor.is_none());
    assert_eq!(
        open(person.app.viewer().path()).size(),
        shown,
        "the panel shows the size of the new file"
    );
}

#[test]
fn a_finished_removal_should_not_mix_up_the_undo_steps() {
    let mut person = removing_background();
    let tone = |value| Message::Editor(editor::Message::Tone(Control::Contrast, value));
    person.send(tone(10.0));
    person
        .app
        .editor
        .as_mut()
        .expect("editing")
        .finish_with_everything();
    person.send(tone(30.0));
    person.send(Message::Editor(editor::Message::GestureDone));
    let mut steps = Vec::new();
    for _ in 0..3 {
        person.send(Message::Editor(editor::Message::Undo));
        let edit = person.app.editor.as_ref().expect("editing").edit();
        steps.push((
            edit.tone.contrast,
            edit.background != phocoto_core::edit::Background::Original,
        ));
    }
    assert_eq!(
        steps,
        [(0.1, true), (0.1, false), (0.0, false)],
        "slider, background, slider"
    );
}

/// Whether a task moves the scrollable list.
fn scrolls(task: Task<Message>) -> bool {
    let mut stream = task::into_stream(task).expect("has something to do");
    block_on(async {
        while let Some(action) = stream.next().await {
            if matches!(action, Action::Widget(_)) {
                return true;
            }
        }
        false
    })
}

#[test]
fn coming_back_to_the_gallery_should_restore_its_position() {
    let mut person = Person::at_photo(Language::English);
    std::fs::remove_file(person.photos().join("2.png")).expect("own file");
    person.send(Message::WindowFocused);
    person.wait_for("the listing", |app| app.gallery.entries().len() == 2);
    let from_unlisted_photo = person.app.update(Message::ShowGallery);
    let toggle = || Message::Sidebar(sidebar::Message::ShowSettings);
    person.send(toggle());
    let from_settings = person.app.update(toggle());
    assert_eq!(
        [from_unlisted_photo, from_settings].map(scrolls),
        [true, true],
        "a new list starts at the top, but the gallery draws the old rows"
    );
}

#[test]
fn a_photo_changed_by_another_app_should_be_read_again() {
    let mut person = Person::at_photo(Language::English);
    let [other, shown] = ["1.png", "2.png"].map(|name| person.photos().join(name));
    let color = |app: &App| {
        let picture = app.viewer().loaded().map(|loaded| loaded.picture.clone());
        picture.and_then(|picture| picture.pixels().pixel(5, 5))
    };
    let expected = open(&other).pixel(5, 5);
    std::fs::write(&shown, std::fs::read(&other).expect("readable")).expect("writable");
    let later = std::time::SystemTime::now() + Duration::from_secs(5);
    let file = std::fs::File::options().write(true).open(&shown);
    file.expect("exists").set_modified(later).expect("own file");
    person.send(Message::WindowFocused);
    person.wait_for("the new version", |app| color(app) == expected);
}

#[test]
fn a_trashed_photo_should_not_stay_in_the_editor() {
    let mut person = Person::at_photo(Language::English);
    let shown = person.photos().join("2.png");
    person.send(Message::StartEditing);
    std::fs::remove_file(&shown).expect("own file");
    person.send(Message::Trashed(shown, Ok(())));
    assert!(person.app.editor.is_none(), "there is nothing left to edit");
}

#[test]
fn an_animation_should_follow_the_size_of_the_window() {
    let folder = tempfile::tempdir().expect("temporary folder");
    let path = folder.path().join("moving.gif");
    let frame = b"\x21\xf9\x04\0\x02\0\0\0\x2c\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0";
    let mut picture = b"GIF89a\x58\x02\x90\x01\x80\0\0\xff\xff\xff\0\0\0".to_vec();
    picture.extend(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\0\0\0");
    picture.extend([frame.as_slice(), frame, b"\x3b"].concat());
    std::fs::write(&path, picture).expect("writable");
    let mut person = Person::start(known(Language::English), |_| Some(path));
    for (edge, width) in [(300.0, 300), (600.0, 600)] {
        let area = crate::photo_view::Gesture::Area([edge, edge]);
        person.send(Message::Viewer(viewer::Message::Gesture(area)));
        person.wait_for("frames that fit", |app| {
            let frame = app.viewer().animation_frame();
            frame.is_some_and(|frame| frame.size().width == width)
        });
    }
}

#[test]
fn the_background_tab_should_get_the_helper_ready() {
    let mut person = Person::at_photo(Language::English);
    install_helper(&mut person);
    person.click("Edit");
    person.click("Background");
    let started = person.folder.path().join("helper.sh.started");
    let end = Instant::now() + PATIENCE;
    while !started.exists() && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(started.exists(), "it starts before the button is pressed");
}

#[test]
fn ctrl_r_in_viewer_should_not_start_rotated_editing() {
    let mut person = Person::at_photo(Language::English);
    person.send(Message::Key(
        Key::Character("r".into()),
        Physical::Code(Code::KeyR),
        Modifiers::COMMAND,
    ));
    assert!(
        person.app.editor.is_none(),
        "modified R must not trigger single-key rotate shortcut"
    );
}

#[test]
fn custom_edge_below_minimum_should_clear_previous_limit_and_undo_should_sync_ratio() {
    let mut person = Person::at_photo(Language::English);
    person.click("Edit");
    person.send(Message::Editor(editor::Message::LongestEdge(Some(1080))));
    person.send(Message::Editor(editor::Message::CustomEdge("8".to_owned())));
    let cleared = person
        .app
        .editor
        .as_ref()
        .expect("editing")
        .edit()
        .longest_edge;
    person.send(Message::Editor(editor::Message::Shape(
        editor::Ratio::Fixed(1, 1),
    )));
    let locked = person.app.editor.as_ref().expect("editing").ratio();
    person.send(Message::Editor(editor::Message::Undo));
    let synced = person.app.editor.as_ref().expect("editing").ratio();
    assert_eq!(
        (cleared, locked, synced),
        (None, editor::Ratio::Fixed(1, 1), editor::Ratio::Free),
        "short custom edge clears stale limit and undo resets mismatched ratio"
    );
}

#[cfg(feature = "heif")]
mod live_photo {
    use super::*;
    use crate::photo_view::Gesture;
    use crate::viewer::HOLD;
    use iced::mouse::{self, Button};

    const MOVIE: &[u8] = include_bytes!("../../../phocoto-core/tests/data/live-hevc.mov");

    /// Opens a photo of a phone after three pictures that do not move.
    fn at_live_photo() -> Person {
        let mut person = Person::start(known(Language::English), |photos| {
            let job = Job {
                source: photos.join("1.png"),
                edit: Edit::default(),
                mask: None,
                drawing_size: None,
                quality: 90,
                target: Target::Copy {
                    output: phocoto_core::export::Output::Jpeg,
                    label: "phone".to_owned(),
                },
            };
            let photo = export::save(&job, &Cancel::default()).expect("saves");
            let path = photos.join("4.jpg");
            std::fs::rename(photo, &path).expect("same disk");
            std::fs::write(photos.join("4.MOV"), MOVIE).expect("writable");
            Some(path)
        });
        person.wait_for("the live photo", |app| {
            app.viewer().live().is_some() && app.gallery.entries().len() == 4
        });
        person
    }

    fn gesture(gesture: Gesture) -> Message {
        Message::Viewer(viewer::Message::Gesture(gesture))
    }

    fn play_key() -> Message {
        Message::Key(
            Key::Character("ㅣ".into()),
            Physical::Code(Code::KeyL),
            Modifiers::empty(),
        )
    }

    /// Lets time pass while the app keeps working.
    fn wait(person: &mut Person, time: Duration) {
        let end = Instant::now() + time;
        while let Ok(message) = person
            .results
            .recv_timeout(end.saturating_duration_since(Instant::now()))
        {
            person.send(message);
        }
    }

    #[test]
    fn only_live_photos_should_say_so() {
        let mut person = at_live_photo();
        let live = person.sees("LIVE");
        person.send(Message::Previous);
        assert!(live && !person.sees("LIVE"), "3.png does not move");
    }

    #[test]
    fn holding_the_button_should_play_until_it_is_released() {
        let mut person = at_live_photo();
        let mut screen = person.screen();
        screen.point_at(iced::Point::new(500.0, 400.0));
        screen.simulate([
            iced::Event::Window(window::Event::Focused),
            iced::Event::Mouse(mouse::Event::ButtonPressed(Button::Left)),
        ]);
        let messages: Vec<_> = screen.into_messages().collect();
        for message in messages {
            person.send(message);
        }
        person.wait_for("the movie", |app| {
            app.viewer().live() == Some(Motion::Moving)
        });
        person.send(gesture(Gesture::Release));
        assert!(
            person.app.viewer().live() == Some(Motion::Still),
            "back to the photo at once"
        );
    }

    #[test]
    fn a_short_click_should_not_play() {
        let mut person = at_live_photo();
        person.send(gesture(Gesture::Press));
        person.send(gesture(Gesture::Release));
        wait(&mut person, HOLD * 2);
        assert_ne!(
            person.app.viewer().live(),
            Some(Motion::Moving),
            "clicks and double clicks do something else"
        );
    }

    #[test]
    fn a_magnified_photo_should_be_moved_instead() {
        let mut person = at_live_photo();
        person.send(Message::Viewer(viewer::Message::ZoomIn));
        person.send(gesture(Gesture::Press));
        wait(&mut person, HOLD * 2);
        assert_ne!(
            person.app.viewer().live(),
            Some(Motion::Moving),
            "holding it is the start of a movement"
        );
    }

    #[test]
    fn the_key_and_the_label_should_play_once() {
        let starts: [fn(&mut Person); 2] = [
            |person| person.send(play_key()),
            |person| person.click("LIVE"),
        ];
        for start in starts {
            let mut person = at_live_photo();
            start(&mut person);
            person.wait_for("the movie", |app| {
                app.viewer().live() == Some(Motion::Moving)
            });
            person.send(gesture(Gesture::Press));
            person.send(gesture(Gesture::Release));
            let goes_on = person.app.viewer().live() == Some(Motion::Moving);
            person.wait_for("the end", |app| app.viewer().live() != Some(Motion::Moving));
            assert!(
                goes_on && person.app.viewer().live() == Some(Motion::Still),
                "can be played again"
            );
        }
    }

    #[test]
    fn a_movie_should_stop_when_something_else_happens() {
        for next in [Message::Previous, Message::StartEditing] {
            let mut person = at_live_photo();
            person.send(play_key());
            person.wait_for("the movie", |app| {
                app.viewer().live() == Some(Motion::Moving)
            });
            person.send(next.clone());
            assert_ne!(person.app.viewer().live(), Some(Motion::Moving), "{next:?}");
        }
    }

    #[test]
    fn a_photo_should_not_stay_live_without_its_movie() {
        let mut person = at_live_photo();
        std::fs::remove_file(person.photos().join("4.MOV")).expect("exists");
        person.send(play_key());
        person.wait_for("the label to go", |app| app.viewer().live().is_none());
        assert_ne!(
            person.app.viewer().live(),
            Some(Motion::Moving),
            "nothing to play"
        );
    }
}
