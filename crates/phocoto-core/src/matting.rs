//! Finds the subject of a photo with the background removal helper program.
//!
//! The neural network runs in a process of its own. Stopping that process
//! cancels the work at once and returns all of its main and graphics memory.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::cast::index;
use crate::cutout::MASK_EDGE;
use crate::views::{View, contradict, merge, mirrored_from_whole};
use crate::{Cancel, Error, Mask, Pixels, Result, Size};

/// File name of the network weights.
pub const MODEL_FILE: &str = "birefnet-lite-fp16.safetensors";
/// Environment variable that overrides the folder of the network weights.
pub const MODEL_FOLDER_VARIABLE: &str = "PHOCOTO_MODEL_DIR";

const PROGRAM: &str = "phocoto-matte";
const CANCEL_INTERVAL: Duration = Duration::from_millis(30);
/// How long a helper that closed its output may take to end.
const EXIT_TIME: Duration = Duration::from_millis(500);
/// After this time the looks at a photo that are done have to suffice.
const TIME_LIMIT: Duration = Duration::from_millis(2800);
const DONE: u8 = 0;
const FAILED: u8 = 1;
const LONGEST_MESSAGE: u32 = 4096;

/// What the helper program answers to one picture.
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(clippy::exhaustive_enums, reason = "part of the protocol")]
pub enum Reply {
    /// One opacity byte per position.
    Mask(Vec<u8>),
    /// Why the picture could not be processed.
    Failed(String),
}

/// Reads one interleaved RGB picture. Returns `None` at the end of the input.
///
/// # Errors
///
/// Fails when the input ends in the middle of a picture.
pub fn read_request(mut input: impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut rgb = vec![0; index(MASK_EDGE) * index(MASK_EDGE) * 3];
    let (first, rest) = rgb.split_at_mut(1);
    if input.read(first)? == 0 {
        return Ok(None);
    }
    input.read_exact(rest)?;
    Ok(Some(rgb))
}

/// Sends an answer to the app.
///
/// # Errors
///
/// Fails when the app is gone.
pub fn write_reply(mut output: impl Write, reply: &Reply) -> io::Result<()> {
    match reply {
        Reply::Mask(values) => {
            if values.len() != index(MASK_EDGE) * index(MASK_EDGE) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unexpected mask size",
                ));
            }
            output.write_all(&[DONE])?;
            output.write_all(values)?;
        }
        Reply::Failed(message) => {
            let message = message.as_bytes();
            let length = u32::try_from(message.len())
                .unwrap_or(u32::MAX)
                .min(LONGEST_MESSAGE);
            output.write_all(&[FAILED])?;
            output.write_all(&length.to_le_bytes())?;
            output.write_all(&message[..index(length)])?;
        }
    }
    output.flush()
}

fn read_reply(mut input: impl Read) -> io::Result<Reply> {
    let mut status = [0];
    input.read_exact(&mut status)?;
    match status {
        [DONE] => {
            let mut values = vec![0; index(MASK_EDGE) * index(MASK_EDGE)];
            input.read_exact(&mut values)?;
            Ok(Reply::Mask(values))
        }
        [FAILED] => {
            let mut length = [0; 4];
            input.read_exact(&mut length)?;
            let length = u32::from_le_bytes(length).min(LONGEST_MESSAGE);
            let mut message = vec![0; index(length)];
            input.read_exact(&mut message)?;
            Ok(Reply::Failed(
                String::from_utf8_lossy(&message).into_owned(),
            ))
        }
        _ => Err(io::ErrorKind::InvalidData.into()),
    }
}

/// Starts the helper program on demand and talks to it.
#[derive(Debug)]
pub struct Remover {
    program: PathBuf,
    model: PathBuf,
    session: Mutex<Session>,
    /// Set after the graphics card made the helper crash.
    only_cpu: AtomicBool,
    time_limit: Duration,
}

impl Remover {
    /// Finds the helper program and its model near the running app.
    #[must_use]
    pub fn locate() -> Option<Self> {
        let app = std::env::current_exe().ok()?;
        let model_dir = std::env::var_os(MODEL_FOLDER_VARIABLE).map(PathBuf::from);
        Self::locate_near(&app, model_dir)
    }

    fn locate_near(app: &Path, model_dir: Option<PathBuf>) -> Option<Self> {
        let folder = app.parent()?;
        let name = format!("{PROGRAM}{}", std::env::consts::EXE_SUFFIX);
        let program = [
            folder.join(&name),
            folder.join("../lib/phocoto").join(&name),
        ]
        .into_iter()
        .find(|path| path.is_file())?;
        let model = model_dir
            .into_iter()
            .chain([
                folder.join("../share/phocoto/models"),
                folder.join("../../assets/models"),
            ])
            .map(|folder| folder.join(MODEL_FILE))
            .find(|path| path.is_file())?;
        Some(Self::new(program, model))
    }

    /// Uses a specific helper program and model.
    #[must_use]
    pub const fn new(program: PathBuf, model: PathBuf) -> Self {
        Self {
            program,
            model,
            session: Mutex::new(Session {
                helper: None,
                pace: None,
            }),
            only_cpu: AtomicBool::new(false),
            time_limit: TIME_LIMIT,
        }
    }

    /// Starts the helper program if it is not running and lets it do a round of
    /// work, because its first one takes several times longer than all others.
    pub fn prepare(&self) {
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        if session.helper.as_mut().is_some_and(Helper::is_running) {
            return;
        }
        let picture = Pixels::filled(Size::new(1, 1), [0, 0, 0, u8::MAX]);
        // A problem shows up again when there is a photo to work on.
        let _ = self.look(
            &mut session,
            View::Whole,
            &picture,
            None,
            &Cancel::default(),
        );
    }

    /// Finds the subject of an upright photo. Blocks until the result is there.
    ///
    /// The network looks at the photo up to four times to correct its own
    /// mistakes. Only the first look may take longer than the time limit.
    ///
    /// # Errors
    ///
    /// Fails when the helper program does not start or cannot process the photo,
    /// and returns [`Error::Cancelled`] soon after `cancel` was triggered.
    pub fn find_subject(&self, picture: &Pixels, cancel: &Cancel) -> Result<Mask> {
        let deadline = Instant::now() + self.time_limit;
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let whole_request = View::Whole.request(picture)?;
        let first =
            self.look_with_request(&mut session, View::Whole, &whole_request, None, cancel)?;
        let mirrored = self.look_again_with_request(
            &mut session,
            View::Mirrored,
            || mirrored_from_whole(&whole_request),
            deadline,
            cancel,
        )?;
        let mut further = |view| self.look_again(&mut session, view, picture, deadline, cancel);
        let values = match mirrored {
            None => first,
            Some(second) => {
                let judge = if contradict(&first, &second) {
                    further(View::Distant)?
                } else {
                    None
                };
                let closer = match View::close_up(&first) {
                    Some(view) => further(view)?,
                    None => None,
                };
                match &closer {
                    Some(third) => merge([&first, &second, third], judge.as_deref()),
                    None => merge([&first, &second], judge.as_deref()),
                }
            }
        };
        Mask::new(values).ok_or_else(|| Error::Background("unexpected mask size".to_owned()))
    }

    /// Looks once more if there is time. Returns `None` if that did not work,
    /// because the looks so far are a result of their own.
    fn look_again(
        &self,
        session: &mut Session,
        view: View,
        picture: &Pixels,
        deadline: Instant,
        cancel: &Cancel,
    ) -> Result<Option<Vec<u8>>> {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() || session.pace.is_some_and(|pace| pace > left) {
            return Ok(None);
        }
        match self.look(session, view, picture, Some(deadline), cancel) {
            Ok(mask) => Ok(Some(mask)),
            Err(Error::Cancelled) => Err(Error::Cancelled),
            Err(_) => Ok(None),
        }
    }

    fn look_again_with_request(
        &self,
        session: &mut Session,
        view: View,
        request: impl FnOnce() -> Arc<[u8]>,
        deadline: Instant,
        cancel: &Cancel,
    ) -> Result<Option<Vec<u8>>> {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() || session.pace.is_some_and(|pace| pace > left) {
            return Ok(None);
        }
        match self.look_with_request(session, view, &request(), Some(deadline), cancel) {
            Ok(mask) => Ok(Some(mask)),
            Err(Error::Cancelled) => Err(Error::Cancelled),
            Err(_) => Ok(None),
        }
    }

    /// Shows one view of the photo to the network.
    fn look(
        &self,
        session: &mut Session,
        view: View,
        picture: &Pixels,
        deadline: Option<Instant>,
        cancel: &Cancel,
    ) -> Result<Vec<u8>> {
        let request = view.request(picture)?;
        self.look_with_request(session, view, &request, deadline, cancel)
    }

    fn look_with_request(
        &self,
        session: &mut Session,
        view: View,
        request: &Arc<[u8]>,
        deadline: Option<Instant>,
        cancel: &Cancel,
    ) -> Result<Vec<u8>> {
        let start = Instant::now();
        loop {
            cancel.check()?;
            let is_waiting = matches!(&session.helper, Some(helper) if helper.late == 0);
            let (mut helper, was_running) = match session.helper.take() {
                Some(helper) => (helper, true),
                None => (self.start()?, false),
            };
            match helper.ask(Arc::clone(request), deadline, cancel) {
                Ok(Some(Reply::Mask(values))) => {
                    session.helper = Some(helper);
                    let mask = view.place(values)?;
                    if is_waiting {
                        session.pace = Some(start.elapsed());
                    }
                    return Ok(mask);
                }
                Ok(Some(Reply::Failed(message))) => {
                    session.helper = Some(helper);
                    return Err(Error::Background(message));
                }
                Ok(None) => {
                    session.helper = Some(helper);
                    // It takes longer than this, but nobody knows how long.
                    session.pace = Some(start.elapsed() * 2);
                    return Err(Error::Background("out of time".to_owned()));
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(error) => {
                    // Only a helper that was idle for long may leave without an answer.
                    let is_normal = was_running && !helper.has_crashed();
                    if !is_normal && self.only_cpu.swap(true, Ordering::Relaxed) {
                        return Err(error);
                    }
                }
            }
        }
    }

    fn start(&self) -> Result<Helper> {
        struct ChildGuard(Option<Child>);
        impl Drop for ChildGuard {
            fn drop(&mut self) {
                if let Some(mut child) = self.0.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }

        let processor = if self.only_cpu.load(Ordering::Relaxed) {
            "cpu"
        } else {
            "auto"
        };
        let failed = |error: io::Error| Error::Background(error.to_string());
        let child = Command::new(&self.program)
            .arg("--model")
            .arg(&self.model)
            .args(["--processor", processor])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(failed)?;
        let mut child = ChildGuard(Some(child));
        let missing = || failed(io::ErrorKind::BrokenPipe.into());
        let mut input = child
            .0
            .as_mut()
            .and_then(|child| child.stdin.take())
            .ok_or_else(missing)?;
        let mut output = child
            .0
            .as_mut()
            .and_then(|child| child.stdout.take())
            .ok_or_else(missing)?;
        let (requests, queue) = channel::<Arc<[u8]>>();
        // A picture does not fit into the pipe, so writing blocks until the
        // helper has loaded its model. Cancelling must not wait for that.
        std::thread::Builder::new()
            .name("matte-writer".to_owned())
            .spawn(move || {
                for request in queue {
                    if input
                        .write_all(&request)
                        .and_then(|()| input.flush())
                        .is_err()
                    {
                        break;
                    }
                }
            })?;
        let (sender, replies) = channel();
        std::thread::Builder::new()
            .name("matte-reader".to_owned())
            .spawn(move || {
                while let Ok(reply) = read_reply(&mut output) {
                    if sender.send(reply).is_err() {
                        break;
                    }
                }
            })?;
        let child = child.0.take().ok_or_else(missing)?;
        Ok(Helper {
            child,
            requests,
            replies,
            late: 0,
        })
    }
}

/// What is known about the helper program between two requests.
#[derive(Debug)]
struct Session {
    helper: Option<Helper>,
    /// How long a running helper needs for one look.
    pace: Option<Duration>,
}

#[derive(Debug)]
struct Helper {
    child: Child,
    requests: Sender<Arc<[u8]>>,
    replies: Receiver<Reply>,
    /// Answers still to come that nobody waits for any more.
    late: usize,
}

impl Helper {
    /// Returns `None` when there is no answer before the deadline.
    fn ask(
        &mut self,
        request: Arc<[u8]>,
        deadline: Option<Instant>,
        cancel: &Cancel,
    ) -> Result<Option<Reply>> {
        // A helper that is gone closes the other channel as well.
        let _ = self.requests.send(request);
        loop {
            match self.replies.recv_timeout(CANCEL_INTERVAL) {
                Ok(_) if self.late > 0 => self.late -= 1,
                Ok(reply) => return Ok(Some(reply)),
                Err(RecvTimeoutError::Timeout) => {
                    cancel.check()?;
                    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                        self.late += 1;
                        return Ok(None);
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::Background(
                        "the helper program stopped unexpectedly".to_owned(),
                    ));
                }
            }
        }
    }
}

impl Helper {
    fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Whether the program ended with an error. One that does not end at all is
    /// stopped by the caller.
    fn has_crashed(&mut self) -> bool {
        let end = Instant::now() + EXIT_TIME;
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => return !status.success(),
                Ok(None) if Instant::now() < end => std::thread::sleep(Duration::from_millis(5)),
                Ok(None) | Err(_) => return false,
            }
        }
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        // Both only fail when the program has already ended.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    const READ: &str = "head -c 3145728 >/dev/null";

    /// Shell command that answers one request with the same opacity everywhere.
    fn answer(octal: &str) -> String {
        format!("{READ}; printf '\\0'; head -c 1048576 /dev/zero | tr '\\0' '\\{octal}'\n")
    }

    /// Shell commands that find nothing in one photo, which takes two looks.
    fn nothing() -> String {
        answer("0").repeat(2)
    }

    fn even_mask(value: u8) -> Mask {
        Mask::new(vec![value; 1024 * 1024]).expect("square")
    }

    const FAIL: &str = "printf '\\001\\003\\0\\0\\0bad'";

    struct Scene {
        folder: tempfile::TempDir,
        remover: Remover,
    }

    /// Replaces the helper program with a shell script.
    fn scene(script: &str) -> Scene {
        let folder = tempfile::tempdir().expect("temporary folder");
        let program = folder.path().join("helper");
        let log = folder.path().join("log");
        let text = format!("#!/bin/sh\necho \"$4\" >> '{}'\n{script}\n", log.display());
        std::fs::write(&program, text).expect("writable");
        std::fs::set_permissions(&program, PermissionsExt::from_mode(0o700)).expect("writable");
        Scene {
            remover: Remover::new(program, PathBuf::from("model")),
            folder,
        }
    }

    impl Scene {
        fn ask(&self, cancel: &Cancel) -> Result<Mask> {
            let picture = Pixels::filled(Size::new(8, 8), [1, 2, 3, 255]);
            self.remover.find_subject(&picture, cancel)
        }

        fn starts(&self) -> String {
            std::fs::read_to_string(self.folder.path().join("log")).expect("readable")
        }
    }

    #[test]
    fn find_subject_should_reuse_a_running_helper() {
        let scene = scene(&nothing().repeat(2));
        for _ in 0..2 {
            scene.ask(&Cancel::default()).expect("answers");
        }
        assert_eq!(scene.starts(), "auto\n", "started only once");
    }

    #[test]
    fn find_subject_should_restart_a_helper_that_left_after_idling() {
        let scene = scene(&nothing());
        for _ in 0..2 {
            scene.ask(&Cancel::default()).expect("answers");
        }
        assert_eq!(
            scene.starts(),
            "auto\nauto\n",
            "still allowed to use the GPU"
        );
    }

    #[test]
    fn find_subject_should_fall_back_to_the_cpu_after_a_crash() {
        let scene = scene(&format!("[ \"$4\" = cpu ] || exit 3\n{}", nothing()));
        scene.ask(&Cancel::default()).expect("answers");
        assert_eq!(scene.starts(), "auto\ncpu\n", "the second attempt works");
    }

    #[test]
    fn find_subject_should_give_up_when_the_cpu_fails_too() {
        let scene = scene("exit 3");
        assert!(
            scene.ask(&Cancel::default()).is_err() && scene.starts() == "auto\ncpu\n",
            "no endless restarts"
        );
    }

    #[test]
    fn find_subject_should_ask_once_more_when_two_looks_contradict() {
        let scene = scene(&[answer("377"), answer("0"), answer("377")].concat());
        let mask = scene.ask(&Cancel::default()).expect("answers");
        assert!(
            mask == even_mask(255) && scene.starts() == "auto\n",
            "the majority wins: {}",
            mask.coverage()
        );
    }

    #[test]
    fn find_subject_should_look_closer_at_a_small_subject() {
        let strip = format!(
            "{READ}; printf '\\0'; head -c 102400 /dev/zero | tr '\\0' '\\377'; \
             head -c 946176 /dev/zero\n"
        );
        let closer = format!("{READ}; echo closer >> \"$(dirname \"$0\")/log\"; {FAIL}\n");
        let scene = scene(&[strip.repeat(2), closer].concat());
        let mask = scene.ask(&Cancel::default()).expect("answers");
        assert!(
            scene.starts() == "auto\ncloser\n" && (0.08..0.12).contains(&mask.coverage()),
            "{} {}",
            scene.starts(),
            mask.coverage()
        );
    }

    #[test]
    fn find_subject_should_keep_the_first_look_when_another_one_fails() {
        let scene = scene(&format!("{}{READ}; {FAIL}; cat", answer("377")));
        let mask = scene
            .ask(&Cancel::default())
            .expect("the first look worked");
        assert!(mask == even_mask(255), "the failed look does not count");
    }

    #[test]
    fn find_subject_should_keep_the_first_look_when_time_runs_out() {
        let mut scene = scene(&format!("{}exec sleep 20", answer("377")));
        scene.remover.time_limit = Duration::from_millis(300);
        let start = Instant::now();
        let mask = scene
            .ask(&Cancel::default())
            .expect("the first look worked");
        assert!(
            mask == even_mask(255) && start.elapsed() < Duration::from_secs(5),
            "the slow look is given up: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn find_subject_should_keep_a_slow_helper_running() {
        let mut scene = scene(&format!("while :; do sleep 0.2; {}done", answer("377")));
        scene.remover.time_limit = Duration::from_millis(300);
        for _ in 0..4 {
            scene.ask(&Cancel::default()).expect("answers");
        }
        assert_eq!(scene.starts(), "auto\n", "starting it again takes longest");
    }

    #[test]
    fn find_subject_should_not_mistake_a_late_answer_for_the_next_one() {
        let late = format!("{READ}; sleep 0.5; {}", answer("0").replacen(READ, ":", 1));
        let script = [answer("377"), late, answer("377").repeat(2)].concat();
        let mut scene = scene(&script);
        scene.remover.time_limit = Duration::from_millis(200);
        scene.ask(&Cancel::default()).expect("answers");
        scene.remover.time_limit = Duration::from_secs(5);
        let mask = scene.ask(&Cancel::default()).expect("answers");
        assert!(mask == even_mask(255), "the late answer is dropped");
    }

    #[test]
    fn find_subject_should_report_messages() {
        let scene = scene(&format!("{READ}; {FAIL}; cat"));
        assert!(
            matches!(scene.ask(&Cancel::default()), Err(Error::Background(text)) if text == "bad"),
            "the reason reaches the app"
        );
    }

    #[test]
    fn find_subject_should_stop_soon_after_cancelling() {
        let scene = scene("exec sleep 20");
        let cancel = Cancel::default();
        let start = Instant::now();
        let result = std::thread::scope(|scope| {
            let job = scope.spawn(|| scene.ask(&cancel));
            std::thread::sleep(Duration::from_millis(100));
            cancel.cancel();
            job.join().expect("no panic")
        });
        assert!(
            matches!(result, Err(Error::Cancelled)) && start.elapsed() < Duration::from_secs(5),
            "the helper is killed: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn requests_should_end_cleanly() {
        assert!(
            matches!(read_request(io::empty()), Ok(None)) && read_request(&[1, 2][..]).is_err(),
            "closing between pictures is fine, within one is not"
        );
    }

    #[test]
    fn locate_near_should_find_workspace_and_packaged_models() {
        let root = tempfile::tempdir().expect("temporary folder");
        let name = format!("{PROGRAM}{}", std::env::consts::EXE_SUFFIX);

        let workspace_bin = root.path().join("target/release/phocoto");
        let workspace_helper = root.path().join("target/release").join(&name);
        let workspace_model = root.path().join("assets/models").join(MODEL_FILE);
        std::fs::create_dir_all(workspace_bin.parent().expect("parent")).expect("dir");
        std::fs::create_dir_all(workspace_model.parent().expect("parent")).expect("dir");
        std::fs::write(&workspace_helper, b"").expect("helper");
        std::fs::write(&workspace_model, b"").expect("model");

        let found_workspace = Remover::locate_near(&workspace_bin, None).expect("workspace layout");
        assert_eq!(
            found_workspace.model,
            workspace_bin
                .parent()
                .expect("parent")
                .join("../../assets/models")
                .join(MODEL_FILE),
            "finds workspace model under cargo run"
        );

        let override_dir = root.path().join("custom");
        let override_model = override_dir.join(MODEL_FILE);
        std::fs::create_dir_all(&override_dir).expect("dir");
        std::fs::write(&override_model, b"").expect("model");
        let found_override =
            Remover::locate_near(&workspace_bin, Some(override_dir)).expect("override layout");
        assert_eq!(
            found_override.model, override_model,
            "env override takes precedence"
        );

        let pkg_bin = root.path().join("usr/bin/phocoto");
        let pkg_helper = root.path().join("usr/lib/phocoto").join(&name);
        let pkg_model = root
            .path()
            .join("usr/share/phocoto/models")
            .join(MODEL_FILE);
        std::fs::create_dir_all(pkg_bin.parent().expect("parent")).expect("dir");
        std::fs::create_dir_all(pkg_helper.parent().expect("parent")).expect("dir");
        std::fs::create_dir_all(pkg_model.parent().expect("parent")).expect("dir");
        std::fs::write(&pkg_helper, b"").expect("helper");
        std::fs::write(&pkg_model, b"").expect("model");
        let found_pkg = Remover::locate_near(&pkg_bin, None).expect("packaged layout");
        assert_eq!(
            found_pkg.model,
            pkg_bin
                .parent()
                .expect("parent")
                .join("../share/phocoto/models")
                .join(MODEL_FILE),
            "finds packaged model"
        );
    }

    #[test]
    fn find_subject_should_not_wait_for_a_helper_that_cannot_end() {
        let scene = scene(&format!(
            "[ \"$4\" = cpu ] || {{ exec 1>&-; exec sleep 20; }}\n{}",
            nothing()
        ));
        let start = Instant::now();
        scene.ask(&Cancel::default()).expect("answers");
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "it is stopped: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn find_subject_should_replace_an_idle_helper_that_cannot_end() {
        let scene = scene(&format!("{}exec 1>&-; exec sleep 20", nothing()));
        let start = Instant::now();
        for _ in 0..2 {
            scene.ask(&Cancel::default()).expect("answers");
        }
        assert!(
            scene.starts() == "auto\nauto\n" && start.elapsed() < Duration::from_secs(10),
            "{} {:?}",
            scene.starts(),
            start.elapsed()
        );
    }

    #[test]
    fn find_subject_should_give_up_on_a_helper_that_leaves_without_an_answer() {
        let scene = scene("exit 0");
        assert!(
            scene.ask(&Cancel::default()).is_err() && scene.starts() == "auto\ncpu\n",
            "no endless restarts"
        );
    }

    #[test]
    fn prepare_should_start_the_helper_only_once() {
        let scene = scene(&format!("{}{}", answer("0"), nothing()));
        scene.remover.prepare();
        scene.remover.prepare();
        scene.ask(&Cancel::default()).expect("answers");
        assert_eq!(scene.starts(), "auto\n", "ready for the photo");
    }
}
