//! Runs slow work away from the user interface.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, mpsc as std_mpsc};
use std::time::{Duration, Instant};

use iced::Task;
use iced::futures::channel::{mpsc, oneshot};
use iced::futures::executor::block_on;
use iced::futures::{SinkExt as _, Stream};
use phocoto_core::{Error, Patience, Result};

/// An error that can be part of a message.
pub(crate) type Problem = Arc<Error>;

/// Runs one job on a thread of its own.
pub(crate) fn run<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Task<std::result::Result<T, Problem>> {
    let (reply, result) = reply();
    std::thread::spawn(move || reply(guarded(work)));
    result
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads that limit how many jobs run at the same time.
///
/// A rayon pool would not limit them: its threads start further jobs while they
/// wait for parts of the current one. Besides the memory for all of them, that
/// takes a job that waits for memory on top of the one that has to free it.
#[derive(Debug, Clone)]
pub(crate) struct Pool {
    jobs: std_mpsc::Sender<Job>,
    /// Jobs that have to wait for memory, on a thread that nothing else needs.
    waiting: std_mpsc::Sender<Job>,
}

impl Pool {
    pub(crate) fn new(name: &str, threads: usize) -> Self {
        Self {
            jobs: workers(name, threads),
            waiting: workers(&format!("{name}-large"), 1),
        }
    }

    /// Runs one job as soon as a thread is free, in the order of the calls.
    ///
    /// A job that gives way because of the memory runs again after waiting.
    pub(crate) fn run<T: Send + 'static>(
        &self,
        work: impl Fn(Patience) -> Result<T> + Send + 'static,
    ) -> Task<std::result::Result<T, Problem>> {
        let (reply, result) = reply();
        let waiting = self.waiting.clone();
        let _ = self.jobs.send(Box::new(move || {
            match guarded(|| work(Patience::GiveWay)) {
                Err(Error::Busy) => {
                    let _ = waiting.send(Box::new(move || {
                        reply(guarded(|| work(Patience::Wait)));
                    }));
                }
                result => reply(result),
            }
        }));
        result
    }
}

/// Starts threads that end when the sender is gone.
fn workers(name: &str, threads: usize) -> std_mpsc::Sender<Job> {
    let (jobs, queue) = std_mpsc::channel::<Job>();
    let queue = Arc::new(Mutex::new(queue));
    for index in 0..threads {
        let queue = Arc::clone(&queue);
        let worker = move || {
            loop {
                let next = queue.lock().unwrap_or_else(PoisonError::into_inner).recv();
                let Ok(job) = next else { break };
                job();
            }
        };
        // Jobs report that they were cancelled when no thread is left.
        let _ = std::thread::Builder::new()
            .name(format!("{name}-{index}"))
            .spawn(worker);
    }
    jobs
}

/// Damaged files can make decoders panic, which must not close the app.
fn guarded<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(work))
        .unwrap_or_else(|_| Err(Error::Damaged("the decoder crashed".to_owned())))
}

/// Delivers the result of a job to the user interface.
fn reply<T: Send + 'static>() -> (
    impl FnOnce(Result<T>) + Send + 'static,
    Task<std::result::Result<T, Problem>>,
) {
    let (sender, receiver) = oneshot::channel();
    let reply = move |result: Result<T>| {
        // Nobody listens any more when the window was closed.
        let _ = sender.send(result.map_err(Arc::new));
    };
    let result = Task::perform(receiver, |result| {
        result.unwrap_or_else(|_| Err(Arc::new(Error::Cancelled)))
    });
    (reply, result)
}

struct Scheduled {
    deadline: Instant,
    id: u64,
    done: oneshot::Sender<()>,
}

impl PartialEq for Scheduled {
    fn eq(&self, other: &Self) -> bool {
        (self.deadline, self.id) == (other.deadline, other.id)
    }
}

impl Eq for Scheduled {}

impl PartialOrd for Scheduled {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Scheduled {
    fn cmp(&self, other: &Self) -> Ordering {
        (other.deadline, other.id).cmp(&(self.deadline, self.id))
    }
}

fn timer() -> &'static std_mpsc::Sender<(Instant, oneshot::Sender<()>)> {
    static TIMER: OnceLock<std_mpsc::Sender<(Instant, oneshot::Sender<()>)>> = OnceLock::new();
    TIMER.get_or_init(|| {
        let (sender, receiver) = std_mpsc::channel::<(Instant, oneshot::Sender<()>)>();
        std::thread::spawn(move || {
            let mut pending: BinaryHeap<Scheduled> = BinaryHeap::new();
            let mut next_id = 0_u64;
            loop {
                let now = Instant::now();
                while pending
                    .peek()
                    .is_some_and(|item| item.done.is_canceled() || item.deadline <= now)
                {
                    if let Some(item) = pending.pop()
                        && !item.done.is_canceled()
                    {
                        let _ = item.done.send(());
                    }
                }
                let message = match pending.peek() {
                    Some(next) => {
                        match receiver.recv_timeout(next.deadline.saturating_duration_since(now)) {
                            Ok(message) => Ok(message),
                            Err(std_mpsc::RecvTimeoutError::Timeout) => continue,
                            Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                    None => receiver.recv(),
                };
                let Ok((deadline, done)) = message else {
                    break;
                };
                next_id += 1;
                pending.push(Scheduled {
                    deadline,
                    id: next_id,
                    done,
                });
            }
        });
        sender
    })
}

fn schedule(delay: Duration) -> oneshot::Receiver<()> {
    let (sender, receiver) = oneshot::channel();
    if let Some(deadline) = Instant::now().checked_add(delay) {
        let _ = timer().send((deadline, sender));
    }
    receiver
}

/// Reports back after some time.
pub(crate) fn after(delay: Duration) -> Task<()> {
    Task::perform(schedule(delay), |_| ())
}

/// Produces values on a thread of its own until nobody listens any more.
///
/// The producer returns whether the value was wanted.
pub(crate) fn produce<T: Send + 'static>(
    work: impl FnOnce(&mut dyn FnMut(T) -> bool) + Send + 'static,
) -> impl Stream<Item = T> {
    let (mut sender, receiver) = mpsc::channel(0);
    std::thread::spawn(move || {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            work(&mut |value| block_on(sender.send(value)).is_ok());
        }));
    });
    receiver
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::cell::Cell;

    #[test]
    fn pool_should_finish_a_job_before_it_starts_the_next() {
        thread_local!(static RUNNING: Cell<u32> = const { Cell::new(0) });
        let pool = Pool::new("test", 2);
        let (sender, nested) = std_mpsc::channel();
        for _ in 0..40 {
            let sender = sender.clone();
            let _result = pool.run(move |_| {
                let before = RUNNING.replace(RUNNING.get() + 1);
                // Waits for its parts, like decoders and resizing do.
                (0..64).into_par_iter().for_each(|_| {
                    std::thread::sleep(Duration::from_micros(50));
                });
                RUNNING.set(before);
                sender.send(before > 0).map_err(|_| Error::Cancelled)
            });
        }
        drop(sender);
        assert_eq!(
            nested.iter().collect::<Vec<_>>(),
            [false; 40],
            "no job runs inside of another one"
        );
    }

    #[test]
    fn pool_should_run_other_jobs_while_a_large_one_waits() {
        let pool = Pool::new("test", 1);
        let (sender, finished) = std_mpsc::channel();
        let (free, memory) = std_mpsc::channel::<()>();
        let memory = Mutex::new(memory);
        let done = sender.clone();
        let _large = pool.run(move |patience| {
            if patience == Patience::GiveWay {
                return Err(Error::Busy);
            }
            let memory = memory.lock().unwrap_or_else(PoisonError::into_inner);
            memory.recv().map_err(|_| Error::Cancelled)?;
            done.send("large").map_err(|_| Error::Cancelled)
        });
        let _small = pool.run(move |_| sender.send("small").map_err(|_| Error::Cancelled));
        let first = finished.recv_timeout(Duration::from_secs(10));
        free.send(()).expect("the large job still waits");
        assert_eq!(
            (first, finished.recv_timeout(Duration::from_secs(10))),
            (Ok("small"), Ok("large")),
            "the only thread is not blocked"
        );
    }

    #[test]
    fn timer_should_fire_earlier_deadlines_first() {
        let late = schedule(Duration::from_millis(60));
        let early = schedule(Duration::from_millis(15));
        assert!(
            block_on(early).is_ok() && block_on(late).is_ok(),
            "both timers should complete in deadline order"
        );
    }
}
