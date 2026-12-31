//! Keeps the pictures that are decoded at the same time within the memory of
//! the computer.
//!
//! A tiny file can hold a gigantic picture, so the size of files says nothing.
//! Several of them in one folder could otherwise stop the whole computer.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::{Cancel, Error, Result, platform};

const MEBIBYTE: u64 = 1024 * 1024;
/// Work up to this size never waits and is never refused. It covers the usual
/// photos, of which only a few are decoded at the same time.
const SMALL: u64 = 256 * MEBIBYTE;
/// Assumed when the system does not tell how much memory it has.
const USUAL_MEMORY: u64 = 8 * 1024 * MEBIBYTE;
/// How often waiting work looks whether it is still needed.
const CANCEL_INTERVAL: Duration = Duration::from_millis(50);

/// Memory for decoding pictures.
pub(crate) static PICTURES: Budget = Budget::new(2, limit_of_computer);
/// Memory for the files they are decoded from. A separate budget, because work
/// that holds a file waits for the memory of its picture.
pub(crate) static FILES: Budget = Budget::new(4, limit_of_computer);

/// What to do while other large pictures use the memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Patience {
    /// Fail with [`Error::Busy`], so that smaller pictures can go first.
    GiveWay,
    /// Wait for the memory.
    Wait,
}

/// Memory that large pieces of work share.
#[derive(Debug)]
pub(crate) struct Budget {
    /// Work that runs at the same time gets this fraction of the limit. A
    /// single piece may use all of it.
    fraction: u64,
    limit: fn() -> u64,
    state: Mutex<State>,
    released: Condvar,
}

#[derive(Debug)]
struct State {
    in_use: u64,
    /// The limit when the running work started.
    limit: u64,
    /// Counts how often memory was given back.
    releases: u64,
}

/// Memory that is given back when this is dropped.
#[derive(Debug)]
pub(crate) struct Reservation<'a> {
    budget: &'a Budget,
    bytes: u64,
}

impl Budget {
    const fn new(fraction: u64, limit: fn() -> u64) -> Self {
        Self {
            fraction,
            limit,
            state: Mutex::new(State {
                in_use: 0,
                limit: 0,
                releases: 0,
            }),
            released: Condvar::new(),
        }
    }

    /// Takes `bytes` out of the budget.
    ///
    /// # Errors
    ///
    /// Fails with [`Error::Busy`] while other work leaves too little memory, and
    /// with [`Error::NotEnoughMemory`] when waiting would not help.
    pub(crate) fn reserve(&self, bytes: u64) -> Result<Reservation<'_>> {
        if bytes <= SMALL {
            return Ok(Reservation {
                budget: self,
                bytes: 0,
            });
        }
        let mut state = self.lock();
        if state.in_use == 0 {
            state.limit = (self.limit)();
            if bytes > state.limit {
                return Err(Error::NotEnoughMemory);
            }
        } else if state.in_use.saturating_add(bytes) > state.limit / self.fraction {
            return Err(Error::Busy);
        }
        state.in_use += bytes;
        Ok(Reservation {
            budget: self,
            bytes,
        })
    }

    /// Does work that takes its memory from this budget.
    ///
    /// Must not wait on a rayon thread. While it waits for parts of its own work
    /// such a thread starts other jobs, which could then wait for the memory
    /// that the job below them holds.
    ///
    /// # Errors
    ///
    /// Fails like `work`. When it waits, it never fails with [`Error::Busy`], but
    /// with [`Error::Cancelled`] when `cancel` was triggered meanwhile.
    pub(crate) fn run<T>(
        &self,
        patience: Patience,
        cancel: &Cancel,
        mut work: impl FnMut() -> Result<T>,
    ) -> Result<T> {
        loop {
            let seen = self.lock().releases;
            match work() {
                Err(Error::Busy) if patience == Patience::Wait => {
                    self.wait_for_release(seen, cancel)?;
                }
                result => return result,
            }
        }
    }

    fn wait_for_release(&self, seen: u64, cancel: &Cancel) -> Result<()> {
        let mut state = self.lock();
        while state.releases == seen {
            cancel.check()?;
            state = self
                .released
                .wait_timeout(state, CANCEL_INTERVAL)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        Ok(())
    }

    /// Whether `bytes` can be used for long without holding up other work.
    pub(crate) fn fits(&self, bytes: u64) -> bool {
        bytes <= SMALL.max(self.shared())
    }

    /// Memory that work can use without being alone.
    pub(crate) fn shared(&self) -> u64 {
        (self.limit)() / self.fraction
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        let mut state = self.budget.lock();
        state.in_use -= self.bytes;
        state.releases += 1;
        drop(state);
        self.budget.released.notify_all();
    }
}

fn limit_of_computer() -> u64 {
    let (total, free) = platform::memory().unwrap_or((USUAL_MEMORY, USUAL_MEMORY));
    limit_for(total, free)
}

/// Leaves the other half of the memory, and some of what is free, to the rest
/// of the system.
fn limit_for(total: u64, free: u64) -> u64 {
    (total / 2).min(free / 4 * 3).max(SMALL)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;

    const LIMIT: u64 = 4000 * MEBIBYTE;
    const MOMENT: Duration = Duration::from_millis(150);
    const PATIENCE: Duration = Duration::from_secs(10);

    fn budget() -> Budget {
        Budget::new(2, || LIMIT)
    }

    fn reserve(budget: &Budget, mebibytes: u64) -> Result<Reservation<'_>> {
        budget.reserve(mebibytes * MEBIBYTE)
    }

    #[test]
    fn run_should_wait_until_other_large_work_is_done() {
        let budget = budget();
        let first = reserve(&budget, 1500).expect("nothing else runs");
        std::thread::scope(|scope| {
            let (sender, started) = channel();
            let budget = &budget;
            scope.spawn(move || {
                let second = budget
                    .run(Patience::Wait, &Cancel::default(), || reserve(budget, 600))
                    .expect("fits later");
                sender.send(()).expect("the test listens");
                drop(second);
            });
            assert!(
                started.recv_timeout(MOMENT).is_err(),
                "both together exceed the shared half"
            );
            drop(first);
            assert!(
                started.recv_timeout(PATIENCE).is_ok(),
                "starts when the memory is free again"
            );
        });
    }

    #[test]
    fn reserve_should_return_at_once_when_other_work_needs_the_memory() {
        let budget = budget();
        let _running = reserve(&budget, 1500).expect("nothing else runs");
        assert!(
            matches!(reserve(&budget, 600), Err(Error::Busy)),
            "the caller decides whether to wait"
        );
    }

    #[test]
    fn reserve_should_run_large_work_together_when_it_fits() {
        let budget = budget();
        let running: Vec<_> = (0..4).map(|_| reserve(&budget, 500)).collect();
        assert!(
            running.iter().all(Result::is_ok),
            "together exactly the shared half"
        );
    }

    #[test]
    fn reserve_should_accept_work_above_the_shared_part_when_it_is_alone() {
        assert!(reserve(&budget(), 3900).is_ok(), "below the limit");
    }

    #[test]
    fn reserve_should_refuse_what_exceeds_the_limit() {
        assert!(
            matches!(reserve(&budget(), 4001), Err(Error::NotEnoughMemory)),
            "would never fit"
        );
    }

    #[test]
    fn reserve_should_never_hold_up_usual_photos() {
        let budget = Budget::new(2, || 0);
        let running: Vec<_> = (0..20).map(|_| reserve(&budget, 200)).collect();
        assert!(running.iter().all(Result::is_ok), "small work always runs");
    }

    #[test]
    fn run_should_stop_waiting_when_cancelled() {
        let budget = budget();
        let _running = reserve(&budget, 2000).expect("nothing else runs");
        let cancel = Cancel::default();
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| {
                budget
                    .run(Patience::Wait, &cancel, || reserve(&budget, 2000))
                    .map(drop)
            });
            std::thread::sleep(MOMENT);
            cancel.cancel();
            assert!(
                matches!(
                    waiting.join().expect("does not panic"),
                    Err(Error::Cancelled)
                ),
                "nobody needs the result any more"
            );
        });
    }

    #[test]
    fn fits_should_leave_room_for_other_work() {
        let budget = budget();
        assert_eq!(
            [100, 2000, 2001].map(|size| budget.fits(size * MEBIBYTE)),
            [true, true, false],
            "only the shared half"
        );
    }

    #[test]
    fn limit_for_should_follow_total_and_free_memory() {
        let gigabytes = |count: u64| count * 1024 * MEBIBYTE;
        assert_eq!(
            [(16, 12), (16, 4), (16, 0)]
                .map(|(total, free)| limit_for(gigabytes(total), gigabytes(free))),
            [gigabytes(8), gigabytes(3), SMALL],
            "half of all memory, but not more than is free"
        );
    }
}
