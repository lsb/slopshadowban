//! A small fork-join pool for the many tiny parallel loops of single-token decoding.
//!
//! Rayon parks its workers on a condvar between calls, and waking them costs more than a
//! 512x512 matrix-vector product, so with ~250 calls per token it made decoding slower. Here
//! workers spin for a while after each job (decode calls arrive microseconds apart) and only
//! then park, so an idle server doesn't burn CPU.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

type Job = dyn Fn(usize) + Sync;

struct Shared {
    /// (epoch << 32) | (task count << 16) | next task index. Claiming a task is one CAS on
    /// all three, so a late worker can never take a task from the next job. (The count used to
    /// live in its own atomic, stored before the next epoch was published; a worker holding
    /// the old epoch's exhausted claim could read the new count, win the CAS and run the new
    /// job's closure early, which also let `done` reach n while a task was still running.
    /// Seen as an out-of-range panic in a weight slice under the server.)
    claim: AtomicU64,
    done: AtomicUsize,
    job: AtomicU64, // two halves of a fat pointer would need 128 bits; store a thin ptr to it
    sleepers: AtomicUsize,
    /// The first panic of the current job's tasks, re-raised by the caller once every task has
    /// finished. (Uncaught, a panic killed its worker, so `done` never reached n and the
    /// caller spun forever; in the caller's own task it poisoned `caller` for all later jobs.)
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    lock: Mutex<()>,
    wake: Condvar,
}

pub struct Pool {
    shared: &'static Shared,
    threads: usize,
    caller: Mutex<()>,
}

static POOL: OnceLock<Pool> = OnceLock::new();
const SPIN: Duration = Duration::from_millis(2);

/// Set the number of threads (including the calling thread). Call once before first use;
/// otherwise `KLM_THREADS` or 4 is used.
pub fn init(threads: usize) {
    let _ = POOL.set(Pool::new(threads.max(1)));
}

pub fn threads() -> usize {
    pool().threads
}

fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        Pool::new(std::env::var("KLM_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(4))
    })
}

/// Run f(0..n) across the pool and wait for all of them.
pub fn par_for(n: usize, f: &(dyn Fn(usize) + Sync)) {
    pool().run(n, f)
}

impl Pool {
    fn new(threads: usize) -> Self {
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            claim: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            job: AtomicU64::new(0),
            sleepers: AtomicUsize::new(0),
            panic: Mutex::new(None),
            lock: Mutex::new(()),
            wake: Condvar::new(),
        }));
        prefer_performance_cores();
        for _ in 1..threads {
            std::thread::spawn(move || {
                prefer_performance_cores();
                worker(shared)
            });
        }
        Pool { shared, threads, caller: Mutex::new(()) }
    }

    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 {
            return;
        }
        if self.threads == 1 || n == 1 {
            (0..n).for_each(f);
            return;
        }
        let guard = self.caller.lock().unwrap(); // one job at a time
        let s = self.shared;
        // Erase the lifetime: workers only dereference it while a task of this job is
        // unfinished, and we don't return until all tasks are done.
        let fat: *const Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static Job>(f) };
        let holder: *const *const Job = &fat;
        assert!(n <= 0xffff, "par_for: at most 65535 tasks");
        s.job.store(holder as u64, Relaxed);
        s.done.store(0, Relaxed);
        let epoch = ((s.claim.load(Relaxed) >> 32) + 1) & 0xffff_ffff;
        s.claim.store((epoch << 32) | ((n as u64) << 16), SeqCst); // publish
        if s.sleepers.load(SeqCst) > 0 {
            let _l = s.lock.lock().unwrap();
            s.wake.notify_all();
        }
        work(s, epoch);
        while s.done.load(Acquire) < n {
            std::hint::spin_loop();
        }
        let panic = s.panic.lock().unwrap().take();
        drop(guard); // released before unwinding, so it isn't poisoned
        if let Some(p) = panic {
            std::panic::resume_unwind(p);
        }
    }
}

/// Claim and run tasks of `epoch` until none are left.
fn work(s: &Shared, epoch: u64) {
    loop {
        let v = s.claim.load(Acquire);
        if v >> 32 != epoch {
            return;
        }
        let (n, i) = ((v >> 16) & 0xffff, v & 0xffff);
        if i >= n {
            return;
        }
        if s.claim.compare_exchange_weak(v, v + 1, AcqRel, Relaxed).is_err() {
            continue;
        }
        // Task i of this epoch is unfinished, so the caller is still waiting and `job` is live.
        let f: &Job = unsafe { &**(s.job.load(Relaxed) as *const *const Job) };
        if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(i as usize))) {
            s.panic.lock().unwrap().get_or_insert(p);
        }
        s.done.fetch_add(1, Release);
    }
}

fn worker(s: &'static Shared) {
    let mut seen = 0u64;
    loop {
        let start = Instant::now();
        let mut spins = 0u32;
        let epoch = loop {
            let e = s.claim.load(Acquire) >> 32;
            if e != seen {
                break Some(e);
            }
            spins += 1;
            if spins % 1024 == 0 && start.elapsed() > SPIN {
                break None;
            }
            std::hint::spin_loop();
        };
        match epoch {
            Some(e) => {
                seen = e;
                work(s, e);
            }
            None => {
                let mut l = s.lock.lock().unwrap();
                s.sleepers.fetch_add(1, SeqCst);
                while s.claim.load(SeqCst) >> 32 == seen {
                    l = s.wake.wait(l).unwrap();
                }
                s.sleepers.fetch_sub(1, SeqCst);
            }
        }
    }
}

/// On macOS, ask for the user-interactive QoS class so the scheduler keeps the thread on
/// performance cores (efficiency-core stragglers stall every fork-join).
pub fn prefer_performance_cores() {
    #[cfg(target_os = "macos")]
    unsafe {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos: u32, relpri: i32) -> i32;
        }
        pthread_set_qos_class_self_np(0x21, 0); // QOS_CLASS_USER_INTERACTIVE
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    /// Alternate job sizes back to back; every task index must run exactly once, and only
    /// below its own job's n. (Fails on the pre-fix pool: a stale claim runs the next job.)
    #[test]
    fn jobs_never_mix() {
        super::init(4);
        // Oversubscribe the CPU so workers get preempted mid-claim (the race needs that).
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hogs: Vec<_> = (0..32)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    while !stop.load(Relaxed) {
                        std::hint::spin_loop();
                    }
                })
            })
            .collect();
        let sizes = [65usize, 1 + 1, 8, 4, 33, 3, 64, 2];
        let mut bad = 0;
        for round in 0..200_000 {
            let n = sizes[round % sizes.len()];
            let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
            let oob = AtomicU32::new(0);
            super::par_for(n, &|i| match hits.get(i) {
                Some(h) => {
                    h.fetch_add(1, Relaxed);
                }
                None => {
                    oob.fetch_add(1, Relaxed);
                }
            });
            // A task that was counted as done must have finished: all hits are visible now.
            if oob.load(Relaxed) != 0 || hits.iter().any(|h| h.load(Relaxed) != 1) {
                bad += 1;
            }
        }
        stop.store(true, Relaxed);
        hogs.into_iter().for_each(|h| h.join().unwrap());
        assert_eq!(bad, 0, "rounds where tasks were lost, repeated or out of range");
    }

    /// A panicking task must surface as a panic of `par_for` (so the server's spawn_blocking
    /// reports it), without hanging and without breaking later jobs. Every task index panics
    /// once, so both the caller's own tasks and workers' tasks are covered.
    #[test]
    fn panic_in_task_is_contained() {
        super::init(4);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut caught = 0;
            for bad in 0..64usize {
                let r = std::panic::catch_unwind(|| {
                    super::par_for(64, &|i| {
                        if i == bad {
                            panic!("task {i}");
                        }
                    })
                });
                caught += r.is_err() as usize;
                let n = AtomicU32::new(0);
                let ok = std::panic::catch_unwind(|| {
                    super::par_for(64, &|_| {
                        n.fetch_add(1, Relaxed);
                    })
                });
                if ok.is_err() || n.load(Relaxed) != 64 {
                    tx.send(Err(format!("job after panic {bad} failed"))).unwrap();
                    return;
                }
            }
            tx.send(Ok(caught)).unwrap();
        });
        match rx.recv_timeout(std::time::Duration::from_secs(20)) {
            Ok(Ok(caught)) => assert_eq!(caught, 64, "every panic reaches the caller"),
            Ok(Err(e)) => panic!("{e}"),
            Err(_) => panic!("par_for hung after a panicking task"),
        }
    }
}
