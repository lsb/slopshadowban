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
    /// (epoch << 32) | next task index. Claiming a task is a CAS that also checks the epoch,
    /// so a late worker can never take a task from the next job.
    claim: AtomicU64,
    n_tasks: AtomicUsize,
    done: AtomicUsize,
    job: AtomicU64, // two halves of a fat pointer would need 128 bits; store a thin ptr to it
    sleepers: AtomicUsize,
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
            n_tasks: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            job: AtomicU64::new(0),
            sleepers: AtomicUsize::new(0),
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
        let _guard = self.caller.lock().unwrap(); // one job at a time
        let s = self.shared;
        // Erase the lifetime: workers only dereference it while a task of this job is
        // unfinished, and we don't return until all tasks are done.
        let fat: *const Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static Job>(f) };
        let holder: *const *const Job = &fat;
        s.job.store(holder as u64, Relaxed);
        s.n_tasks.store(n, Relaxed);
        s.done.store(0, Relaxed);
        let epoch = (s.claim.load(Relaxed) >> 32) + 1;
        s.claim.store(epoch << 32, SeqCst); // publish
        if s.sleepers.load(SeqCst) > 0 {
            let _l = s.lock.lock().unwrap();
            s.wake.notify_all();
        }
        work(s, epoch);
        while s.done.load(Acquire) < n {
            std::hint::spin_loop();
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
        let i = (v & 0xffff_ffff) as usize;
        let n = s.n_tasks.load(Relaxed);
        if i >= n {
            return;
        }
        if s.claim.compare_exchange_weak(v, v + 1, AcqRel, Relaxed).is_err() {
            continue;
        }
        // Task i of this epoch is unfinished, so the caller is still waiting and `job` is live.
        let f: &Job = unsafe { &**(s.job.load(Relaxed) as *const *const Job) };
        f(i);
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
