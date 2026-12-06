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
