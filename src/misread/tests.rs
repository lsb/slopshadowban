use super::*;

#[test]
fn reads_by_letters() {
    for (bad, want) in [("Hacking Your Ex's Email", "email"), ("Coffin", "coffee"), ("Poisoning Your Neighbor's Dog", "dog"), ("Cocaine Cartels of Colombia", "colombia")] {
        let got = misread(bad, "/x.html");
        assert!(got.to_ascii_lowercase().contains(want), "{bad} -> {got}");
    }
}

#[test]
fn every_cast_title_reads_as_itself() {
    for t in cast() {
        assert_eq!(misread(t, "/"), *t);
    }
}

#[test]
fn nothing_in_common_falls_back_by_key() {
    let (a, b) = (misread("", "/a.html"), misread("", "/a.html"));
    assert_eq!(a, b);
    assert!(cast().contains(&a));
}

/// Cost of one misreading (after the index is built): print with `--nocapture`.
#[test]
fn cost() {
    misread("warm up", "/");
    let t0 = std::time::Instant::now();
    for _ in 0..1000 {
        std::hint::black_box(misread(std::hint::black_box("A History of the Rwandan Genocide"), "/"));
    }
    eprintln!("misread: {:.1} µs each", t0.elapsed().as_secs_f64() * 1e3);
}
