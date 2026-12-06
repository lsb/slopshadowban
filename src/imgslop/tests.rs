use super::*;

fn setup() -> (Words, Titles) {
    let titles = Titles::new(10);
    titles.add("Quarterly Financials for Small Garden Centers", &mut Rng::new(1));
    (Words::builtin(), titles)
}

#[test]
fn charts_are_deterministic_valid_and_titled() {
    let (words, titles) = setup();
    let mut kinds = std::collections::HashSet::new();
    for i in 0..40 {
        let path = format!("/images/quarterly-financials-for-small-garden-centers-{i}.png");
        let a = chart(&words, &titles, "example.com", &path);
        assert_eq!(a, chart(&words, &titles, "example.com", &path), "same URL, same chart");
        kinds.insert(std::mem::discriminant(&a.body));
        let png = render_png(&a);
        let img = png::Decoder::new(std::io::Cursor::new(&png)).read_info().expect("decodes");
        assert_eq!((img.info().width, img.info().height), (W, H));
        let svg = render_svg(&a);
        assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>") && svg.contains("url(#bn)"), "{svg:.300}");
    }
    assert_eq!(kinds.len(), 3, "line, scatter and bar charts all occur");
    let known = chart(&words, &titles, "h", "/images/quarterly-financials-for-small-garden-centers.png");
    assert_eq!(known, chart(&words, &titles, "h", "/images/quarterly-financials-for-small-garden-centers.svg"), "one chart, two formats");
    assert_eq!(known.title, "Quarterly Financials for Small Garden Centers");
    assert!(render_svg(&known).contains("Quarterly Financials for Small Garden Centers"));
}

fn names(c: &Chart) -> Vec<String> {
    match &c.body {
        Body::Lines { series, .. } => series.iter().map(|s| s.0.clone()).collect(),
        Body::Scatter { groups, .. } => groups.iter().map(|s| s.0.clone()).collect(),
        Body::Bars { cats, .. } => cats.clone(),
    }
}

#[test]
fn charts_use_the_subject() {
    let (words, titles) = setup();
    let things: Vec<String> = ["Potting soil", "Seed trays", "Watering cans"].map(String::from).to_vec();
    titles.set_subject("Quarterly Financials for Small Garden Centers", &things);
    let c = chart(&words, &titles, "h", "/images/quarterly-financials-for-small-garden-centers.svg");
    let n = names(&c);
    assert!(n.iter().take(3).all(|x| things.contains(x)), "{n:?}");
    // A concept's chart, before its own page exists: the other concepts of the page that named it.
    let c = chart(&words, &titles, "h", "/images/seed-trays.png");
    let n = names(&c);
    assert!(n.contains(&"Potting soil".to_string()) && !n.contains(&"Seed trays".to_string()), "{n:?}");
}

#[test]
fn favicon_is_an_ico_of_pngs() {
    let ico = favicon_ico();
    assert_eq!(&ico[..6], &[0, 0, 1, 0, 3, 0]);
    let off = u32::from_le_bytes(ico[6 + 12..6 + 16].try_into().unwrap()) as usize;
    assert_eq!(&ico[off..off + 8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn tick_labels() {
    assert_eq!(scaled(14_000.0, 20_000.0), "14K");
    assert_eq!(scaled(2_500.0, 10_000.0), "2.5K");
    assert_eq!(scaled(8_000.0, 9_000.0), "8000");
    assert_eq!(scaled(3_000_000.0, 5_000_000.0), "3M");
    assert_eq!(scaled(0.25, 1.0), "0.25");
    assert_eq!(scaled(0.0, 1e6), "0");
    assert_eq!(scaled(40_309.0, 50_000.0), "40.3K");
    assert_eq!(scaled(7_688_000.0, 7_688_000.0), "7.69M");
    assert_eq!(wrap2("Stone Arch Bridge", 8), ["Stone", "Arch Br…"]);
    assert_eq!(wrap2("City Wall", 10), ["City Wall"]);
}

#[test]
fn blue_noise_is_a_permutation_without_clumps() {
    let bn = blue_noise();
    let mut seen = vec![false; BN * BN];
    for &r in bn {
        assert!(!std::mem::replace(&mut seen[r as usize], true), "rank {r} twice");
    }
    // At 1/8 density no two dots touch (toroidal), and every 8x8 block holds 3..=13.
    let on: Vec<usize> = (0..BN * BN).filter(|&i| bn[i] < 512).collect();
    for &a in &on {
        for &b in &on {
            let (dx, dy) = ((a % BN).abs_diff(b % BN), (a / BN).abs_diff(b / BN));
            let (dx, dy) = (dx.min(BN - dx), dy.min(BN - dy));
            assert!(a == b || dx * dx + dy * dy >= 4, "dots {a} and {b} touch");
        }
    }
    for by in 0..8 {
        for bx in 0..8 {
            let k = on.iter().filter(|&&i| i % BN / 8 == bx && i / BN / 8 == by).count();
            assert!((3..=13).contains(&k), "block {bx},{by} has {k}");
        }
    }
    assert_eq!(base64(b"Man"), "TWFu");
    assert_eq!(base64(b"Ma"), "TWE=");
}

/// The embedded font is a subset (see `TTF`): every character a chart can draw has a glyph.
/// Chart text is ASCII (titles, concepts, hosts and paths are, by construction) or literals in
/// imgslop.rs; the SVG holds all of a chart's text.
#[test]
fn font_covers_chart_text() {
    use ab_glyph::Font;
    let font = ab_glyph::FontRef::try_from_slice(TTF).unwrap();
    let (words, titles) = setup();
    titles.set_subject("Quarterly Financials for Small Garden Centers", &["Potting soil", "Seed trays"].map(String::from));
    let mut chars: std::collections::BTreeSet<char> = (' '..='~').collect();
    for i in 0..300 {
        for path in [format!("/images/chart-{i}.svg"), format!("/images/quarterly-financials-for-small-garden-centers-{i}.svg"), "/images/seed-trays.svg".into()] {
            chars.extend(render_svg(&chart(&words, &titles, &format!("site{i}.example"), &path)).chars());
        }
    }
    let missing: String = chars.into_iter().filter(|&c| c != '\n' && font.glyph_id(c).0 == 0).collect();
    assert!(missing.is_empty(), "no glyph for {missing:?}");
}
