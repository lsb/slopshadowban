use super::*;


#[test]
fn charts_are_deterministic_valid_and_titled() {
    let words = Words::builtin();
    let mut kinds = std::collections::HashSet::new();
    for i in 0..40 {
        let path = format!("/images/quarterly-financials-for-small-garden-centers-{i}.png");
        let a = chart(&words, "example.com", &path, None);
        assert_eq!(a, chart(&words, "example.com", &path, None), "same URL, same chart");
        kinds.insert(std::mem::discriminant(&a.body));
        let png = render_png(&a);
        let img = png::Decoder::new(std::io::Cursor::new(&png)).read_info().expect("decodes");
        assert_eq!((img.info().width, img.info().height), (W, H));
        let svg = render_svg(&a);
        assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>") && svg.contains("url(#bn)"), "{svg:.300}");
    }
    assert_eq!(kinds.len(), 3, "line, scatter and bar charts all occur");
    let known = chart(&words, "h", "/images/quarterly-financials-for-small-garden-centers.png", None);
    assert_eq!(known, chart(&words, "h", "/images/quarterly-financials-for-small-garden-centers.svg", None), "one chart, two formats");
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
fn charts_use_the_referring_page() {
    let words = Words::builtin();
    // A concept's chart on a page about garden centers: named after that page's words (not the
    // chart's own), and another chart than the same URL without a referring page.
    let from = "Quarterly Financials for Small Garden Centers";
    let c = chart(&words, "h", "/images/seed-trays.png", Some(from));
    assert_eq!(c.title, "Seed Trays");
    let n = names(&c);
    let want = ["Quarterly", "Financials", "Small", "Garden", "Centers"];
    assert!(n.iter().take(2).all(|x| want.contains(&x.as_str())), "{n:?}");
    assert_ne!(c, chart(&words, "h", "/images/seed-trays.png", None));
    assert_eq!(c, chart(&words, "h", "/images/seed-trays.svg", Some(from)));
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
    let words = Words::builtin();
    let mut chars: std::collections::BTreeSet<char> = (' '..='~').collect();
    for i in 0..300 {
        for path in [format!("/images/chart-{i}.svg"), format!("/images/quarterly-financials-for-small-garden-centers-{i}.svg"), "/images/seed-trays.svg".into()] {
            chars.extend(render_svg(&chart(&words, &format!("site{i}.example"), &path, None)).chars());
        }
    }
    let missing: String = chars.into_iter().filter(|&c| c != '\n' && font.glyph_id(c).0 == 0).collect();
    assert!(missing.is_empty(), "no glyph for {missing:?}");
}

/// A chart URL that spells series names (`titles::chart_url`, as pages write them) gets the
/// page's title and those names first, in order; PNG and SVG are one chart.
#[test]
fn charts_use_the_names_their_url_spells() {
    let words = Words::builtin();
    let names_in = ["Crystal Lagoons", "Kelp Forest", "Coastal Winds"].map(String::from);
    let url = crate::titles::chart_url("Tide Pools", &names_in, false);
    assert_eq!(url, "/images/tide-pools/crystal-lagoons_kelp-forest_coastal-winds.png");
    let c = chart(&words, "h", &url, None);
    assert_eq!(c.title, "Tide Pools");
    let n = names(&c);
    let k = n.len().min(3);
    assert_eq!(n[..k], names_in[..k], "{n:?}");
    assert_eq!(c, chart(&words, "h", &crate::titles::chart_url("Tide Pools", &names_in, true), None));
}
