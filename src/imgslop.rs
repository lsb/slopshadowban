//! Procedural images: charts (line, stacked area, scatter, bar) as PNG or SVG, and the site
//! logo/favicon.
//!
//! Like the JSON, charts come from code, not the model, and like links they are about something:
//! `/images/{slug}.png` is the chart of the page that slug names, titled with that page's title,
//! its series/groups/categories named after that page's concepts. Generation makes a `Chart`
//! (plain data); `plotters` draws it (PNG via its bitmap backend with an embedded DejaVu Sans
//! Condensed, or SVG). Background and plot panel are dithered with blue noise (a 64x64
//! void-and-cluster tile, offset per URL).

use crate::jsonslop::{Rng, Words, hash};
use crate::titles::Titles;
use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};

pub const W: u32 = 800;
pub const H: u32 = 500;

const BG: RGBColor = RGBColor(255, 255, 255);
const PANEL: RGBColor = RGBColor(247, 248, 250);
const TEXT: RGBColor = RGBColor(34, 38, 43);
const AXIS: RGBColor = RGBColor(110, 116, 124);
const GRID: RGBColor = RGBColor(226, 229, 234);
const SERIES: [RGBColor; 8] = [
    RGBColor(31, 95, 168),
    RGBColor(224, 123, 40),
    RGBColor(44, 156, 106),
    RGBColor(194, 59, 59),
    RGBColor(122, 91, 181),
    RGBColor(140, 109, 79),
    RGBColor(208, 99, 168),
    RGBColor(90, 107, 123),
];
/// Blue-noise dots: this color at this alpha over the background and the plot panel.
const NOISE_RGB: [u8; 3] = [30, 50, 90];
const NOISE_ALPHA: u8 = 28;
const FONT: &str = "sans-serif";

const TTF: &[u8] = include_bytes!("../assets/fonts/DejaVuSansCondensed.ttf");

fn fonts() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| assert!(plotters::style::register_font(FONT, FontStyle::Normal, TTF).is_ok(), "font"));
}

/// The bitmap backend with our own text drawing. plotters 0.3.7's ab_glyph text drops each
/// glyph's left bearing (a "1" or "." sits at the left of its advance: "2 01 3") and rounds each
/// glyph's vertical offset separately (a "." 1 px off at 12 px); seen in step 12. Here glyphs
/// are placed by ab_glyph's own layout (bearings, kerning) and rounded once per pixel.
/// Everything else is passed through.
struct Px<'a>(BitMapBackend<'a>);

mod px_impl {
    use super::Px;
    use ab_glyph::{Font, FontRef, ScaleFont, point};
    use plotters::prelude::*;
    use plotters_backend::text_anchor::{HPos, VPos};
    use plotters_backend::{BackendColor, BackendCoord, BackendStyle, BackendTextStyle, DrawingErrorKind};

    fn font() -> &'static FontRef<'static> {
        static F: std::sync::OnceLock<FontRef<'static>> = std::sync::OnceLock::new();
        F.get_or_init(|| FontRef::try_from_slice(super::TTF).expect("font"))
    }

    /// Glyphs positioned from a top-left origin, and the box size.
    fn layout(text: &str, size: f64) -> (Vec<ab_glyph::Glyph>, f32, f32) {
        let f = font().as_scaled(size as f32);
        let (mut x, mut prev, mut out) = (0.0f32, None, Vec::new());
        for c in text.chars() {
            let id = f.glyph_id(c);
            if let Some(p) = prev {
                x += f.kern(p, id);
            }
            out.push(id.with_scale_and_position(f.scale(), point(x, f.ascent())));
            x += f.h_advance(id);
            prev = Some(id);
        }
        (out, x, f.ascent() - f.descent())
    }

    type R<'a> = Result<(), DrawingErrorKind<<BitMapBackend<'a> as DrawingBackend>::ErrorType>>;

    impl<'a> DrawingBackend for Px<'a> {
        type ErrorType = <BitMapBackend<'a> as DrawingBackend>::ErrorType;
        fn get_size(&self) -> (u32, u32) {
            self.0.get_size()
        }
        fn ensure_prepared(&mut self) -> R<'a> {
            self.0.ensure_prepared()
        }
        fn present(&mut self) -> R<'a> {
            self.0.present()
        }
        fn draw_pixel(&mut self, p: BackendCoord, c: BackendColor) -> R<'a> {
            self.0.draw_pixel(p, c)
        }
        fn draw_line<S: BackendStyle>(&mut self, a: BackendCoord, b: BackendCoord, s: &S) -> R<'a> {
            self.0.draw_line(a, b, s)
        }
        fn draw_rect<S: BackendStyle>(&mut self, a: BackendCoord, b: BackendCoord, s: &S, fill: bool) -> R<'a> {
            self.0.draw_rect(a, b, s, fill)
        }
        fn draw_path<S: BackendStyle, I: IntoIterator<Item = BackendCoord>>(&mut self, p: I, s: &S) -> R<'a> {
            self.0.draw_path(p, s)
        }
        fn draw_circle<S: BackendStyle>(&mut self, c: BackendCoord, r: u32, s: &S, fill: bool) -> R<'a> {
            self.0.draw_circle(c, r, s, fill)
        }
        fn fill_polygon<S: BackendStyle, I: IntoIterator<Item = BackendCoord>>(&mut self, v: I, s: &S) -> R<'a> {
            self.0.fill_polygon(v, s)
        }
        fn blit_bitmap(&mut self, p: BackendCoord, wh: (u32, u32), src: &[u8]) -> R<'a> {
            self.0.blit_bitmap(p, wh, src)
        }
        fn estimate_text_size<S: BackendTextStyle>(&self, text: &str, s: &S) -> Result<(u32, u32), DrawingErrorKind<Self::ErrorType>> {
            let (_, w, h) = layout(text, s.size());
            Ok((w.ceil() as u32, h.ceil() as u32))
        }
        fn draw_text<S: BackendTextStyle>(&mut self, text: &str, s: &S, pos: BackendCoord) -> R<'a> {
            let color = s.color();
            let (glyphs, w, h) = layout(text, s.size());
            let dx = match s.anchor().h_pos {
                HPos::Left => 0.0,
                HPos::Right => -w,
                HPos::Center => -w / 2.0,
            };
            let dy = match s.anchor().v_pos {
                VPos::Top => 0.0,
                VPos::Center => -h / 2.0,
                VPos::Bottom => -h,
            };
            let trans = s.transform();
            let (bw, bh) = self.0.get_size();
            for g in glyphs {
                let Some(o) = font().outline_glyph(g) else { continue };
                let b = o.px_bounds();
                let mut px = Vec::new();
                o.draw(|x, y, cov| px.push((x, y, cov)));
                for (x, y, cov) in px {
                    let (lx, ly) = ((b.min.x + x as f32 + dx).round() as i32, (b.min.y + y as f32 + dy).round() as i32);
                    let (tx, ty) = trans.transform(lx, ly);
                    let (ax, ay) = (pos.0 + tx, pos.1 + ty);
                    if cov > 0.0 && ax >= 0 && ay >= 0 && (ax as u32) < bw && (ay as u32) < bh {
                        self.0.draw_pixel((ax, ay), BackendColor { alpha: color.alpha * cov.min(1.0) as f64, rgb: color.rgb })?;
                    }
                }
            }
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------------------------
// What a chart shows

/// A chart as data; `render_png`/`render_svg` draw it.
#[derive(Clone, Debug, PartialEq)]
pub struct Chart {
    pub title: String,
    pub caption: String,
    pub source: String,
    pub x_label: String,
    pub y_label: String,
    pub body: Body,
    /// Blue-noise tile offset and dot density.
    pub noise: (usize, usize, f32),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Body {
    /// Yearly/quarterly/monthly series from `start`; `stacked`: values are cumulative.
    Lines { start: f64, per_year: f64, series: Vec<(String, Vec<f64>)>, stacked: bool },
    /// Point groups and the least-squares fit over all points: (intercept, slope, r).
    Scatter { groups: Vec<(String, Vec<(f64, f64)>)>, fit: (f64, f64, f64) },
    /// One value per category per series.
    Bars { cats: Vec<String>, series: Vec<(String, Vec<f64>)> },
}

fn unif(rng: &mut Rng) -> f64 {
    ((rng.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn gauss(rng: &mut Rng) -> f64 {
    let (u, v) = (unif(rng), unif(rng));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// Tick or value label: suffix K/M/B by the axis' largest magnitude (one suffix per axis),
/// 3 significant digits (at most 3 decimals), trailing zeros dropped.
fn scaled(v: f64, max_abs: f64) -> String {
    let (div, suf) = if max_abs >= 1e9 {
        (1e9, "B")
    } else if max_abs >= 1e6 {
        (1e6, "M")
    } else if max_abs >= 1e4 {
        (1e3, "K")
    } else {
        (1.0, "")
    };
    let x = v / div;
    let dec = if x == 0.0 { 0 } else { (2 - x.abs().log10().floor() as i32).clamp(0, 3) as usize };
    let s = format!("{x:.dec$}");
    let s = if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.') } else { &s };
    match s {
        "0" | "-0" => "0".into(),
        s => format!("{s}{suf}"),
    }
}

/// What a chart measures, with its unit.
const MEASURES: &[(&str, &str)] = &[
    ("Volume", "m³"),
    ("Cost", "$M"),
    ("Revenue", "$M"),
    ("Length", "km"),
    ("Share", "%"),
    ("Output", "t"),
    ("Visitors", "thousands"),
    ("Rainfall", "mm"),
    ("Energy use", "kWh"),
    ("Count", "units"),
    ("Condition score", "index"),
    ("Emissions", "ppm"),
    ("Duration", "h"),
    ("Weight", "kg"),
    ("Price", "$"),
    ("Temperature", "°C"),
];
const GROUPINGS: &[&str] = &["by type", "by site", "by component", "by source", "by item"];
const SOURCES: &[&str] = &["field survey", "annual report", "census", "registry", "inventory", "monitoring network"];
const ADJ: &[&str] = &["Seasonally adjusted", "3-month average", "Preliminary", "Indexed", "Revised", "Estimates", "Nominal", "Per capita"];

struct Gen<'a> {
    rng: Rng,
    words: &'a [String],
    topic: Vec<String>,
    /// The subject's concepts (shuffled): used first for series, groups and categories, once each.
    names: Vec<String>,
    next_name: usize,
    used: std::collections::HashSet<String>,
}

fn capitalize(w: &str) -> String {
    let mut c = w.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

impl Gen<'_> {
    fn word(&mut self) -> String {
        if !self.topic.is_empty() && self.rng.chance(0.3) { self.rng.pick(&self.topic).clone() } else { self.rng.pick(self.words).clone() }
    }

    /// A name for a series, group or category: the subject's concepts first; distinct within
    /// one chart.
    fn name(&mut self) -> String {
        while let Some(c) = self.names.get(self.next_name).cloned() {
            self.next_name += 1;
            if self.used.insert(c.clone()) {
                return c;
            }
        }
        loop {
            let n = self.rng.range(1, 2);
            let s = capitalize(&(0..n).map(|_| self.word()).collect::<Vec<_>>().join(" "));
            if self.used.insert(s.clone()) {
                return s;
            }
        }
    }

    /// A measured quantity and its unit, distinct within one chart.
    fn measure(&mut self) -> (&'static str, &'static str) {
        loop {
            let m = *self.rng.pick(MEASURES);
            if self.used.insert(m.0.to_string()) {
                return m;
            }
        }
    }
}

fn lines(g: &mut Gen, stacked: bool) -> (Body, String, String, String) {
    let years = g.rng.range(6, 40) as f64;
    let start = g.rng.range(1960, 2025 - years as u64) as f64;
    let per_year = if years <= 12.0 { 12.0 } else if years <= 25.0 { 4.0 } else { 1.0 + g.rng.range(0, 1) as f64 * 3.0 };
    let n = (years * per_year) as usize + 1;
    let k = g.rng.range(2, 6) as usize;
    let base = 10f64.powi(g.rng.range(0, 5) as i32) * (1.0 + 9.0 * unif(&mut g.rng));
    let mut series: Vec<(String, Vec<f64>)> = Vec::new();
    for _ in 0..k {
        let (drift, vol) = (0.02 * gauss(&mut g.rng) / per_year, (0.01 + 0.06 * unif(&mut g.rng)) / per_year.sqrt());
        let (amp, phase) = (0.08 * unif(&mut g.rng), unif(&mut g.rng) * 6.3);
        let mut lv = (0.6 * gauss(&mut g.rng)).clamp(-1.2, 1.2);
        let jump_at = g.rng.range(0, n as u64) as usize;
        let jump = 0.3 * gauss(&mut g.rng);
        let v = (0..n)
            .map(|i| {
                lv += drift + vol * gauss(&mut g.rng) + if i == jump_at { jump } else { 0.0 };
                let season = if per_year > 1.0 { amp * (i as f64 / per_year * std::f64::consts::TAU + phase).sin() } else { 0.0 };
                base * (lv + season).exp()
            })
            .collect();
        series.push((g.name(), v));
    }
    if stacked {
        for s in 1..k {
            for i in 0..n {
                series[s].1[i] += series[s - 1].1[i];
            }
        }
    }
    let (what, unit) = g.measure();
    let adj = *g.rng.pick(ADJ);
    let kind = if stacked { "stacked series" } else { "series" };
    let caption = format!("{what}, {start:.0}–{:.0}. {adj}. {k} {kind}, n = {}.", start + years, n * k);
    (Body::Lines { start, per_year, series, stacked }, caption, "Year".into(), format!("{what} ({unit})"))
}

fn scatter(g: &mut Gen) -> (Body, String, String, String) {
    let k = g.rng.range(1, 4) as usize;
    let n = g.rng.range(300, 1500) as usize;
    let (xscale, yscale) = (10f64.powi(g.rng.range(0, 4) as i32), 10f64.powi(g.rng.range(0, 4) as i32));
    let slope = gauss(&mut g.rng);
    let mut groups = Vec::new();
    for _ in 0..k {
        let (cx, cy) = (gauss(&mut g.rng) * 2.0, gauss(&mut g.rng) * 2.0);
        let (sx, sy) = (0.4 + unif(&mut g.rng), 0.4 + unif(&mut g.rng));
        let rho = (slope.signum() * (0.2 + 0.7 * unif(&mut g.rng))).clamp(-0.95, 0.95);
        let pts: Vec<(f64, f64)> = (0..n / k)
            .map(|_| {
                let (z1, z2) = (gauss(&mut g.rng), gauss(&mut g.rng));
                ((cx + sx * z1 + 8.0) * xscale, (cy + sy * (rho * z1 + (1.0 - rho * rho).sqrt() * z2) + 8.0) * yscale)
            })
            .collect();
        groups.push((g.name(), pts));
    }
    let all: Vec<(f64, f64)> = groups.iter().flat_map(|g| g.1.iter().copied()).collect();
    let nf = all.len() as f64;
    let (mx, my) = all.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0 / nf, a.1 + p.1 / nf));
    let (sxx, sxy, syy) = all.iter().fold((0.0, 0.0, 0.0), |a, p| {
        let (dx, dy) = (p.0 - mx, p.1 - my);
        (a.0 + dx * dx, a.1 + dx * dy, a.2 + dy * dy)
    });
    let b = sxy / sxx;
    let fit = (my - b * mx, b, sxy / (sxx * syy).sqrt());
    let ((xn, xu), (yn, yu)) = (g.measure(), g.measure());
    let caption = format!("{yn} vs. {}, n = {}, {k} groups, least-squares fit.", xn.to_lowercase(), all.len());
    (Body::Scatter { groups, fit }, caption, format!("{xn} ({xu})"), format!("{yn} ({yu})"))
}

fn bars(g: &mut Gen) -> (Body, String, String, String) {
    let m = g.rng.range(4, 10) as usize;
    let k = g.rng.range(1, 3) as usize;
    let first_year = g.rng.range(1990, 2023);
    let cats: Vec<String> = (0..m).map(|_| g.name()).collect();
    let scale = 10f64.powi(g.rng.range(0, 5) as i32);
    let series: Vec<(String, Vec<f64>)> =
        (0..k).map(|s| ((first_year + s as u64).to_string(), (0..m).map(|_| scale * (0.5 + 9.5 * unif(&mut g.rng))).collect())).collect();
    let (what, unit) = g.measure();
    let by = *g.rng.pick(GROUPINGS);
    let total: f64 = series.iter().flat_map(|s| &s.1).sum();
    let years = if k > 1 { format!("{first_year}–{}", first_year + k as u64 - 1) } else { first_year.to_string() };
    let caption = format!("{what} {by}, {years}. Total {} {unit}. {}.", scaled(total, total), *g.rng.pick(ADJ));
    (Body::Bars { cats, series }, caption, capitalize(by), format!("{what} ({unit})"))
}

/// The chart for an image URL, `/images/{slug}.png`: titled with the page title the slug names
/// (`Titles::for_path`), its series/groups/categories named after what that page is about
/// (`Titles::subject`), else after words of the path and the word list. Deterministic per host,
/// path and what the site knows about the subject.
pub fn chart(words: &Words, titles: &Titles, host: &str, path: &str) -> Chart {
    let topic = path
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| w.len() >= 4 && !matches!(*w, "images" | "chart" | "charts" | "html"))
        .map(|w| w.to_ascii_lowercase())
        .collect();
    // Seeded without the extension: .png and .svg of one subject are the same chart.
    let base = match path.rfind('.') {
        Some(i) if !path[i..].contains('/') => &path[..i],
        _ => path,
    };
    let mut g = Gen { rng: Rng::new(hash(host).rotate_left(11) ^ hash(base) ^ 0x1a6e_5109), words: &words.words, topic, names: Vec::new(), next_name: 0, used: Default::default() };
    let mut names = titles.subject(path);
    for i in (1..names.len()).rev() {
        names.swap(i, g.rng.range(0, i as u64) as usize);
    }
    g.names = names;
    let noise = (g.rng.range(0, 63) as usize, g.rng.range(0, 63) as usize, 0.10 + 0.06 * unif(&mut g.rng) as f32);
    let (body, caption, x_label, y_label) = match g.rng.range(0, 9) {
        0..=3 => lines(&mut g, false),
        4..=5 => lines(&mut g, true),
        6..=7 => scatter(&mut g),
        _ => bars(&mut g),
    };
    let fig = g.rng.range(1, 24);
    let site = host.split(':').next().unwrap_or(host);
    let source = format!("Source: {site} {}; calculations by the authors.", g.rng.pick(SOURCES));
    Chart { title: titles.for_path(path), caption: format!("Figure {fig}. {caption}"), source, x_label, y_label, body, noise }
}

// ---------------------------------------------------------------------------------------------
// Drawing (plotters)

type DrawResult = Result<(), Box<dyn std::error::Error>>;

fn font(size: u32, color: &RGBColor) -> TextStyle<'static> {
    (FONT, size).into_font().color(color)
}

/// Cut `s` to at most `max` chars, with an ellipsis if cut.
fn fit(s: &str, max: usize) -> String {
    if s.chars().count() <= max { s.to_string() } else { s.chars().take(max.saturating_sub(1)).collect::<String>().trim_end().to_string() + "…" }
}

/// Up to two lines of at most `max` chars, breaking at spaces; cut with an ellipsis if longer.
fn wrap2(s: &str, max: usize) -> Vec<String> {
    let mut lines = vec![String::new()];
    for w in s.split_whitespace() {
        let cur = lines.last_mut().unwrap();
        if cur.is_empty() || cur.chars().count() + 1 + w.chars().count() <= max {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(w);
        } else if lines.len() < 2 {
            lines.push(w.to_string());
        } else {
            let cur = lines.last_mut().unwrap();
            cur.push(' ');
            cur.push_str(w);
        }
    }
    lines.iter().map(|l| fit(l, max)).collect()
}

fn legend<DB: DrawingBackend>(area: &DrawingArea<DB, Shift>, items: &[(String, RGBColor)], dots: bool) -> DrawResult
where
    DB::ErrorType: 'static,
{
    for (i, (name, c)) in items.iter().enumerate() {
        let y = 16 + i as i32 * 20;
        if dots {
            area.draw(&Circle::new((14, y + 7), 4, c.filled()))?;
        } else {
            area.draw(&PathElement::new(vec![(8, y + 7), (22, y + 7)], c.stroke_width(3)))?;
        }
        area.draw(&Text::new(fit(name, 26), (30, y), font(13, &TEXT)))?;
    }
    Ok(())
}

fn draw<DB: DrawingBackend>(c: &Chart, root: &DrawingArea<DB, Shift>) -> DrawResult
where
    DB::ErrorType: 'static,
{
    root.fill(&BG)?;
    root.draw(&Text::new(fit(&c.title, 60), (16, 10), font(24, &TEXT)))?;
    root.draw(&Text::new(fit(&c.caption, 110), (16, 42), font(13, &AXIS)))?;
    root.draw(&Text::new(c.source.clone(), (16, H as i32 - 22), font(12, &AXIS)))?;
    let body = root.margin(62, 30, 4, 8);
    let (plot, side) = body.split_horizontally(W - 200);
    let mut cb = ChartBuilder::on(&plot);
    cb.margin(10).x_label_area_size(44).y_label_area_size(70);
    let mesh_fonts = |m: &mut plotters::chart::MeshStyle<'_, '_, _, _, DB>| {
        m.bold_line_style(GRID).light_line_style(BG.mix(0.0)).axis_style(AXIS).label_style(font(12, &AXIS)).axis_desc_style(font(13, &TEXT));
    };
    let color = |i: usize| SERIES[i % SERIES.len()];
    match &c.body {
        Body::Lines { start, per_year, series, stacked } => {
            let n = series[0].1.len();
            let end = start + (n - 1) as f64 / per_year;
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for v in series.iter().flat_map(|s| &s.1) {
                (lo, hi) = (lo.min(*v), hi.max(*v));
            }
            let lo = if *stacked { 0.0 } else { lo - (hi - lo) * 0.05 };
            let hi = hi + (hi - lo) * 0.05;
            let mut cc = cb.build_cartesian_2d(*start..end, lo..hi)?;
            cc.plotting_area().fill(&PANEL)?;
            let max_abs = hi.abs().max(lo.abs());
            let yf = |v: &f64| scaled(*v, max_abs);
            let xf = |v: &f64| if (v - v.round()).abs() < 1e-6 { format!("{v:.0}") } else { String::new() };
            let mut m = cc.configure_mesh();
            mesh_fonts(&mut m);
            m.x_desc(&c.x_label).y_desc(&c.y_label).x_labels(((end - start) as usize + 1).min(10)).y_labels(7).x_label_formatter(&xf).y_label_formatter(&yf).draw()?;
            let x_at = |i: usize| start + i as f64 / per_year;
            for (s, (_, v)) in series.iter().enumerate().rev() {
                let pts = v.iter().enumerate().map(|(i, &y)| (x_at(i), y));
                if *stacked {
                    cc.draw_series(AreaSeries::new(pts, 0.0, color(s).filled()).border_style(TEXT.stroke_width(1)))?;
                } else {
                    cc.draw_series(LineSeries::new(pts, color(s).stroke_width(if n > 200 { 1 } else { 2 })))?;
                }
            }
            // The peak of the first series, labeled.
            let (pi, pv) = series[0].1.iter().copied().enumerate().fold((0, f64::NEG_INFINITY), |a, (i, v)| if v > a.1 { (i, v) } else { a });
            let right = x_at(pi) > start + (end - start) * 0.7;
            let label = Text::new(format!("Peak {}", scaled(pv, max_abs)), (if right { -8 } else { 8 }, -18), font(12, &TEXT).pos(Pos::new(if right { HPos::Right } else { HPos::Left }, VPos::Top)));
            cc.draw_series(std::iter::once(EmptyElement::at((x_at(pi), pv)) + Circle::new((0, 0), 4, TEXT.filled()) + label))?;
            let items: Vec<(String, RGBColor)> = series.iter().enumerate().map(|(s, (name, _))| (name.clone(), color(s))).collect();
            legend(&side, &items, false)?;
        }
        Body::Scatter { groups, fit: (a, b, r) } => {
            let all = groups.iter().flat_map(|g| g.1.iter());
            let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for &(x, y) in all {
                (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
            }
            let (px, py) = ((x1 - x0) * 0.04, (y1 - y0) * 0.04);
            let (x0, x1, y0, y1) = (x0 - px, x1 + px, y0 - py, y1 + py);
            let mut cc = cb.build_cartesian_2d(x0..x1, y0..y1)?;
            cc.plotting_area().fill(&PANEL)?;
            let (mx, my) = (x0.abs().max(x1.abs()), y0.abs().max(y1.abs()));
            let (xf, yf) = (|v: &f64| scaled(*v, mx), |v: &f64| scaled(*v, my));
            let mut m = cc.configure_mesh();
            mesh_fonts(&mut m);
            m.x_desc(&c.x_label).y_desc(&c.y_label).x_labels(8).y_labels(7).x_label_formatter(&xf).y_label_formatter(&yf).draw()?;
            for (k, (_, pts)) in groups.iter().enumerate() {
                cc.draw_series(pts.iter().map(|&p| Circle::new(p, 2, color(k).mix(0.85).filled())))?;
            }
            cc.draw_series(LineSeries::new([(x0, a + b * x0), (x1, a + b * x1)], TEXT.stroke_width(2)))?;
            let sign = if *a < 0.0 { "−" } else { "+" };
            let eq = format!("r = {r:.2}    y = {}x {sign} {}", scaled(*b, b.abs() * 10.0), scaled(a.abs(), my));
            cc.draw_series(std::iter::once(EmptyElement::at((x0, y1)) + Text::new(eq, (10, 8), font(13, &TEXT))))?;
            let items: Vec<(String, RGBColor)> = groups.iter().enumerate().map(|(k, (name, p))| (format!("{name} (n={})", p.len()), color(k))).collect();
            legend(&side, &items, true)?;
        }
        Body::Bars { cats, series } => {
            let (m, k) = (cats.len(), series.len());
            let hi = series.iter().flat_map(|s| &s.1).copied().fold(0.0, f64::max) * 1.1;
            let mut cc = cb.build_cartesian_2d(0f64..m as f64, 0f64..hi)?;
            cc.plotting_area().fill(&PANEL)?;
            let yf = |v: &f64| scaled(*v, hi);
            let mut m_ = cc.configure_mesh();
            mesh_fonts(&mut m_);
            m_.disable_x_mesh().x_labels(0).x_desc(&c.x_label).y_desc(&c.y_label).y_labels(7).y_label_formatter(&yf).draw()?;
            let bw = 0.8 / k as f64;
            for (s, (_, v)) in series.iter().enumerate() {
                cc.draw_series(v.iter().enumerate().map(|(i, &y)| {
                    let x = i as f64 + 0.1 + bw * s as f64;
                    Rectangle::new([(x, 0.0), (x + bw * 0.92, y)], color(s).filled())
                }))?;
                if k == 1 {
                    cc.draw_series(v.iter().enumerate().map(|(i, &y)| {
                        EmptyElement::at((i as f64 + 0.5, y)) + Text::new(scaled(y, hi), (0, -16), font(11, &AXIS).pos(Pos::new(HPos::Center, VPos::Top)))
                    }))?;
                }
            }
            // Category names under the bars: on two lines if needed, cut to the slot width.
            let slot_px = cc.backend_coord(&(1.0, 0.0)).0 - cc.backend_coord(&(0.0, 0.0)).0;
            let max_chars = ((slot_px as f32 / 6.0) as usize).max(3);
            for (i, name) in cats.iter().enumerate() {
                let (x, y) = cc.backend_coord(&(i as f64 + 0.5, 0.0));
                for (l, line) in wrap2(name, max_chars).iter().enumerate() {
                    root.draw(&Text::new(line.clone(), (x, y + 6 + 14 * l as i32), font(12, &AXIS).pos(Pos::new(HPos::Center, VPos::Top))))?;
                }
            }
            let items: Vec<(String, RGBColor)> = series.iter().enumerate().map(|(s, (name, _))| (name.clone(), color(s))).collect();
            legend(&side, &items, false)?;
        }
    }
    Ok(())
}

fn encode_png(w: u32, h: u32, color: png::ColorType, palette: Option<Vec<u8>>, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut e = png::Encoder::new(&mut out, w, h);
    e.set_color(color);
    e.set_depth(png::BitDepth::Eight);
    if let Some(p) = palette {
        e.set_palette(p);
    }
    e.set_compression(png::Compression::Balanced);
    let mut wr = e.write_header().expect("png header");
    wr.write_image_data(data).expect("png data");
    wr.finish().expect("png finish");
    out
}

/// RGB pixels -> (palette, indices): the `max` most frequent colors; every other color (rare
/// antialiasing shades) maps to its nearest palette entry.
fn quantize(rgb: &[u8], max: usize) -> (Vec<[u8; 3]>, Vec<u8>) {
    use std::collections::HashMap;
    // Runs of one color are common (background, panel, bars): count them as runs.
    let mut counts: HashMap<[u8; 3], u32> = HashMap::new();
    let (mut run, mut len) = ([rgb[0], rgb[1], rgb[2]], 0u32);
    for p in rgb.chunks_exact(3) {
        if p == run {
            len += 1;
        } else {
            *counts.entry(run).or_default() += len;
            (run, len) = ([p[0], p[1], p[2]], 1);
        }
    }
    *counts.entry(run).or_default() += len;
    let mut by_count: Vec<([u8; 3], u32)> = counts.into_iter().collect();
    by_count.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let pal: Vec<[u8; 3]> = by_count.iter().take(max).map(|e| e.0).collect();
    let mut index: HashMap<[u8; 3], u8> = pal.iter().enumerate().map(|(i, c)| (*c, i as u8)).collect();
    let mut idx = Vec::with_capacity(rgb.len() / 3);
    let (mut last, mut last_i) = ([0u8; 3], None);
    for p in rgb.chunks_exact(3) {
        let c = [p[0], p[1], p[2]];
        if last_i.is_none() || c != last {
            last = c;
            last_i = Some(*index.entry(c).or_insert_with(|| {
                let d = |q: &[u8; 3]| (0..3).map(|k| (q[k] as i32 - c[k] as i32).pow(2)).sum::<i32>();
                (0..pal.len()).min_by_key(|&i| d(&pal[i])).unwrap() as u8
            }));
        }
        idx.push(last_i.unwrap());
    }
    (pal, idx)
}

/// `c` over `base` at NOISE_ALPHA.
fn dotted(base: RGBColor) -> [u8; 3] {
    let a = NOISE_ALPHA as u32;
    let mix = |b: u8, n: u8| ((b as u32 * (255 - a) + n as u32 * a + 127) / 255) as u8;
    [mix(base.0, NOISE_RGB[0]), mix(base.1, NOISE_RGB[1]), mix(base.2, NOISE_RGB[2])]
}

/// PNG: drawn in RGB, reduced to an 8-bit palette (254 most frequent colors), then blue noise
/// added in palette space (2 more entries: background and panel under a dot), zlib "Balanced".
/// Measured (`size_probe`, 20 charts, end to end): 34 KB in 9.8 ms (18 KB, 4.6 ms without noise);
/// RGB with noise was 458 KB with "Fast" or 67 KB with "Balanced" (step 12).
pub fn render_png(c: &Chart) -> Vec<u8> {
    fonts();
    let (w, h) = (W as usize, H as usize);
    let mut buf = vec![0u8; w * h * 3];
    {
        let root = Px(BitMapBackend::with_buffer(&mut buf, (W, H))).into_drawing_area();
        draw(c, &root).expect("draw chart");
        root.present().expect("present");
    }
    let (mut pal, mut idx) = quantize(&buf, 254);
    let find = |col: RGBColor| pal.iter().position(|p| *p == [col.0, col.1, col.2]);
    let (bg, panel) = (find(BG), find(PANEL));
    let (bg_dot, panel_dot) = (pal.len() as u8, pal.len() as u8 + 1);
    pal.push(dotted(BG));
    pal.push(dotted(PANEL));
    let (ox, oy, density) = c.noise;
    let (bn, t) = (blue_noise(), (density * (BN * BN) as f32) as u16);
    for y in 0..h {
        let row = &bn[(y + oy) % BN * BN..][..BN];
        for x in 0..w {
            if row[(x + ox) % BN] < t {
                let p = &mut idx[y * w + x];
                if Some(*p as usize) == bg {
                    *p = bg_dot;
                } else if Some(*p as usize) == panel {
                    *p = panel_dot;
                }
            }
        }
    }
    encode_png(W, H, png::ColorType::Indexed, Some(pal.concat()), &idx)
}

pub fn render_svg(c: &Chart) -> String {
    fonts();
    let mut s = String::new();
    {
        let root = SVGBackend::with_string(&mut s, (W, H)).into_drawing_area();
        draw(c, &root).expect("draw chart");
        root.present().expect("present");
    }
    // Blue noise: a pattern of the tile, laid over the background and panel rectangles.
    let (ox, oy, density) = c.noise;
    let defs = format!(
        "<defs><pattern id=\"bn\" patternUnits=\"userSpaceOnUse\" width=\"{BN}\" height=\"{BN}\" patternTransform=\"translate(-{ox} -{oy})\"><image width=\"{BN}\" height=\"{BN}\" style=\"image-rendering:pixelated\" href=\"data:image/png;base64,{}\"/></pattern></defs>\n",
        base64(&noise_tile_png(density))
    );
    let mut out = String::with_capacity(s.len() + defs.len() + 512);
    let fills = [format!("fill=\"#{:02X}{:02X}{:02X}\"", BG.0, BG.1, BG.2), format!("fill=\"#{:02X}{:02X}{:02X}\"", PANEL.0, PANEL.1, PANEL.2)];
    for (i, line) in s.lines().enumerate() {
        out.push_str(line);
        out.push('\n');
        if i == 0 {
            out.push_str(&defs);
        }
        if line.starts_with("<rect") && fills.iter().any(|f| line.contains(f.as_str())) {
            for f in &fills {
                if line.contains(f.as_str()) {
                    out.push_str(&line.replace(f.as_str(), "fill=\"url(#bn)\""));
                    out.push('\n');
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Blue noise

const BN: usize = 64;

/// Rank (0..4096) of each pixel of a 64x64 toroidal blue-noise tile: thresholding at k dots
/// k pixels, spread evenly with no low-frequency clumps. Void-and-cluster (Ulichney 1993),
/// simplified: the second half is also filled by "insert into the largest void". Measured
/// (`bn_probe`): no touching dots up to 1/8 density (white noise: 248 touching pairs at 1/8);
/// at 1/4, 447 vs 1047, so charts use 10-16%.
fn blue_noise() -> &'static [u16] {
    static TILE: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    TILE.get_or_init(|| {
        const R: i32 = 7;
        let sigma2 = 2.0 * 1.5f32 * 1.5;
        let kernel: Vec<f32> = (-R..=R).flat_map(|dy| (-R..=R).map(move |dx| (-((dx * dx + dy * dy) as f32) / sigma2).exp())).collect();
        let n = BN * BN;
        let splat = |energy: &mut [f32], p: usize, sign: f32| {
            let (px, py) = ((p % BN) as i32, (p / BN) as i32);
            for dy in -R..=R {
                for dx in -R..=R {
                    let q = ((py + dy).rem_euclid(BN as i32) as usize) * BN + (px + dx).rem_euclid(BN as i32) as usize;
                    energy[q] += sign * kernel[((dy + R) * (2 * R + 1) + dx + R) as usize];
                }
            }
        };
        let extreme = |energy: &[f32], on: &[bool], want: bool, max: bool| -> usize {
            let mut best = (usize::MAX, if max { f32::NEG_INFINITY } else { f32::INFINITY });
            for i in 0..n {
                if on[i] == want && (if max { energy[i] > best.1 } else { energy[i] < best.1 }) {
                    best = (i, energy[i]);
                }
            }
            best.0
        };
        // Initial pattern: 10% random dots, relaxed until the tightest cluster is the largest void.
        let mut rng = Rng::new(0xb1_0e5e);
        let (mut on, mut energy) = (vec![false; n], vec![0.0f32; n]);
        let mut count = 0;
        while count < n / 10 {
            let p = rng.next() as usize % n;
            if !on[p] {
                on[p] = true;
                splat(&mut energy, p, 1.0);
                count += 1;
            }
        }
        for _ in 0..n {
            let c = extreme(&energy, &on, true, true);
            on[c] = false;
            splat(&mut energy, c, -1.0);
            let v = extreme(&energy, &on, false, false);
            on[v] = true;
            splat(&mut energy, v, 1.0);
            if v == c {
                break;
            }
        }
        let mut rank = vec![0u16; n];
        // Ranks below the initial count: remove tightest clusters one by one.
        let (mut on1, mut e1, mut k) = (on.clone(), energy.clone(), count);
        while k > 0 {
            let c = extreme(&e1, &on1, true, true);
            on1[c] = false;
            splat(&mut e1, c, -1.0);
            k -= 1;
            rank[c] = k as u16;
        }
        // Ranks from the initial count up: fill the largest void one by one.
        let mut k = count;
        while k < n {
            let v = extreme(&energy, &on, false, false);
            on[v] = true;
            splat(&mut energy, v, 1.0);
            rank[v] = k as u16;
            k += 1;
        }
        rank
    })
}

/// The tile as a PNG: transparent, with NOISE_RGB dots at NOISE_ALPHA where rank < density.
fn noise_tile_png(density: f32) -> Vec<u8> {
    let t = (density * (BN * BN) as f32) as u16;
    let px: Vec<u8> = blue_noise().iter().map(|&r| (r < t) as u8).collect();
    let mut out = Vec::new();
    let mut e = png::Encoder::new(&mut out, BN as u32, BN as u32);
    e.set_color(png::ColorType::Indexed);
    e.set_depth(png::BitDepth::Eight);
    e.set_palette([[0, 0, 0], NOISE_RGB].concat());
    e.set_trns(vec![0, NOISE_ALPHA]);
    let mut wr = e.write_header().expect("png header");
    wr.write_image_data(&px).expect("png data");
    wr.finish().expect("png finish");
    out
}

fn base64(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::with_capacity(b.len().div_ceil(3) * 4);
    for ch in b.chunks(3) {
        let v = (ch[0] as u32) << 16 | (*ch.get(1).unwrap_or(&0) as u32) << 8 | *ch.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            o.push(if i <= ch.len() { A[(v >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    o
}

// ---------------------------------------------------------------------------------------------
// Logo and favicon

/// The site logo, `n`×`n` RGBA: a square and a circle that overlap, 4×4 supersampled.
pub fn logo_rgba(n: u32) -> Vec<u8> {
    const SQ: [f32; 3] = [31.0, 95.0, 168.0];
    const CI: [f32; 3] = [44.0, 170.0, 160.0];
    const BOTH: [f32; 3] = [20.0, 60.0, 105.0];
    let mut out = Vec::with_capacity((n * n * 4) as usize);
    for py in 0..n {
        for px in 0..n {
            let (mut acc, mut cov) = ([0.0f32; 3], 0.0f32);
            for sy in 0..4 {
                for sx in 0..4 {
                    let x = (px as f32 + (sx as f32 + 0.5) / 4.0) / n as f32;
                    let y = (py as f32 + (sy as f32 + 0.5) / 4.0) / n as f32;
                    let sq = (0.06..0.62).contains(&x) && (0.34..0.90).contains(&y);
                    let ci = (x - 0.62).powi(2) + (y - 0.38).powi(2) <= 0.30f32.powi(2);
                    let col = match (sq, ci) {
                        (true, true) => BOTH,
                        (true, false) => SQ,
                        (false, true) => CI,
                        _ => continue,
                    };
                    for k in 0..3 {
                        acc[k] += col[k];
                    }
                    cov += 1.0;
                }
            }
            if cov == 0.0 {
                out.extend([0, 0, 0, 0]);
            } else {
                out.extend([(acc[0] / cov) as u8, (acc[1] / cov) as u8, (acc[2] / cov) as u8, (cov / 16.0 * 255.0).round() as u8]);
            }
        }
    }
    out
}

pub fn logo_png(n: u32) -> Vec<u8> {
    encode_png(n, n, png::ColorType::Rgba, None, &logo_rgba(n))
}

/// `favicon.ico`: the logo at 16, 32 and 48 px, as PNG images inside an ICO container.
pub fn favicon_ico() -> Vec<u8> {
    let sizes = [16u32, 32, 48];
    let pngs: Vec<Vec<u8>> = sizes.iter().map(|&n| logo_png(n)).collect();
    let mut o = Vec::new();
    o.extend(0u16.to_le_bytes());
    o.extend(1u16.to_le_bytes()); // icon
    o.extend((sizes.len() as u16).to_le_bytes());
    let mut offset = 6 + 16 * sizes.len() as u32;
    for (&n, p) in sizes.iter().zip(&pngs) {
        o.extend([n as u8, n as u8, 0, 0]);
        o.extend(1u16.to_le_bytes()); // planes
        o.extend(32u16.to_le_bytes()); // bits per pixel
        o.extend((p.len() as u32).to_le_bytes());
        o.extend(offset.to_le_bytes());
        offset += p.len() as u32;
    }
    for p in &pngs {
        o.extend(p);
    }
    o
}


#[cfg(test)]
mod tests {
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
}

#[cfg(test)]
mod bn_probe {
    use super::*;
    #[test]
    #[ignore]
    fn bn_stats() {
        let bn = blue_noise();
        let mut rng = Rng::new(5);
        let white: Vec<u16> = { let mut v: Vec<u16> = (0..4096).collect(); for i in (1..4096).rev() { v.swap(i, rng.next() as usize % (i + 1)); } v };
        for (name, t) in [("blue", bn.to_vec()), ("white", white)] {
            for dens in [256u16, 512, 1024, 2048] {
                let on: Vec<usize> = (0..4096).filter(|&i| t[i] < dens).collect();
                let mut touch = 0;
                let mut mind = Vec::new();
                for &a in &on {
                    let mut m = usize::MAX;
                    for &b in &on {
                        if a == b { continue; }
                        let (dx, dy) = ((a % 64).abs_diff(b % 64), (a / 64).abs_diff(b / 64));
                        let (dx, dy) = (dx.min(64 - dx), dy.min(64 - dy));
                        let d = dx * dx + dy * dy;
                        m = m.min(d);
                        if d <= 2 { touch += 1; }
                    }
                    mind.push(m);
                }
                let mut blocks: Vec<usize> = (0..64).map(|b| on.iter().filter(|&&i| i % 64 / 8 == b % 8 && i / 64 / 8 == b / 8).count()).collect();
                blocks.sort();
                let mean_min = mind.iter().map(|&m| (m as f64).sqrt()).sum::<f64>() / mind.len() as f64;
                println!("{name} dens {dens}: touching pairs {}, mean NN dist {mean_min:.2}, 8x8 block counts min {} max {}", touch / 2, blocks[0], blocks[63]);
            }
        }
    }
}

#[cfg(test)]
mod size_probe {
    use super::*;

    /// render_png end to end over 20 charts: mean bytes and time, with and without noise.
    #[test]
    #[ignore]
    fn png_sizes() {
        let (words, titles) = (Words::builtin(), Titles::new(10));
        render_png(&chart(&words, &titles, "h", "/warmup.png"));
        for noise in [false, true] {
            let (mut bytes, mut secs) = (0usize, 0.0);
            for i in 0..20 {
                let mut c = chart(&words, &titles, "h", &format!("/images/probe-{i}.png"));
                if !noise {
                    c.noise.2 = 0.0;
                }
                let t0 = std::time::Instant::now();
                bytes += render_png(&c).len();
                secs += t0.elapsed().as_secs_f64();
            }
            println!("noise {noise}: mean {} KB, {:.1} ms per PNG", bytes / 20 / 1000, secs / 20.0 * 1e3);
        }
    }
}

#[cfg(test)]
mod font_probe {
    use super::*;

    #[test]
    #[ignore]
    fn text_sample() {
        fonts();
        let mut buf = vec![255u8; 400 * 60 * 3];
        {
            let root = Px(BitMapBackend::with_buffer(&mut buf, (400, 60))).into_drawing_area();
            root.draw(&Text::new("Fig 16. 2013, 1.1 x.y", (4, 4), font(36, &TEXT))).unwrap();
            root.draw(&Text::new("Figure 16. Visitors by site, 2013–2014. Total 725K.", (4, 44), font(12, &TEXT))).unwrap();
            root.present().unwrap();
        }
        std::fs::write(std::env::var("OUT").unwrap(), encode_png(400, 60, png::ColorType::Rgb, None, &buf)).unwrap();
    }
}
