//! HTML slop: the server frames the page; the model writes the prose; a streaming "link
//! weaver" turns words of that prose into links to more slop (HTML pages and JSON files), and
//! the server closes the page with link lists. A page is made from its request alone (path,
//! host, referer) and the model: nothing from earlier pages is kept or used.

use crate::jsonslop::{Rng, hash};
use crate::titles::{SECTIONS, cast_about, cast_pick, chart_url, for_path, html_url, json_url, mentions, page_title, unslug};
use crate::slop::{Item, Kind, Params, Pause, Req, Slop, Stats};
use web_time::Instant; // std::time::Instant panics in the browser

/// Words too bland to link or to build URLs from.
const BLAND: &[&str] = &[
    "about", "after", "again", "along", "also", "among", "because", "before", "being", "below", "between", "could",
    "every", "first", "found", "great", "their", "there", "these", "thing", "things", "those", "three", "through",
    "under", "until", "using", "where", "which", "while", "whether", "without", "would", "other", "often", "should",
    "since", "still", "within", "page", "pages", "website", "provides", "include", "includes", "including",
];

fn linkable(w: &str) -> bool {
    w.len() >= 5 && !BLAND.contains(&w.to_ascii_lowercase().as_str())
}

/// Escape text for HTML content and attribute values.
pub fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => o.push_str("&quot;"),
            c => escape(c, &mut o),
        }
    }
    o
}

/// Streaming link weaver over HTML (the rendered article): wraps some words outside tags and
/// existing links in links to related pages and JSON.
pub struct LinkWeaver {
    rng: Rng,
    /// Titles of pages related to this one (written by the model for this page).
    pub related: Vec<String>,
    /// Short names of things this page mentions (written by the model for this page): the
    /// Wikipedia-style links that move between topics.
    pub concepts: Vec<String>,
    /// This page's title.
    title: String,
    /// The title of the page this one was reached from (the referer, after the topic gate):
    /// some list links lead back to it.
    pub context: Option<String>,
    rate: f64,
    json_share: f64,
    in_tag: bool,
    tag: String,
    in_anchor: bool,
    /// Inside <title>, <style>, <script>, <h1>: never link.
    in_skip: bool,
    word: String,
    /// Whether the next word starts a sentence or block (then a capital says nothing).
    sentence_start: bool,
    /// Share of eligible word links that go to the word's concept page (see `concept`).
    pub concept_share: f64,
    pub links: usize,
    pub concept_links: usize,
}

/// The page a capitalized word mid-sentence (a proper noun, "Rome") can link to, titled by the
/// word itself. (Noun-like suffixes, "-tion", "-ment", were tried too and dropped: they made
/// pages like "Engagement" and "Fluctuations", which led walks into abstractions; step 11.)
pub fn concept(w: &str, sentence_start: bool) -> Option<String> {
    let mut cs = w.chars();
    let first = cs.next()?;
    let proper = !sentence_start && first.is_ascii_uppercase() && cs.all(|c| c.is_ascii_lowercase()) && w.len() >= 4;
    proper.then(|| w.to_string())
}

impl LinkWeaver {
    pub fn new(host: &str, path: &str, rate: f64) -> Self {
        LinkWeaver {
            rng: Rng::new(hash(host).rotate_left(7) ^ hash(path)),
            related: Vec::new(),
            concepts: Vec::new(),
            title: page_title(host, path),
            context: None,
            rate,
            json_share: 0.25,
            in_tag: false,
            tag: String::new(),
            in_anchor: false,
            in_skip: false,
            word: String::new(),
            sentence_start: true,
            concept_share: 0.4,
            links: 0,
            concept_links: 0,
        }
    }

    /// A link-list target: a related title (60%), a concept of this page (30%), the referring
    /// page (3%), or a title of the rotating cast (7%; `titles::cast`), falling back to the
    /// cast when a source is empty.
    pub fn topical(&mut self) -> String {
        let r = self.rng.range(0, 99);
        if r < 60 && !self.related.is_empty() {
            return self.rng.pick(&self.related).clone();
        }
        if r < 90 && !self.concepts.is_empty() {
            return self.rng.pick(&self.concepts).clone();
        }
        if let Some(t) = self.context.as_ref().filter(|_| (90..93).contains(&r)) {
            return t.clone();
        }
        cast_pick(&mut self.rng).to_string()
    }

    /// Link target for the word `w`: (url, title of the target page). Prefers a concept of this
    /// page that contains the word, then a related title, then a title of the cast that does.
    pub fn url_for(&mut self, w: &str, json: bool) -> (String, String) {
        let mut hits: Vec<&String> = self.concepts.iter().filter(|t| mentions(t, w)).collect();
        if hits.is_empty() {
            hits = self.related.iter().filter(|t| mentions(t, w)).collect();
        }
        let t = if !hits.is_empty() {
            hits[self.rng.below(hits.len())].clone()
        } else if let Some(t) = cast_about(w, &mut self.rng) {
            t.to_string()
        } else {
            self.topical()
        };
        (if json { json_url(&t) } else { html_url(&t) }, t)
    }

    fn flush_word(&mut self, out: &mut String) {
        if self.word.is_empty() {
            return;
        }
        let w = std::mem::take(&mut self.word);
        let start = std::mem::replace(&mut self.sentence_start, false);
        let ok = linkable(&w);
        if !self.in_anchor && !self.in_skip && ok && self.rng.chance(self.rate) {
            let json = self.rng.chance(self.json_share);
            let (url, t) = match concept(&w, start).filter(|_| !json && self.rng.chance(self.concept_share)) {
                Some(c) => {
                    self.concept_links += 1;
                    (html_url(&c), c)
                }
                None => self.url_for(&w, json),
            };
            out.push_str(&format!("<a href=\"{url}\"{}>{w}</a>", tip(&url, &esc(&t))));
            self.links += 1;
        } else {
            out.push_str(&w);
        }
    }

    fn end_tag(&mut self) {
        let t = self.tag.trim().to_ascii_lowercase();
        let name: String = t.trim_start_matches('/').chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
        let closing = t.starts_with('/');
        match name.as_str() {
            "a" => self.in_anchor = !closing,
            "p" | "li" | "h2" | "h3" | "ul" | "ol" | "pre" | "code" | "br" | "div" => self.sentence_start = true,
            "title" | "style" | "script" | "h1" => self.in_skip = !closing,
            _ => {}
        }
    }

    /// Transform the next piece of model output.
    pub fn push(&mut self, piece: &str) -> String {
        let mut out = String::new();
        for c in piece.chars() {
            if self.in_tag {
                // Tags are buffered until '>' so a tag split across pieces is still recognized.
                if c == '>' {
                    self.in_tag = false;
                    self.end_tag();
                    out.push('<');
                    out.push_str(&self.tag);
                    out.push('>');
                } else {
                    self.tag.push(c);
                }
            } else if c.is_ascii_alphabetic() {
                self.word.push(c);
            } else {
                self.flush_word(&mut out);
                if c == '<' {
                    self.in_tag = true;
                    self.tag.clear();
                } else {
                    if matches!(c, '.' | '!' | '?' | ':') {
                        self.sentence_start = true;
                    }
                    out.push(c);
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// v3: the model writes Markdown; code renders it into a page frame and glues on more text.

fn escape(c: char, out: &mut String) {
    match c {
        '&' => out.push_str("&amp;"),
        '<' => out.push_str("&lt;"),
        '>' => out.push_str("&gt;"),
        _ => out.push(c),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Block {
    None,
    Para,
    List(bool), // ordered?
    Pre,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Line {
    /// Collecting the first characters of a line to decide what it is.
    Start,
    Text,
    Heading(u8),
    Item,
    PreLine,
    /// Skip the rest of the line (e.g. a repeated title).
    Skip,
}

/// Streaming Markdown → HTML for the subset chat models write: `#`/`##`/`###` headings,
/// paragraphs, `-`/`*`/`1.` list items, ``` fences, **bold**. All text is HTML-escaped.
pub struct MdRenderer {
    block: Block,
    line: Line,
    start: String,
    star: bool,
    bold: bool,
    seen_block: bool,
    /// Inside a heading, still skipping leading '#'s and spaces (v3 pages had
    /// `<h2>## X</h2>`, so the model sometimes repeats the marker).
    head_lead: bool,
    head_text: String,
    pub headings: Vec<String>,
}

impl Default for MdRenderer {
    fn default() -> Self {
        MdRenderer {
            block: Block::None,
            line: Line::Start,
            start: String::new(),
            star: false,
            bold: false,
            seen_block: false,
            head_lead: false,
            head_text: String::new(),
            headings: Vec::new(),
        }
    }
}

impl MdRenderer {
    fn close_block(&mut self, out: &mut String) {
        match self.block {
            Block::Para => out.push_str("</p>\n"),
            Block::List(false) => out.push_str("</ul>\n"),
            Block::List(true) => out.push_str("</ol>\n"),
            Block::Pre => out.push_str("</code></pre>\n"),
            Block::None => {}
        }
        self.block = Block::None;
    }

    fn open(&mut self, b: Block, out: &mut String) {
        if self.block != b {
            self.close_block(out);
            match b {
                Block::Para => out.push_str("<p>"),
                Block::List(false) => out.push_str("<ul>\n"),
                Block::List(true) => out.push_str("<ol>\n"),
                Block::Pre => out.push_str("<pre><code>"),
                Block::None => {}
            }
            self.block = b;
        } else if b == Block::Para {
            out.push(' '); // a soft line break inside a paragraph
        }
    }

    /// Decide what the line is once its start is known; returns false if more chars are needed.
    fn decide(&mut self, out: &mut String, at_eol: bool) -> bool {
        let s = self.start.trim_start().to_string();
        if !at_eol && s.len() < 4 && !s.is_empty() && s.chars().all(|c| matches!(c, '#' | '-' | '*' | '`' | '0'..='9' | '.' | ' ')) {
            return false;
        }
        if s.is_empty() && !at_eol {
            return false;
        }
        let first_block = !self.seen_block;
        self.seen_block = true;
        let mut rest = String::new();
        if self.block == Block::Pre {
            if s.starts_with("```") {
                self.close_block(out);
                self.line = Line::Skip;
            } else {
                self.line = Line::PreLine;
                rest = self.start.clone();
            }
        } else if s.starts_with("```") {
            self.open(Block::Pre, out);
            self.line = Line::Skip;
        } else if let Some(h) = s.strip_prefix('#') {
            let level = 1 + h.chars().take_while(|&c| c == '#').count() as u8;
            if first_block && level == 1 {
                self.line = Line::Skip; // the frame already has the <h1>
            } else {
                self.close_block(out);
                let tag = if level <= 2 { 2 } else { 3 };
                out.push_str(&format!("<h{tag}>"));
                self.line = Line::Heading(tag);
                self.head_lead = true;
                self.head_text.clear();
                rest = h.trim_start_matches('#').trim_start().to_string();
            }
        } else if let Some(r) = s.strip_prefix("- ").or_else(|| s.strip_prefix("* ")).or_else(|| s.strip_prefix("• ")) {
            self.open(Block::List(false), out);
            out.push_str("<li>");
            self.line = Line::Item;
            rest = r.to_string();
        } else if let Some((num, r)) = s.split_once(". ").filter(|(n, _)| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())) {
            let _ = num;
            self.open(Block::List(true), out);
            out.push_str("<li>");
            self.line = Line::Item;
            rest = r.to_string();
        } else if s.is_empty() {
            self.close_block(out);
            self.line = Line::Skip;
        } else {
            self.open(Block::Para, out);
            self.line = Line::Text;
            rest = s;
        }
        self.start.clear();
        for c in rest.chars() {
            self.inline(c, out);
        }
        true
    }

    fn inline(&mut self, c: char, out: &mut String) {
        if self.line == Line::Skip {
            return;
        }
        if self.line == Line::PreLine {
            escape(c, out);
            return;
        }
        if let Line::Heading(_) = self.line {
            if self.head_lead && (c == '#' || c == ' ') {
                return;
            }
            self.head_lead = false;
            self.head_text.push(c);
        }
        if c == '*' {
            if self.star {
                self.star = false;
                self.bold = !self.bold;
                out.push_str(if self.bold { "<strong>" } else { "</strong>" });
            } else {
                self.star = true;
            }
            return;
        }
        if self.star {
            self.star = false; // a lone '*' (emphasis): drop it
        }
        escape(c, out);
    }

    fn end_line(&mut self, out: &mut String) {
        if self.line == Line::Start {
            self.decide(out, true);
        }
        if self.bold {
            out.push_str("</strong>");
            self.bold = false;
        }
        self.star = false;
        match self.line {
            Line::Heading(t) => {
                out.push_str(&format!("</h{t}>\n"));
                self.headings.push(std::mem::take(&mut self.head_text));
            }
            Line::Item => out.push_str("</li>\n"),
            Line::PreLine => out.push('\n'),
            _ => {}
        }
        self.line = Line::Start;
    }

    pub fn push(&mut self, text: &str) -> String {
        let mut out = String::new();
        for c in text.chars() {
            if c == '\n' {
                self.end_line(&mut out);
                continue;
            }
            if self.line == Line::Start {
                self.start.push(c);
                self.decide(&mut out, false);
            } else {
                self.inline(c, &mut out);
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        if self.line != Line::Start || !self.start.is_empty() {
            self.end_line(&mut out);
        }
        self.close_block(&mut out);
        out
    }
}

/// The stylesheet every page links: Bootstrap 5.3.9's `bootstrap.min.css`, stock and unmodified
/// (`assets/bootstrap/`, MIT; sha256 9caac977…719d, the npm/jsDelivr file). The name carries the
/// file's FNV-1a hash, so a cache can never serve an old one under it (checked by a test). The
/// server answers this path itself (`src/bin/server.rs`); `web/site.mjs` copies the file there.
pub const STYLESHEET: &str = "/_app/css/bootstrap-5.3.9.b2669060c73dc5c8.min.css";

/// `n` distinct link targets for a list: (url, title). JSON targets when `json`.
fn link_list(weaver: &mut LinkWeaver, n: usize, json: bool) -> Vec<(String, String)> {
    let mut used = std::collections::HashSet::new();
    let mut v = Vec::new();
    for _ in 0..n {
        let mut t = weaver.topical();
        for _ in 0..6 {
            if !used.contains(&t) {
                break;
            }
            t = weaver.topical();
        }
        if !used.insert(t.clone()) {
            continue; // not enough distinct titles: a shorter list
        }
        let url = if json { json_url(&t) } else { html_url(&t) };
        v.push((url, esc(&t)));
        weaver.links += 1;
    }
    v
}

/// A link's tooltip, as a ` title="…"` attribute: what kind of page the link leads to (from
/// its URL) and that page's title. `label` is already HTML-escaped. Every link on a page has
/// one (accessibility; the user asked for tooltips on all links).
pub fn tip(url: &str, label: &str) -> String {
    let kind = if url == "/" {
        return " title=\"Home page\"".to_string();
    } else if url.ends_with('/') {
        "Section"
    } else if url.ends_with(".json") {
        "Dataset (JSON)"
    } else if [".png", ".svg"].iter().any(|e| url.ends_with(e)) {
        "Chart"
    } else {
        "Article"
    };
    format!(" title=\"{kind}: {label}\"")
}

/// A small "JSON" label after a dataset link.
const JSON_BADGE: &str = "<span class=\"badge rounded-pill text-bg-success\">JSON</span>";

/// Everything before the article text: head, navbar, breadcrumbs, the article card and its
/// <h1>. The markup uses only Bootstrap's stock classes (no CSS of our own); the navbar needs no
/// JavaScript (its links scroll sideways on narrow screens instead of collapsing behind a
/// toggler).
pub fn frame_head(weaver: &mut LinkWeaver, host: &str, path: &str, title: &str) -> String {
    let t = esc(title);
    // The logo is `loading="lazy"` like the figures: in the browser build, web/static/shell.js
    // swaps in the wasm-drawn image before a lazy image is fetched (an eager one would ask the
    // static host, which has no such file).
    let mut out = format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{t} | {host}</title>\n<link rel=\"stylesheet\" href=\"{STYLESHEET}\">\n{LAYOUT_CSS}\n</head>\n<body class=\"bg-body-tertiary\">\n\
<header class=\"navbar navbar-expand bg-dark shadow-sm\" data-bs-theme=\"dark\">\n<div class=\"container-xl flex-wrap\">\n\
<a class=\"navbar-brand fw-semibold d-flex align-items-center gap-2\" href=\"/\" title=\"Home page\"><img src=\"/apple-touch-icon.png\" alt=\"\" width=\"32\" height=\"32\" loading=\"lazy\" class=\"rounded\">{host}</a>\n\
<nav class=\"col-12 col-lg-auto overflow-x-auto\" aria-label=\"Site\"><ul class=\"navbar-nav text-nowrap\">\n"
    );
    // Site-wide navigation, sent before this page's own titles exist: the site's sections.
    for sec in SECTIONS.iter().take(7) {
        let (url, label) = (format!("/{sec}/"), unslug(sec));
        out.push_str(&format!("<li class=\"nav-item\"><a class=\"nav-link\" href=\"{url}\"{}>{label}</a></li>\n", tip(&url, &label)));
        weaver.links += 1;
    }
    out.push_str(
        "</ul></nav>\n</div>\n</header>\n<main class=\"container-xl py-4\">\n<nav aria-label=\"breadcrumb\"><ol class=\"breadcrumb\">\n<li class=\"breadcrumb-item\"><a href=\"/\" title=\"Home page\">Home</a></li>\n",
    );
    let segs: Vec<&str> = path.split('?').next().unwrap_or("").split('/').filter(|s| !s.is_empty()).collect();
    let mut acc = String::new();
    for (i, s) in segs.iter().enumerate() {
        acc.push('/');
        acc.push_str(s);
        if i + 1 < segs.len() {
            let label = esc(&for_path(&format!("/{s}")));
            out.push_str(&format!("<li class=\"breadcrumb-item\"><a href=\"{acc}/\"{}>{label}</a></li>\n", tip(&format!("{acc}/"), &label)));
            weaver.links += 1;
        }
    }
    if !segs.is_empty() {
        out.push_str(&format!("<li class=\"breadcrumb-item active\" aria-current=\"page\">{t}</li>\n"));
    }
    out.push_str(&format!(
        "</ol></nav>\n<article class=\"bg-body border rounded-3 shadow-sm p-3 p-sm-4 p-lg-5\">\n<h1 class=\"display-5 fw-bold mb-4\">{t}</h1>\n<div class=\"slop-columns\">\n<div class=\"slop-opening\">\n"
    ));
    out
}

/// The page's only CSS of its own (Bootstrap has no grid-placement classes): on wide screens
/// the article is a two-column grid whose right column, the sidebar, spans both rows, so the
/// opening (row 1) and the rest (row 2) are on the left whatever order they arrive in. The
/// HTML streams in the order it is written (opening, sidebar, rest; see `render_page`), and
/// nothing moves: the columns exist before their content. On narrow screens the three just
/// stack. (Step 18c; floats before it put the sidebar's top below the opening.)
pub const LAYOUT_CSS: &str = "<style>@media (min-width:992px){.slop-columns{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);grid-template-rows:auto 1fr;column-gap:3rem}.slop-opening{grid-area:1/1}.slop-columns>aside{grid-area:1/2/3/3}.slop-rest{grid-area:2/1}}</style>";

/// The sidebar's start, after the article's opening: the right column (wide screens) or
/// between the opening and the rest (narrow). Then the first card's list.
pub fn side_start() -> String {
    let mut out = String::from("</div>\n<aside class=\"my-4 my-lg-0\">\n");
    card(&mut out, "Related articles");
    out.push_str("<ol class=\"list-group list-group-flush list-group-numbered\">\n");
    out
}

/// A sidebar card's opening: `<section>` with its heading.
fn card(out: &mut String, heading: &str) {
    out.push_str(&format!("<section class=\"card shadow-sm mb-4\">\n<h2 class=\"card-header h6 text-uppercase py-3\">{heading}</h2>\n"));
}

/// One related article in the sidebar's first card, sent as soon as the model has written it.
pub fn related_item(title: &str) -> String {
    let (url, label) = (html_url(title), esc(title));
    format!(
        "<li class=\"list-group-item\"><a class=\"link-underline link-underline-opacity-0 link-underline-opacity-75-hover\" href=\"{url}\"{}>{label}</a></li>\n",
        tip(&url, &label)
    )
}

/// Between the related articles and the concepts: closes the first card, opens "See also".
pub const SIDE_SEE_ALSO: &str = "</ol>\n</section>\n<section class=\"card shadow-sm mb-4\">\n<h2 class=\"card-header h6 text-uppercase py-3\">See also</h2>\n<div class=\"card-body\">\n<ul class=\"list-inline mb-0\">\n";

/// One concept in "See also", sent as soon as the model has named it.
pub fn concept_item(concept: &str) -> String {
    let (url, label) = (html_url(concept), esc(concept));
    format!(
        "<li class=\"list-inline-item mb-2\"><a class=\"btn btn-sm btn-outline-primary rounded-pill\" href=\"{url}\"{}>{label}</a></li>\n",
        tip(&url, &label)
    )
}

/// The rest of the sidebar once titles and concepts exist: datasets.
pub fn frame_side_end(weaver: &mut LinkWeaver) -> String {
    let mut out = String::from("</ul>\n</div>\n</section>\n");
    card(&mut out, "Datasets");
    out.push_str("<div class=\"list-group list-group-flush\">\n");
    for (url, label) in link_list(weaver, 5, true) {
        out.push_str(&format!(
            "<a class=\"list-group-item list-group-item-action d-flex justify-content-between align-items-center gap-2\" href=\"{url}\"{}>{label} {JSON_BADGE}</a>\n",
            tip(&url, &label)
        ));
    }
    out.push_str("</div>\n</section>\n</aside>\n<div class=\"slop-rest\">\n");
    out
}

/// Everything after the article text: figures (full width, below the sidebar too), then the
/// footer.
pub fn frame_tail(weaver: &mut LinkWeaver, rng: &mut Rng, host: &str) -> String {
    // Figures, chosen like links: this page's own chart (titled with this page's title, its
    // series named after this page's concepts), then the chart of one concept it links to.
    let mut out = String::from("</div>\n</div>\n"); // .slop-rest, .slop-columns
    // The series names are spelled in the image URL (`chart_url`), so the chart needs no
    // stored state to name them.
    let mut concepts = weaver.concepts.clone();
    for i in (1..concepts.len()).rev() {
        concepts.swap(i, rng.below(i + 1));
    }
    let mut figs = vec![(weaver.title.clone(), None, concepts.clone())];
    if !concepts.is_empty() {
        let c = rng.pick(&concepts).clone();
        let siblings = concepts.iter().filter(|x| **x != c).cloned().collect();
        figs.push((c.clone(), Some(html_url(&c)), siblings));
    }
    for (n, (t, link, names)) in figs.into_iter().enumerate() {
        let src = chart_url(&t, &names, rng.chance(0.3));
        weaver.links += 1 + link.is_some() as usize; // the chart opens the image; a concept's caption links its page
        let caption = match link {
            Some(u) => format!("<a href=\"{u}\"{}>{}</a>", tip(&u, &esc(&t)), esc(&t)),
            None => esc(&t),
        };
        out.push_str(&format!(
            "<figure class=\"figure d-block my-4\">\n<a href=\"{src}\"{}><img src=\"{src}\" alt=\"Chart: {}\" width=\"{}\" height=\"{}\" loading=\"lazy\" class=\"figure-img img-fluid rounded border\"></a>\n<figcaption class=\"figure-caption\">Figure {}. {caption}</figcaption>\n</figure>\n",
            tip(&src, &esc(&t)),
            esc(&t),
            crate::imgslop::W,
            crate::imgslop::H,
            n + 1
        ));
    }
    out.push_str("</article>\n</main>\n<footer class=\"bg-dark text-body-secondary pt-5 pb-4 mt-4\" data-bs-theme=\"dark\">\n<div class=\"container-xl\">\n<div class=\"row g-4\">\n");
    for heading in ["Explore", "Resources", "Community", "Data"] {
        out.push_str(&format!("<section class=\"col-6 col-md-3\"><h3 class=\"h6 text-uppercase text-body-emphasis\">{heading}</h3><ul class=\"list-unstyled small\">\n"));
        let json = heading == "Data";
        for (url, label) in link_list(weaver, 6, json) {
            let badge = if json { format!(" {JSON_BADGE}") } else { String::new() };
            out.push_str(&format!(
                "<li class=\"mb-2\"><a class=\"link-secondary link-underline-opacity-0 link-underline-opacity-75-hover\" href=\"{url}\"{}>{label}</a>{badge}</li>\n",
                tip(&url, &label)
            ));
        }
        out.push_str("</ul></section>\n");
    }
    out.push_str(&format!(
        "</div>\n<p class=\"small border-top border-secondary-subtle pt-4 mt-4 mb-0\">&copy; {host}</p>\n</div>\n</footer>\n</body>\n</html>\n"
    ));
    out
}

/// What `render_page` did.
#[derive(Debug, Default)]
pub struct PageStats {
    /// The article.
    pub article: Stats,
    /// Generating the related titles.
    pub titles: Stats,
    /// The related titles the model wrote for this page.
    pub related: Vec<String>,
    /// Generating the concepts.
    pub concept_stats: Stats,
    /// The concepts the model named for this page.
    pub concepts: Vec<String>,
    pub concept_links: usize,
    pub links: usize,
    /// Related titles, concepts and headings the topic gate dropped, and its time.
    pub dropped: Vec<String>,
    pub gate_secs: f64,
}

/// The article's opening is shown before the model writes the sidebar's links. It pauses where
/// its first paragraph (or list) ends; past `OPENING_SOFT_TOKENS` also at a sentence end (an
/// opening once stopped mid-sentence at a plain cap: "…behavior, and the"); at
/// `OPENING_MAX_TOKENS` regardless.
const OPENING_SOFT_TOKENS: usize = 150;
const OPENING_MAX_TOKENS: usize = 300;
/// Related titles the model writes for the sidebar (enough to fill it above the fold).
const RELATED_TITLES: usize = 6;

/// A whole v3 page, in the order a reader sees things appear, top to bottom: the frame head
/// (navbar, breadcrumbs, title) at once; the article's opening paragraph; the sidebar, each
/// related title and concept sent as a link the moment the model has written it (the article
/// paused meanwhile, its generation kept, so its text is as if never paused); the rest of the
/// article, rendered and woven with links as it streams; figures; footer. Nothing already shown
/// moves (the sidebar floats right after the opening; step 18). `sink` returns false when the
/// client is gone; `pause` (between tokens) returns `Flow::Gone` when the reader left. The page
/// depends only on `req` (its referer must have passed the topic gate: `Site::admit`), the
/// model and `params` (the seed); nothing is kept for later requests.
pub async fn render_page(slop: &Slop, variant: &str, req: &Req, params: &Params, link_rate: f64, pause: &impl Pause, sink: &mut dyn FnMut(&str) -> bool) -> anyhow::Result<PageStats> {
    let mut rng = Rng::new(hash(&req.path) ^ params.seed.rotate_left(29));
    // Index pages (`/`, `/learn/`) are Wikipedia-style "featured article" pages (`page_title`).
    let title = page_title(&req.host, &req.path);
    let req = &Req { title: Some(title.clone()), ..req.clone() };
    let mut weaver = LinkWeaver::new(&req.host, &req.path, link_rate);
    weaver.context = req.referer.as_deref().map(|r| page_title(&req.host, r));
    let mut ps = PageStats::default();
    let gone = |ps: &mut PageStats| {
        ps.article.disconnected = true;
        Ok(std::mem::take(ps))
    };
    if !sink(&frame_head(&mut weaver, &req.host, &req.path, &title)) {
        return gone(&mut ps);
    }
    // The article's opening, woven with links before this page's own titles exist (the cast).
    let mut article = slop.start(variant, req, Kind::Html, params)?;
    let mut md = MdRenderer::default();
    let mut ended = false;
    loop {
        let Some(piece) = article.next(pause).await? else {
            ended = true;
            break;
        };
        let html = md.push(&piece);
        let n = article.tokens();
        let opened = html.contains("</p>") || html.contains("</ul>") || html.contains("</ol>")
            || (n >= OPENING_SOFT_TOKENS && [". ", "! ", "? "].iter().any(|e| piece.ends_with(e) || piece.ends_with(e.trim_end())))
            || n >= OPENING_MAX_TOKENS;
        let woven = weaver.push(&html);
        if !woven.is_empty() && !sink(&woven) {
            return gone(&mut ps);
        }
        if opened {
            break;
        }
    }
    if article.stats.disconnected {
        return gone(&mut ps);
    }
    // The sidebar: the model's link targets, each shown as soon as it is written.
    let mut streamed = 0;
    if !sink(&side_start()) {
        return gone(&mut ps);
    }
    // Each item passes the topic gate (`Slop::topic_passes`) before it is shown or kept: a
    // failing one never becomes a link or a chart.
    let (mut dropped, mut gate_secs) = (Vec::new(), 0.0f64);
    let mut gate = |t: &str, html: String, streamed: &mut usize, sink: &mut dyn FnMut(&str) -> bool| {
        let t0 = Instant::now();
        let ok = slop.topic_passes(t);
        gate_secs += t0.elapsed().as_secs_f64();
        if !ok {
            dropped.push(t.to_string());
            return Item::Drop;
        }
        *streamed += 1;
        if sink(&html) { Item::Keep } else { Item::Stop }
    };
    let (mut related, mut ts) = slop
        .related_titles(req, RELATED_TITLES, 400, params.seed ^ 0x7177_1e5, pause, &mut |t| gate(t, related_item(t), &mut streamed, sink))
        .await?;
    if related.is_empty() && !ts.disconnected {
        // Rare (1 in 80 in titlebench): a refusal or an empty list. One more draw.
        let (r, t2) = slop
            .related_titles(req, RELATED_TITLES, 400, params.seed ^ 0x5eed, pause, &mut |t| gate(t, related_item(t), &mut streamed, sink))
            .await?;
        related = r;
        ts.tokens += t2.tokens;
        ts.secs += t2.secs;
        ts.disconnected = t2.disconnected;
    }
    ps.titles = ts;
    if ps.titles.disconnected || !sink(SIDE_SEE_ALSO) {
        return gone(&mut ps);
    }
    let (concepts, cs) = slop
        .concepts(req, 12, 120, params.seed ^ 0xc0_9ce7, pause, &mut |c| gate(c, concept_item(c), &mut streamed, sink))
        .await?;
    ps.dropped = dropped;
    weaver.links += streamed;
    ps.concept_stats = cs;
    if ps.concept_stats.disconnected {
        return gone(&mut ps);
    }
    ps.concepts = concepts.clone();
    weaver.concepts = concepts;
    ps.related = related.clone();
    weaver.related = related;
    if !sink(&frame_side_end(&mut weaver)) {
        return gone(&mut ps);
    }
    // The rest of the article, from where it paused.
    if !ended {
        while let Some(piece) = article.next(pause).await? {
            let woven = weaver.push(&md.push(&piece));
            if !woven.is_empty() && !sink(&woven) {
                article.stats.disconnected = true;
                break;
            }
        }
    }
    ps.article = article.finish();
    if !ps.article.disconnected {
        let rest = weaver.push(&md.finish());
        for h in &md.headings {
            if let Some(t) = crate::titles::heading_title(h) {
                let t0 = Instant::now();
                let ok = slop.topic_passes(&t);
                gate_secs += t0.elapsed().as_secs_f64();
                if !ok {
                    ps.dropped.push(t);
                    continue;
                }
                weaver.related.push(t);
            }
        }
        let tail = frame_tail(&mut weaver, &mut rng, &req.host);
        ps.article.disconnected = !sink(&rest) || !sink(&tail);
    }
    ps.links = weaver.links;
    ps.concept_links = weaver.concept_links;
    ps.gate_secs = gate_secs;
    Ok(ps)
}

#[cfg(test)]
mod tests;
