//! HTML slop: the server frames the page; the model writes the prose; a streaming "link
//! weaver" turns words of that prose into links to more slop (HTML pages and JSON files), and
//! the server closes the page with link lists.

use crate::jsonslop::{Rng, hash};
use crate::titles::{SECTIONS, Titles, html_url, image_url, json_url, mentions, path_stem, unslug};
use crate::slop::{Flow, Kind, Params, Req, Slop, Stats};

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

/// Page title from the URL path: last segment, extension dropped, words title-cased.
pub fn title_from_path(path: &str) -> String {
    unslug(path_stem(path))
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

/// Streaming link weaver over HTML (the rendered article and glued-on snippets): wraps some
/// words outside tags and existing links in links to related pages and JSON.
pub struct LinkWeaver<'a> {
    rng: Rng,
    /// Site-wide titles (everything the model has named so far).
    titles: &'a Titles,
    /// Titles of pages related to this one (written by the model for this page).
    pub related: Vec<String>,
    /// Short names of things this page mentions (written by the model for this page): the
    /// Wikipedia-style links that move between topics.
    pub concepts: Vec<String>,
    /// This page's title: the link target of last resort.
    title: String,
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

impl<'a> LinkWeaver<'a> {
    pub fn new(titles: &'a Titles, host: &str, path: &str, rate: f64) -> Self {
        LinkWeaver {
            rng: Rng::new(hash(host).rotate_left(7) ^ hash(path)),
            titles,
            related: Vec::new(),
            concepts: Vec::new(),
            title: titles.for_path(path),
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

    /// A link-list target: a related title (60%), a concept of this page (30%), or anything
    /// the site has named (10%), falling back in that order when a source is empty.
    pub fn topical(&mut self) -> String {
        let r = self.rng.range(0, 99);
        if r < 60 && !self.related.is_empty() {
            return self.rng.pick(&self.related).clone();
        }
        if r < 90 && !self.concepts.is_empty() {
            return self.rng.pick(&self.concepts).clone();
        }
        if let Some(t) = self.titles.pick(&mut self.rng) {
            return t;
        }
        if !self.related.is_empty() {
            return self.rng.pick(&self.related).clone();
        }
        self.title.clone()
    }

    /// Link target for the word `w`: (url, title of the target page). Prefers a concept of this
    /// page that contains the word, then a related title, then any site title that does.
    pub fn url_for(&mut self, w: &str, json: bool) -> (String, String) {
        let mut hits: Vec<&String> = self.concepts.iter().filter(|t| mentions(t, w)).collect();
        if hits.is_empty() {
            hits = self.related.iter().filter(|t| mentions(t, w)).collect();
        }
        let t = if !hits.is_empty() {
            hits[self.rng.next() as usize % hits.len()].clone()
        } else if let Some(t) = self.titles.about(w, &mut self.rng) {
            t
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
            out.push_str(&format!("<a href=\"{url}\" title=\"{}\">{w}</a>", esc(&t)));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weaves_links_outside_tags_only() {
        let titles = Titles::new(10);
        let mut w = LinkWeaver::new(&titles, "h", "/p", 1.0); // link every eligible word
        w.related = ["Hello Wonderful Alphas", "The World of Betas", "Gammas for Everyone"].map(String::from).to_vec();
        let mut out = w.push("<title>Some Title</title><p>Hello wonderful <a href=\"/x\">existing link</a> world</p>");
        out += &w.push("<p>alphas betas</p");
        out += &w.push("><h2>Gammas</h2>");
        assert!(out.contains("<title>Some Title</title>"), "{out}");
        assert!(out.contains("<a href=\"/x\">existing link</a>"), "{out}");
        assert!(out.contains("href=\"/") && out.contains("title=\"Hello Wonderful Alphas\">Hello</a>"), "{out}");
        assert!(out.contains(">Hello</a>") && out.contains(">wonderful</a>") && out.contains(">world</a>"), "{out}");
        assert!(out.contains(">betas</a></p><h2><a href") && out.contains(">Gammas</a></h2>"), "{out}");
        let mut list = String::new();
        link_list(&mut w, 8, false, &mut list);
        assert_eq!(list.matches("<a href").count(), 3, "lists hold distinct titles");
        assert_eq!(concept("Rome", false).as_deref(), Some("Rome"));
        assert_eq!(concept("Rome", true), None, "a capital at a sentence start says nothing");
        assert_eq!(concept("fermentation", false), None);
        assert_eq!(concept("starter", false), None);
        let mut w2 = LinkWeaver::new(&titles, "h", "/q", 1.0);
        w2.concept_share = 1.0;
        w2.json_share = 0.0;
        let o = w2.push("<p>Bakers in Paris value fermentation.</p>");
        assert!(o.contains("title=\"Paris\">Paris</a>"), "{o}");
        assert!(!o.contains("title=\"Bakers\""), "sentence-initial capital is not a proper noun: {o}");
        assert_eq!(title_from_path("/blog/2024/how-to-train.html"), "How to Train");
        assert_eq!(title_from_path("/"), "Home");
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
/// Also collects finished paragraphs (plain text) for the snippet pool.
pub struct MdRenderer {
    block: Block,
    line: Line,
    start: String,
    star: bool,
    bold: bool,
    seen_block: bool,
    para_text: String,
    pub paragraphs: Vec<String>,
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
            para_text: String::new(),
            paragraphs: Vec::new(),
            head_lead: false,
            head_text: String::new(),
            headings: Vec::new(),
        }
    }
}

impl MdRenderer {
    fn close_block(&mut self, out: &mut String) {
        match self.block {
            Block::Para => {
                out.push_str("</p>\n");
                let p = std::mem::take(&mut self.para_text);
                if p.len() >= 200 {
                    self.paragraphs.push(p.trim().to_string());
                }
            }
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
            self.para_text.push(' ');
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
        if self.line == Line::Text {
            self.para_text.push(c);
        }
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

/// Paragraphs of text to glue into pages (harvested from earlier generations; grows at runtime).
pub struct SnippetPool {
    inner: std::sync::Mutex<Vec<String>>,
    cap: usize,
}

impl SnippetPool {
    pub fn builtin(cap: usize) -> Self {
        let v: Vec<String> =
            include_str!("../assets/snippets.txt").split("\n\n").map(str::trim).filter(|s| s.len() >= 200).map(str::to_string).collect();
        SnippetPool { inner: std::sync::Mutex::new(v), cap }
    }

    pub fn add(&self, ps: &[String], rng: &mut Rng) {
        let mut v = self.inner.lock().unwrap();
        for p in ps {
            if v.len() < self.cap {
                v.push(p.clone());
            } else {
                let i = rng.next() as usize % v.len();
                v[i] = p.clone();
            }
        }
    }

    pub fn sample(&self, n: usize, rng: &mut Rng) -> Vec<String> {
        let v = self.inner.lock().unwrap();
        if v.is_empty() {
            return Vec::new();
        }
        (0..n).map(|_| v[rng.next() as usize % v.len()].clone()).collect()
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().len()
    }
}

fn link_list(weaver: &mut LinkWeaver, n: usize, json: bool, out: &mut String) {
    let mut used = std::collections::HashSet::new();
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
        let label = if json { format!("{} (JSON)", esc(&t)) } else { esc(&t) };
        out.push_str(&format!("<li><a href=\"{url}\">{label}</a></li>\n"));
        weaver.links += 1;
    }
}

/// Everything before the article text: head, header with navigation, breadcrumbs, <h1>.
pub fn frame_head(weaver: &mut LinkWeaver, host: &str, path: &str, title: &str) -> String {
    let t = esc(title);
    let mut out = format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<title>{t} | {host}</title>\n</head>\n<body>\n<header>\n<a href=\"/\">{host}</a>\n<nav><ul>\n"
    );
    // Site-wide navigation, sent before this page's own titles exist: short names the site
    // already has (concepts), or the site sections on a fresh site.
    let mut nav = Vec::new();
    let mut nav_rng = Rng::new(hash(path) ^ 0x6e61_76);
    for _ in 0..40 {
        if nav.len() == 7 {
            break;
        }
        match weaver.titles.pick(&mut nav_rng) {
            Some(t) if t.split_whitespace().count() <= 3 && !nav.contains(&t) => nav.push(t),
            Some(_) => {}
            None => break,
        }
    }
    if nav.len() < 7 {
        for sec in SECTIONS.iter().take(7) {
            out.push_str(&format!("<li><a href=\"/{sec}/\">{}</a></li>\n", unslug(sec)));
            weaver.links += 1;
        }
    } else {
        for t in &nav {
            out.push_str(&format!("<li><a href=\"{}\">{}</a></li>\n", html_url(t), esc(t)));
            weaver.links += 1;
        }
    }
    out.push_str("</ul></nav>\n</header>\n<nav class=\"breadcrumbs\"><a href=\"/\">Home</a>");
    let segs: Vec<&str> = path.split('?').next().unwrap_or("").split('/').filter(|s| !s.is_empty()).collect();
    let mut acc = String::new();
    for (i, s) in segs.iter().enumerate() {
        acc.push('/');
        acc.push_str(s);
        if i + 1 < segs.len() {
            out.push_str(&format!(" › <a href=\"{acc}/\">{}</a>", title_from_path(&format!("/{s}"))));
            weaver.links += 1;
        }
    }
    out.push_str(&format!("</nav>\n<main>\n<article>\n<h1>{t}</h1>\n"));
    out
}

/// Everything after the article: sidebar with links and glued-on snippets, footer.
pub fn frame_tail(weaver: &mut LinkWeaver, pool: &SnippetPool, rng: &mut Rng, host: &str) -> String {
    // Figures, chosen like links: this page's own chart (titled with this page's title, its
    // series named after this page's concepts), then the chart of one concept it links to.
    let mut out = String::new();
    let mut figs = vec![(weaver.title.clone(), None)];
    if !weaver.concepts.is_empty() {
        let c = rng.pick(&weaver.concepts).clone();
        figs.push((c.clone(), Some(html_url(&c))));
    }
    for (n, (t, link)) in figs.into_iter().enumerate() {
        let src = image_url(&t, rng.chance(0.3));
        let caption = match link {
            Some(u) => format!("<a href=\"{u}\">{}</a>", esc(&t)),
            None => esc(&t),
        };
        out.push_str(&format!(
            "<figure>\n<img src=\"{src}\" alt=\"Chart: {}\" width=\"{}\" height=\"{}\" loading=\"lazy\">\n<figcaption>Figure {}. {caption}</figcaption>\n</figure>\n",
            esc(&t),
            crate::imgslop::W,
            crate::imgslop::H,
            n + 1
        ));
        weaver.links += 1;
    }
    out.push_str("</article>\n<aside>\n");
    if !weaver.concepts.is_empty() {
        out.push_str("<h2>See also</h2>\n<ul>\n");
        for c in weaver.concepts.clone() {
            out.push_str(&format!("<li><a href=\"{}\">{}</a></li>\n", html_url(&c), esc(&c)));
            weaver.links += 1;
        }
        out.push_str("</ul>\n");
    }
    out.push_str("<h2>Popular</h2>\n<ul>\n");
    link_list(weaver, 8, false, &mut out);
    out.push_str("</ul>\n<h2>Datasets</h2>\n<ul>\n");
    link_list(weaver, 5, true, &mut out);
    out.push_str("</ul>\n<h2>From around the site</h2>\n");
    for s in pool.sample(3, rng) {
        let mut html = String::from("<p>");
        for c in s.chars() {
            escape(c, &mut html);
        }
        html.push_str("</p>\n");
        out.push_str(&weaver.push(&html));
    }
    out.push_str("</aside>\n</main>\n<footer>\n");
    for heading in ["Explore", "Resources", "Community", "Data"] {
        out.push_str(&format!("<section><h3>{heading}</h3><ul>\n"));
        link_list(weaver, 6, heading == "Data", &mut out);
        out.push_str("</ul></section>\n");
    }
    out.push_str(&format!("<p>&copy; {host}</p>\n</footer>\n</body>\n</html>\n"));
    out
}

#[cfg(test)]
mod md_tests {
    use super::*;

    fn render(s: &str, chunk: usize) -> String {
        let mut r = MdRenderer::default();
        let mut out = String::new();
        let chars: Vec<char> = s.chars().collect();
        for c in chars.chunks(chunk) {
            out += &r.push(&c.iter().collect::<String>());
        }
        out + &r.finish()
    }

    #[test]
    fn markdown_subset() {
        let md = "# Title\n\nIntro with **bold** & <tags>.\nSecond line.\n\n## Section\n- one\n- two\n\n1. first\n2. second\n\n```\ncode <x>\n```\nEnd\n## ## Doubled heading";
        let want = "<p>Intro with <strong>bold</strong> &amp; &lt;tags&gt;. Second line.</p>\n<h2>Section</h2>\n<ul>\n<li>one</li>\n<li>two</li>\n</ul>\n<ol>\n<li>first</li>\n<li>second</li>\n</ol>\n<pre><code>code &lt;x&gt;\n</code></pre>\n<p>End</p>\n<h2>Doubled heading</h2>\n";
        for chunk in [1, 2, 3, 7, 1000] {
            assert_eq!(render(md, chunk), want, "chunk {chunk}");
            let mut r = MdRenderer::default();
            for c in md.chars() {
                r.push(&c.to_string());
            }
            r.finish();
            assert_eq!(r.headings, ["Section", "Doubled heading"]);
        }
    }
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
}

/// A whole v3 page: frame head (sent immediately); the model lists titles of related pages
/// (the link targets); the model's Markdown article, rendered and woven with links as it
/// streams; then sidebar/footer with glued-on snippets. `sink` returns false when the client
/// is gone. Finished paragraphs go into the snippet pool, titles and headings into `titles`.
#[allow(clippy::too_many_arguments)]
pub fn render_page(
    slop: &Slop,
    variant: &str,
    req: &Req,
    params: &Params,
    titles: &Titles,
    pool: &SnippetPool,
    link_rate: f64,
    sink: &mut dyn FnMut(&str) -> bool,
) -> anyhow::Result<PageStats> {
    let mut rng = Rng::new(hash(&req.path) ^ params.seed.rotate_left(29));
    // Index pages (`/`, `/learn/`) are Wikipedia-style "featured article" pages: any title the
    // site knows. Titled "Home"/"Learn", the model wrote about houses and about learning, and
    // random walks drained into them (5 of 9 walks went through "Home"; step 11).
    let featured = if req.path.ends_with('/') { titles.pick(&mut rng) } else { None };
    let title = featured.unwrap_or_else(|| titles.for_path(&req.path));
    let req = &Req { title: Some(title.clone()), ..req.clone() };
    let mut weaver = LinkWeaver::new(titles, &req.host, &req.path, link_rate);
    weaver.title = title.clone(); // a featured index page is about its featured title
    let mut ps = PageStats::default();
    if !sink(&frame_head(&mut weaver, &req.host, &req.path, &title)) {
        ps.article.disconnected = true;
        return Ok(ps);
    }
    let (mut related, mut ts) = slop.related_titles(req, 12, 400, params.seed ^ 0x7177_1e5)?;
    if related.is_empty() {
        // Rare (1 in 80 in titlebench): a refusal or an empty list. One more draw.
        let (r, t2) = slop.related_titles(req, 12, 400, params.seed ^ 0x5eed)?;
        related = r;
        ts.tokens += t2.tokens;
        ts.secs += t2.secs;
    }
    let (concepts, cs) = slop.concepts(req, 12, 120, params.seed ^ 0xc0_9ce7)?;
    for c in &concepts {
        titles.add(c, &mut rng);
    }
    ps.concept_stats = cs;
    titles.set_subject(&title, &concepts);
    ps.concepts = concepts.clone();
    weaver.concepts = concepts;
    ps.titles = ts;
    ps.related = related.clone();
    for t in &related {
        titles.add(t, &mut rng);
    }
    weaver.related = related;
    let mut md = MdRenderer::default();
    ps.article = slop.respond(variant, req, Kind::Html, params, &mut |piece| {
        let woven = weaver.push(&md.push(piece));
        if woven.is_empty() || sink(&woven) { Flow::Go } else { Flow::Gone }
    })?;
    if !ps.article.disconnected {
        let rest = weaver.push(&md.finish());
        for h in &md.headings {
            if let Some(t) = crate::titles::heading_title(h) {
                titles.add(&t, &mut rng);
                weaver.related.push(t);
            }
        }
        let tail = frame_tail(&mut weaver, pool, &mut rng, &req.host);
        ps.article.disconnected = !sink(&rest) || !sink(&tail);
        pool.add(&md.paragraphs, &mut rng);
    }
    ps.links = weaver.links;
    ps.concept_links = weaver.concept_links;
    Ok(ps)
}
