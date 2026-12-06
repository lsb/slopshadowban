//! HTML slop: the server frames the page; the model writes the prose; a streaming "link
//! weaver" turns words of that prose into links to more slop (HTML pages and JSON files), and
//! the server closes the page with link lists.

use crate::jsonslop::{Rng, Words, hash};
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
    let p = path.split('?').next().unwrap_or("");
    let seg = p.trim_end_matches('/').rsplit('/').next().unwrap_or("");
    let stem = seg.rsplit_once('.').map(|(s, _)| s).unwrap_or(seg);
    let words: Vec<String> = stem
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut c = w.chars();
            c.next().map(|f| f.to_ascii_uppercase().to_string() + c.as_str()).unwrap_or_default()
        })
        .collect();
    if words.is_empty() { "Home".to_string() } else { words.join(" ") }
}

/// The opening of every page, up to the start of the first paragraph the model writes.
pub fn page_head(title: &str) -> String {
    format!("<!DOCTYPE html>\n<html>\n<head>\n<title>{title}</title>\n</head>\n<body>\n<h1>{title}</h1>\n<p>")
}

/// Streaming rewriter of model HTML: wraps some words outside tags in links, drops anything
/// from `</body>` / `</html>` on, and tells the caller when that happened.
pub struct LinkWeaver<'a> {
    rng: Rng,
    words: &'a Words,
    /// Words seen in this page's text, for topical slugs.
    page: Vec<String>,
    rate: f64,
    json_share: f64,
    in_tag: bool,
    tag: String,
    in_anchor: bool,
    /// Inside <title>, <style>, <script>, <h1>: never link.
    in_skip: bool,
    word: String,
    pub closed: bool,
    pub links: usize,
}

impl<'a> LinkWeaver<'a> {
    pub fn new(words: &'a Words, host: &str, path: &str, rate: f64) -> Self {
        LinkWeaver {
            rng: Rng::new(hash(host).rotate_left(7) ^ hash(path)),
            words,
            page: Vec::new(),
            rate,
            json_share: 0.25,
            in_tag: false,
            tag: String::new(),
            in_anchor: false,
            in_skip: false,
            word: String::new(),
            closed: false,
            links: 0,
        }
    }

    pub fn topical(&mut self) -> String {
        if self.page.len() > 8 && self.rng.chance(0.6) {
            self.rng.pick(&self.page).clone()
        } else {
            self.rng.pick(&self.words.words).clone()
        }
    }

    pub fn url_for(&mut self, w: &str, json: bool) -> String {
        let w = w.to_ascii_lowercase();
        let (a, b) = (self.topical(), self.topical());
        if json {
            if self.rng.chance(0.5) { format!("/data/{w}-{a}.json") } else { format!("/api/{w}/{a}-{b}.json") }
        } else {
            format!("/{a}/{w}-{b}.html")
        }
    }

    fn flush_word(&mut self, out: &mut String) {
        if self.word.is_empty() {
            return;
        }
        let w = std::mem::take(&mut self.word);
        let ok = linkable(&w);
        if ok {
            self.page.push(w.to_ascii_lowercase());
        }
        if !self.in_anchor && !self.in_skip && ok && self.rng.chance(self.rate) {
            let json = self.rng.chance(self.json_share);
            let url = self.url_for(&w, json);
            out.push_str(&format!("<a href=\"{url}\">{w}</a>"));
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
            "title" | "style" | "script" | "h1" => self.in_skip = !closing,
            "body" | "html" if closing => self.closed = true,
            _ => {}
        }
    }

    /// Transform the next piece of model output.
    pub fn push(&mut self, piece: &str) -> String {
        let mut out = String::new();
        for c in piece.chars() {
            if self.closed {
                break;
            }
            if self.in_tag {
                // Tags are buffered until '>' so a split `</body>` is still recognized.
                if c == '>' {
                    self.in_tag = false;
                    self.end_tag();
                    if self.closed {
                        break; // drop it; finish() writes our own ending
                    }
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
                    out.push(c);
                }
            }
        }
        out
    }

    /// The rest of the page: pending word, link lists, closing tags.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        if !self.closed {
            self.flush_word(&mut out);
            if self.in_tag {
                out.push('<');
                out.push_str(&self.tag);
                out.push('>');
            }
        }
        out.push_str("\n<h2>Related pages</h2>\n<ul>\n");
        for _ in 0..12 {
            let (w, t) = (self.topical(), self.topical());
            let url = self.url_for(&w, false);
            out.push_str(&format!("<li><a href=\"{url}\">{}</a></li>\n", title_from_path(&format!("/{w}-{t}"))));
            self.links += 1;
        }
        out.push_str("</ul>\n<h2>Data</h2>\n<ul>\n");
        for _ in 0..6 {
            let w = self.topical();
            let url = self.url_for(&w, true);
            out.push_str(&format!("<li><a href=\"{url}\">{url}</a></li>\n"));
            self.links += 1;
        }
        out.push_str("</ul>\n</body>\n</html>\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weaves_links_outside_tags_only() {
        let words = Words { words: ["alphas", "betas", "gammas"].iter().map(|s| s.to_string()).collect() };
        let mut w = LinkWeaver::new(&words, "h", "/p", 1.0); // link every eligible word
        let mut out = w.push("<title>Some Title</title><p>Hello wonderful <a href=\"/x\">existing link</a> world</p>");
        out += &w.push("<p>more text here</bo");
        out += &w.push("dy></html> trailing");
        assert!(w.closed);
        assert!(out.contains("<title>Some Title</title>"), "{out}");
        assert!(out.contains("<a href=\"/x\">existing link</a>"), "{out}");
        assert!(out.contains(">Hello</a>") && out.contains(">wonderful</a>") && out.contains(">world</a>"), "{out}");
        assert!(!out.contains("</body>") && !out.contains("trailing"), "{out}");
        let end = w.finish();
        assert!(end.ends_with("</html>\n") && end.matches("<a href").count() == 18);
        assert_eq!(title_from_path("/blog/2024/how-to-train.html"), "How To Train");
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
            Line::Heading(t) => out.push_str(&format!("</h{t}>\n")),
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
    for _ in 0..n {
        let (w, t) = (weaver.topical(), weaver.topical());
        let url = weaver.url_for(&w, json);
        let label = if json { url.clone() } else { title_from_path(&format!("/{w}-{t}")) };
        out.push_str(&format!("<li><a href=\"{url}\">{label}</a></li>\n"));
        weaver.links += 1;
    }
}

/// Everything before the article text: head, header with navigation, breadcrumbs, <h1>.
pub fn frame_head(weaver: &mut LinkWeaver, host: &str, path: &str, title: &str) -> String {
    let mut out = format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<title>{title} | {host}</title>\n</head>\n<body>\n<header>\n<a href=\"/\">{host}</a>\n<nav><ul>\n"
    );
    link_list(weaver, 7, false, &mut out);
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
    out.push_str(&format!("</nav>\n<main>\n<article>\n<h1>{title}</h1>\n"));
    out
}

/// Everything after the article: sidebar with links and glued-on snippets, footer.
pub fn frame_tail(weaver: &mut LinkWeaver, pool: &SnippetPool, rng: &mut Rng, host: &str) -> String {
    let mut out = String::from("</article>\n<aside>\n<h2>Popular</h2>\n<ul>\n");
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
        let md = "# Title\n\nIntro with **bold** & <tags>.\nSecond line.\n\n## Section\n- one\n- two\n\n1. first\n2. second\n\n```\ncode <x>\n```\nEnd";
        let want = "<p>Intro with <strong>bold</strong> &amp; &lt;tags&gt;. Second line.</p>\n<h2>Section</h2>\n<ul>\n<li>one</li>\n<li>two</li>\n</ul>\n<ol>\n<li>first</li>\n<li>second</li>\n</ol>\n<pre><code>code &lt;x&gt;\n</code></pre>\n<p>End</p>\n";
        for chunk in [1, 2, 3, 7, 1000] {
            assert_eq!(render(md, chunk), want, "chunk {chunk}");
        }
    }
}

/// A whole v3 page: frame head (sent immediately), the model's Markdown rendered and woven
/// with links as it streams, then sidebar/footer with glued-on snippets. `sink` returns false
/// when the client is gone. Finished paragraphs go into the pool.
#[allow(clippy::too_many_arguments)]
pub fn render_page(
    slop: &Slop,
    variant: &str,
    req: &Req,
    params: &Params,
    words: &Words,
    pool: &SnippetPool,
    link_rate: f64,
    sink: &mut dyn FnMut(&str) -> bool,
) -> anyhow::Result<(Stats, usize)> {
    let title = title_from_path(&req.path);
    let mut weaver = LinkWeaver::new(words, &req.host, &req.path, link_rate);
    let mut rng = Rng::new(hash(&req.path) ^ params.seed.rotate_left(29));
    if !sink(&frame_head(&mut weaver, &req.host, &req.path, &title)) {
        return Ok((Stats { disconnected: true, ..Default::default() }, weaver.links));
    }
    let mut md = MdRenderer::default();
    let mut stats = slop.respond(variant, req, Kind::Html, params, &mut |piece| {
        let woven = weaver.push(&md.push(piece));
        if woven.is_empty() || sink(&woven) { Flow::Go } else { Flow::Gone }
    })?;
    if !stats.disconnected {
        let rest = weaver.push(&md.finish());
        let tail = frame_tail(&mut weaver, pool, &mut rng, &req.host);
        stats.disconnected = !sink(&rest) || !sink(&tail);
        pool.add(&md.paragraphs, &mut rng);
    }
    Ok((stats, weaver.links))
}
