//! HTML slop: the server frames the page; the model writes the prose; a streaming "link
//! weaver" turns words of that prose into links to more slop (HTML pages and JSON files), and
//! the server closes the page with link lists.

use crate::jsonslop::{Rng, Words, hash};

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

    fn topical(&mut self) -> String {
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
