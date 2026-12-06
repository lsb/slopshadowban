//! Procedural JSON slop: valid by construction, deterministic per URL, as fast as the CPU goes.
//!
//! Shape: one big object with many snake_case keys; values are long arrays of silly integers,
//! nested objects, phrases, links to other HTML pages and JSON endpoints (alone and in arrays),
//! booleans, nulls and numbers. Words come from the tokenizer's whole-word tokens, mixed with the
//! words of the requested path so documents look on-topic.

use std::fmt::Write;

/// splitmix64: tiny, fast, good enough for slop.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in lo..=hi.
    pub fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
    pub fn chance(&mut self, p: f64) -> bool {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 * 1.0 < p
    }
    pub fn pick<'a, T>(&mut self, v: &'a [T]) -> &'a T {
        &v[self.next() as usize % v.len()]
    }
}

/// FNV-1a, for seeding from a URL.
pub fn hash(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

pub struct Words {
    pub words: Vec<String>,
}

impl Words {
    /// The built-in list harvested from the model's own prose (scripts/harvest_words.py).
    pub fn builtin() -> Self {
        Self::from_list(include_str!("../assets/words.txt"))
    }

    pub fn from_list(s: &str) -> Self {
        Words { words: s.lines().map(str::trim).filter(|w| !w.is_empty()).map(str::to_string).collect() }
    }
}

pub struct JsonSlop<'a> {
    rng: Rng,
    words: &'a [String],
    /// Link targets: when set (and non-empty), most links are URLs of titles the site has
    /// written. Output then depends on what pages were served before, not only on the URL.
    titles: Option<&'a crate::titles::Titles>,
    topic: Vec<String>,
    out: String,
    target: usize,
}

const SILLY: [i64; 12] = [0, 1, 2, 3, 7, 13, 42, 69, 420, 1337, 9001, 8675309];

impl<'a> JsonSlop<'a> {
    /// `path` seeds the generator and supplies topic words; `target` is roughly the size in bytes.
    pub fn new(words: &'a Words, host: &str, path: &str, target: usize) -> Self {
        let topic: Vec<String> = path
            .split(|c: char| !c.is_ascii_alphabetic())
            .filter(|w| w.len() >= 3 && !matches!(*w, "json" | "html" | "api" | "php" | "www"))
            .map(|w| w.to_ascii_lowercase())
            .collect();
        JsonSlop { rng: Rng::new(hash(host) ^ hash(path).rotate_left(17)), words: &words.words, titles: None, topic, out: String::new(), target }
    }

    pub fn with_titles(mut self, titles: &'a crate::titles::Titles) -> Self {
        self.titles = Some(titles).filter(|t| !t.is_empty());
        self
    }

    /// A title the site has already written, on this document's topic when one matches.
    fn title(&mut self, titles: &crate::titles::Titles) -> Option<String> {
        if !self.topic.is_empty() && self.rng.chance(0.5) {
            let w = self.rng.pick(&self.topic).clone();
            if let Some(t) = titles.about(&w, &mut self.rng) {
                return Some(t);
            }
        }
        titles.pick(&mut self.rng)
    }

    fn word(&mut self) -> String {
        if !self.topic.is_empty() && self.rng.chance(0.25) {
            self.rng.pick(&self.topic).clone()
        } else {
            self.rng.pick(self.words).clone()
        }
    }

    fn key(&mut self) -> String {
        let n = self.rng.range(1, 3);
        (0..n).map(|_| self.word()).collect::<Vec<_>>().join("_")
    }

    fn slug(&mut self) -> String {
        let n = self.rng.range(2, 4);
        (0..n).map(|_| self.word()).collect::<Vec<_>>().join("-")
    }

    fn html_link(&mut self) -> String {
        if let Some(t) = self.titles.and_then(|t| self.title(t)) {
            return crate::titles::html_url(&t);
        }
        let (a, s) = (self.word(), self.slug());
        format!("/{a}/{s}.html")
    }

    fn json_link(&mut self) -> String {
        if let Some(t) = self.titles.and_then(|t| self.title(t)) {
            return crate::titles::json_url(&t);
        }
        let (a, b) = (self.word(), self.slug());
        if self.rng.chance(0.5) { format!("/api/{a}/{b}.json") } else { format!("/data/{a}-{b}.json") }
    }

    /// A chart: of a title the site has written (as for page links), else of a made-up slug.
    fn image_link(&mut self) -> String {
        let svg = self.rng.chance(0.3);
        if let Some(t) = self.titles.and_then(|t| self.title(t)) {
            return crate::titles::image_url(&t, svg);
        }
        let s = self.slug();
        format!("/images/{s}.{}", if svg { "svg" } else { "png" })
    }

    fn int(&mut self) -> i64 {
        match self.rng.range(0, 5) {
            0 => *self.rng.pick(&SILLY),
            1 => self.rng.range(0, 9) as i64,
            2 => self.rng.range(0, 999) as i64,
            3 => self.rng.range(1_000, 99_999_999) as i64,
            4 => -(self.rng.range(1, 99_999) as i64),
            _ => self.rng.range(1_600_000_000, 1_900_000_000) as i64, // timestamp-ish
        }
    }

    fn string(&mut self, s: &str) {
        // Words and slugs are ASCII letters, digits, '-', '_', '/', '.', ' ': nothing to escape.
        self.out.push('"');
        self.out.push_str(s);
        self.out.push('"');
    }

    fn value(&mut self, depth: usize) {
        let full = self.out.len() >= self.target;
        let roll = self.rng.range(0, 99);
        match roll {
            0..=21 => {
                // long array of silly integers
                let n = if full { 3 } else { self.rng.range(8, 120) };
                self.out.push('[');
                for i in 0..n {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    let v = self.int();
                    write!(self.out, "{v}").unwrap();
                }
                self.out.push(']');
            }
            22..=37 if depth < 4 && !full => {
                let k = self.rng.range(4, 14) as usize;
                self.object(depth + 1, k)
            }
            38..=45 => {
                let l = self.html_link();
                self.string(&l)
            }
            46..=49 => {
                let l = self.image_link();
                self.string(&l)
            }
            50..=61 => {
                let l = self.json_link();
                self.string(&l)
            }
            62..=69 => {
                // array of links
                let n = self.rng.range(3, 12);
                self.out.push('[');
                for i in 0..n {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    let l = match self.rng.range(0, 9) {
                        0..=4 => self.html_link(),
                        5..=7 => self.json_link(),
                        _ => self.image_link(),
                    };
                    self.string(&l);
                }
                self.out.push(']');
            }
            70..=79 => {
                let n = self.rng.range(2, 6);
                let phrase = (0..n).map(|_| self.word()).collect::<Vec<_>>().join(" ");
                self.string(&phrase)
            }
            80..=85 => self.out.push_str(if self.rng.chance(0.5) { "true" } else { "false" }),
            86..=88 => self.out.push_str("null"),
            89..=93 if depth < 4 && !full => {
                // array of small objects
                let n = self.rng.range(2, 6);
                self.out.push('[');
                for i in 0..n {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    let k = self.rng.range(3, 7) as usize;
                    self.object(depth + 1, k);
                }
                self.out.push(']');
            }
            _ => {
                let v = self.int();
                write!(self.out, "{v}").unwrap()
            }
        }
    }

    fn object(&mut self, depth: usize, keys: usize) {
        self.out.push('{');
        let mut seen = std::collections::HashSet::new();
        for i in 0..keys {
            let mut k = self.key();
            while !seen.insert(k.clone()) {
                k = self.key();
            }
            if i > 0 {
                self.out.push(',');
            }
            self.out.push_str("\n");
            self.out.push_str(&"  ".repeat(depth + 1));
            self.string(&k);
            self.out.push_str(": ");
            self.value(depth);
        }
        self.out.push('\n');
        self.out.push_str(&"  ".repeat(depth));
        self.out.push('}');
    }

    /// The whole document.
    pub fn generate(mut self) -> String {
        let keys = self.rng.range(30, 80) as usize;
        self.object(0, keys);
        self.out.push('\n');
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_and_deterministic() {
        let words = Words { words: ["alpha", "beta", "gamma", "delta", "slop", "tomato", "yield"].iter().map(|s| s.to_string()).collect() };
        for path in ["/", "/api/v1/users?page=2", "/data/tomato-yields.json", "/x/y/z.json"] {
            let a = JsonSlop::new(&words, "example.com", path, 16_000).generate();
            let b = JsonSlop::new(&words, "example.com", path, 16_000).generate();
            assert_eq!(a, b, "same URL, same document");
            let v: serde_json::Value = serde_json::from_str(&a).expect("valid JSON");
            assert!(v.as_object().unwrap().len() >= 30);
            let titles = crate::titles::Titles::new(10);
            let mut r = Rng::new(0);
            titles.add("Tomato Yields in Small Gardens", &mut r);
            titles.add("The Delta of Slop Rivers", &mut r);
            let c = JsonSlop::new(&words, "example.com", path, 16_000).with_titles(&titles).generate();
            assert_eq!(c, JsonSlop::new(&words, "example.com", path, 16_000).with_titles(&titles).generate());
            serde_json::from_str::<serde_json::Value>(&c).expect("valid JSON");
            assert!(c.contains("tomato-yields-in-small-gardens.html") || c.contains("the-delta-of-slop-rivers.html"));
        }
    }
}
