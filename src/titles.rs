//! Page titles: link text and URLs for the slop site.
//!
//! Titles are written by the model at runtime: for each page it lists titles of related articles
//! (`Slop::related_titles`), and the `##` headings it writes are kept too. Every title has one URL,
//! `/{section}/{slug}.html`, so a link's text and the page it leads to agree, and a request for
//! that URL gets the exact title back (from the slug index, or by un-slugging).

use crate::jsonslop::{Rng, hash};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

pub const SECTIONS: &[&str] = &["blog", "guides", "articles", "learn", "topics", "resources", "news", "how-to", "features", "library"];

/// Small words kept lowercase in title case (except first).
const SMALL: &[&str] = &["a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "vs", "with"];

/// Headings that are not titles of anything.
const GENERIC: &[&str] = &["introduction", "conclusion", "overview", "summary", "conclusions", "final thoughts", "references", "background", "key takeaways", "faq", "faqs"];

/// Normalize one line of model output into a title, or reject it.
pub fn clean_title(line: &str) -> Option<String> {
    let norm = line.replace(['\u{2019}', '\u{2018}'], "'").replace(['\u{2013}', '\u{2014}'], "-");
    let mut s = norm.trim();
    // Numbering and bullets: "12. ", "12) ", "- ", "* ", "#"s.
    s = s.trim_start_matches(|c: char| c.is_ascii_digit());
    s = s.trim_start_matches(['.', ')', ':']).trim_start();
    s = s.trim_start_matches(['-', '*', '•', '#']).trim();
    // "Section 2: Foo" -> "Foo"
    if let Some((head, rest)) = s.split_once(':') {
        let h = head.trim().to_ascii_lowercase();
        if (h.starts_with("section") || h.starts_with("part") || h.starts_with("step") || h.starts_with("chapter")) && h.len() <= 12 {
            s = rest.trim();
        }
    }
    let s = s.trim_matches(|c: char| matches!(c, '"' | '*' | '_' | '`' | '\'' | ' ')).trim_end_matches(['.', ':', ',']);
    let words = s.split_whitespace().count();
    let ok = (3..=14).contains(&words)
        && (12..=100).contains(&s.len())
        && s.chars().all(|c| c.is_ascii_alphanumeric() || " -&,:'?!".contains(c))
        && s.chars().next().is_some_and(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        && !GENERIC.contains(&s.to_ascii_lowercase().as_str());
    ok.then(|| s.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// Normalize one line of model output into a short concept name ("Magna Carta"), or reject it.
pub fn clean_concept(line: &str) -> Option<String> {
    let norm = line.replace(['\u{2019}', '\u{2018}'], "'").replace(['\u{2013}', '\u{2014}'], "-");
    let s = norm.trim().trim_start_matches(|c: char| c.is_ascii_digit()).trim_start_matches(['.', ')', ':']);
    let s = s.trim().trim_start_matches(['-', '*', '\u{2022}']).trim();
    let mut s = s.trim_matches(|c: char| matches!(c, '"' | '*' | '_' | '`' | ' '));
    // Models often add a description ("Garden shears for trimming and pruning"): keep the name.
    for cut in [" for ", " with ", " in ", " to ", " and ", " - ", ":", ",", " (", " that ", " which "] {
        if let Some((head, _)) = s.split_once(cut) {
            if !head.trim().is_empty() {
                s = head;
            }
        }
    }
    let s = s.trim().trim_matches(|c: char| matches!(c, '"' | '*' | '_' | '`')).trim_end_matches(['.', ':', ',']);
    let words: Vec<&str> = s.split_whitespace().collect();
    let ok = (1..=4).contains(&words.len())
        && (3..=40).contains(&s.len())
        && s.chars().all(|c| c.is_ascii_alphanumeric() || " -&'".contains(c))
        && s.chars().next().is_some_and(|c| c.is_ascii_alphabetic());
    ok.then(|| {
        let mut c = s.chars();
        let first = c.next().unwrap().to_ascii_uppercase();
        std::iter::once(first).chain(c).collect::<String>().split_whitespace().collect::<Vec<_>>().join(" ")
    })
}

/// Whether a heading is worth keeping as a page title (stricter than list items).
pub fn heading_title(h: &str) -> Option<String> {
    let t = clean_title(h)?;
    (t.split_whitespace().count() >= 4).then_some(t)
}

pub fn slugify(title: &str) -> String {
    let mut s = String::new();
    for w in title.split(|c: char| !c.is_ascii_alphanumeric() && c != '&' && c != '\'') {
        let w = w.replace('\'', "");
        let w = if w == "&" { "and".to_string() } else { w.replace('&', "-and-") };
        if w.is_empty() {
            continue;
        }
        if !s.is_empty() {
            s.push('-');
        }
        s.push_str(&w.to_ascii_lowercase());
    }
    s
}

/// Title case from a slug-ish string: "how-to-grow-tomatoes" -> "How to Grow Tomatoes".
pub fn unslug(stem: &str) -> String {
    let words: Vec<String> = stem
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .enumerate()
        .map(|(i, w)| {
            let lw = w.to_ascii_lowercase();
            if i > 0 && SMALL.contains(&lw.as_str()) {
                lw
            } else {
                let mut c = w.chars();
                c.next().map(|f| f.to_ascii_uppercase().to_string() + c.as_str()).unwrap_or_default()
            }
        })
        .collect();
    if words.is_empty() { "Home".to_string() } else { words.join(" ") }
}

fn section(slug: &str) -> &'static str {
    SECTIONS[(hash(slug) % SECTIONS.len() as u64) as usize]
}

pub fn html_url(title: &str) -> String {
    let slug = slugify(title);
    format!("/{}/{slug}.html", section(&slug))
}

/// The chart for a title: `/images/{slug}.png` or `.svg`.
pub fn image_url(title: &str, svg: bool) -> String {
    format!("/images/{}.{}", slugify(title), if svg { "svg" } else { "png" })
}

/// Two JSON URL shapes, chosen by the slug so each title has one JSON URL too.
pub fn json_url(title: &str) -> String {
    let slug = slugify(title);
    if hash(&slug) & 0x100 == 0 { format!("/data/{slug}.json") } else { format!("/api/{}/{slug}.json", section(&slug)) }
}

/// The last path segment without extension, query or trailing slash.
pub fn path_stem(path: &str) -> &str {
    let p = path.split('?').next().unwrap_or("");
    let seg = p.trim_end_matches('/').rsplit('/').next().unwrap_or("");
    seg.rsplit_once('.').map(|(s, _)| s).unwrap_or(seg)
}

pub fn words_of(title: &str) -> impl Iterator<Item = String> + '_ {
    title.split(|c: char| !c.is_ascii_alphabetic()).filter(|w| w.len() >= 4).map(|w| w.to_ascii_lowercase())
}

/// Whether `title` contains `word` (case-insensitive, whole word).
pub fn mentions(title: &str, word: &str) -> bool {
    title.split(|c: char| !c.is_ascii_alphabetic()).any(|w| w.eq_ignore_ascii_case(word))
}

struct Inner {
    /// Bounded list of titles to link to from anywhere (JSON, pages without related titles).
    list: Vec<String>,
    /// Slug -> index in `list`, for the titles currently in it.
    listed: HashMap<String, u32>,
    /// Word -> indices of the titles in `list` that contain it (kept exact on replacement).
    by_word: HashMap<String, Vec<u32>>,
    /// Recently linked titles (bounded, oldest dropped first), so a link's URL resolves back
    /// to the exact title; older URLs fall back to un-slugging.
    by_slug: HashMap<String, String>,
    slug_order: VecDeque<String>,
    /// Slug -> the concepts the model named for that page (bounded, oldest dropped first), so
    /// the page's chart can be about the same things as the page.
    subjects: HashMap<String, Vec<String>>,
    subject_order: VecDeque<String>,
}

/// Site-wide store of the titles the model has written.
pub struct Titles {
    inner: Mutex<Inner>,
    cap: usize,
    slug_cap: usize,
}

impl Titles {
    pub fn new(cap: usize) -> Self {
        let inner = Inner {
            list: Vec::new(),
            listed: HashMap::new(),
            by_word: HashMap::new(),
            by_slug: HashMap::new(),
            slug_order: VecDeque::new(),
            subjects: HashMap::new(),
            subject_order: VecDeque::new(),
        };
        Titles { inner: Mutex::new(inner), cap, slug_cap: cap * 20 }
    }

    pub fn add(&self, title: &str, rng: &mut Rng) {
        let slug = slugify(title);
        let mut g = self.inner.lock().unwrap();
        if g.listed.contains_key(&slug) {
            return;
        }
        if g.by_slug.insert(slug.clone(), title.to_string()).is_none() {
            g.slug_order.push_back(slug.clone());
            if g.slug_order.len() > self.slug_cap {
                let old = g.slug_order.pop_front().unwrap();
                g.by_slug.remove(&old);
            }
        }
        let i = if g.list.len() < self.cap {
            g.list.push(title.to_string());
            g.list.len() - 1
        } else {
            // Replace a random entry and drop it from the indexes.
            let i = rng.next() as usize % g.list.len();
            let old = std::mem::replace(&mut g.list[i], title.to_string());
            g.listed.remove(&slugify(&old));
            for w in words_of(&old) {
                if let Some(v) = g.by_word.get_mut(&w) {
                    v.retain(|&j| j != i as u32);
                    if v.is_empty() {
                        g.by_word.remove(&w);
                    }
                }
            }
            i
        };
        g.listed.insert(slug, i as u32);
        for w in words_of(title) {
            let v = g.by_word.entry(w).or_default();
            if v.last() != Some(&(i as u32)) {
                v.push(i as u32); // a word repeated in one title is indexed once
            }
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The title for a request path: exact if we ever linked to it, else un-slugged.
    pub fn for_path(&self, path: &str) -> String {
        let stem = path_stem(path);
        if let Some(t) = self.inner.lock().unwrap().by_slug.get(&stem.to_ascii_lowercase()) {
            return t.clone();
        }
        unslug(stem)
    }

    /// Remember what the page titled `title` is about (its concepts).
    pub fn set_subject(&self, title: &str, things: &[String]) {
        let slug = slugify(title);
        let mut g = self.inner.lock().unwrap();
        if g.subjects.insert(slug.clone(), things.to_vec()).is_none() {
            g.subject_order.push_back(slug);
            if g.subject_order.len() > self.cap {
                let old = g.subject_order.pop_front().unwrap();
                g.subjects.remove(&old);
            }
        }
    }

    /// What the page a path names (by its slug) is about: its own concepts if that page was
    /// generated, else its siblings (the other concepts of the latest page that named it as a
    /// concept), else nothing.
    pub fn subject(&self, path: &str) -> Vec<String> {
        let stem = path_stem(path).to_ascii_lowercase();
        let g = self.inner.lock().unwrap();
        if let Some(v) = g.subjects.get(&stem) {
            return v.clone();
        }
        for page in g.subject_order.iter().rev() {
            let v = &g.subjects[page];
            if v.iter().any(|c| slugify(c) == stem) {
                return v.iter().filter(|c| slugify(c) != stem).cloned().collect();
            }
        }
        Vec::new()
    }

    pub fn pick(&self, rng: &mut Rng) -> Option<String> {
        let g = self.inner.lock().unwrap();
        (!g.list.is_empty()).then(|| g.list[rng.next() as usize % g.list.len()].clone())
    }

    /// A stored title containing `word`, if there is one.
    pub fn about(&self, word: &str, rng: &mut Rng) -> Option<String> {
        let w = word.to_ascii_lowercase();
        let g = self.inner.lock().unwrap();
        let v = g.by_word.get(&w)?;
        Some(g.list[v[rng.next() as usize % v.len()] as usize].clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleaning() {
        assert_eq!(clean_title("12. Garden Design Tips & Pro Tricks for Beginners  ").as_deref(), Some("Garden Design Tips & Pro Tricks for Beginners"));
        assert_eq!(clean_title("- \"Baking Tips for Success\"").as_deref(), Some("Baking Tips for Success"));
        assert_eq!(clean_title("## Section 2: Preparing the Soil for Your Garden").as_deref(), Some("Preparing the Soil for Your Garden"));
        assert_eq!(clean_title("Conclusion"), None);
        assert_eq!(clean_title("1"), None);
        assert_eq!(clean_title("2. Strengthen Your Dog\u{2019}s Confidence  ").as_deref(), Some("Strengthen Your Dog's Confidence"));
        assert_eq!(clean_title("<b>Not a title</b>"), None);
        assert_eq!(clean_concept("10. Magna Carta  ").as_deref(), Some("Magna Carta"));
        assert_eq!(clean_concept("3. dry yeast").as_deref(), Some("Dry yeast"));
        assert_eq!(clean_concept("5. Garden shears for trimming and pruning").as_deref(), Some("Garden shears"));
        assert_eq!(clean_concept("Mark Taylor - Editor").as_deref(), Some("Mark Taylor"));
        assert_eq!(clean_concept("Statue of Liberty").as_deref(), Some("Statue of Liberty"));
        assert_eq!(clean_concept("1. **Geographic Diversity Across the Roman Imperial Region**"), None, "too long");
        assert_eq!(clean_concept("Certainly! Here are 12 topics:"), None);
    }

    #[test]
    fn urls_round_trip() {
        let t = Titles::new(10);
        let mut rng = Rng::new(1);
        t.add("Garden Design Tips & Pro Tricks for Beginners", &mut rng);
        t.add("Baking Tips for Success", &mut rng);
        t.add("Baking Tips for Success", &mut rng);
        assert_eq!(t.len(), 2, "dedup by slug");
        let url = html_url("Garden Design Tips & Pro Tricks for Beginners");
        assert!(url.ends_with("/garden-design-tips-and-pro-tricks-for-beginners.html"), "{url}");
        assert_eq!(t.for_path(&url), "Garden Design Tips & Pro Tricks for Beginners");
        assert_eq!(t.for_path(&json_url("Baking Tips for Success")), "Baking Tips for Success");
        assert_eq!(t.for_path("/blog/how-to-grow-tomatoes-in-pots.html"), "How to Grow Tomatoes in Pots");
        assert_eq!(t.for_path("/quarterly-financials.html"), "Quarterly Financials");
        assert_eq!(t.about("baking", &mut rng).as_deref(), Some("Baking Tips for Success"));
        assert_eq!(t.about("zebra", &mut rng), None);
        for i in 0..50 {
            t.add(&format!("Filler Title Number {i}"), &mut rng);
        }
        assert_eq!(t.len(), 10, "bounded");
        assert_eq!(t.for_path(&url), "Garden Design Tips & Pro Tricks for Beginners", "slug index keeps it");
    }

    /// Churn far past both caps: the word index must stay proportional to the list, lookups
    /// must keep finding titles, and the list must never hold the same title twice.
    #[test]
    fn bounded_under_churn() {
        let t = Titles::new(50); // slug cap 1000
        let mut rng = Rng::new(7);
        let title = |i: usize| format!("Notes on Topic{i} and Common Gardening Words");
        for i in 0..20_000 {
            t.add(&title(i), &mut rng);
        }
        let g = t.inner.lock().unwrap();
        let entries: usize = g.by_word.values().map(Vec::len).sum();
        assert!(entries <= 50 * 5, "word index has {entries} entries for a 50-title list");
        assert!(g.by_slug.len() <= 1000, "slug index has {} entries", g.by_slug.len());
        drop(g);
        let hits = (0..200).filter(|_| t.about("gardening", &mut rng).is_some()).count();
        assert_eq!(hits, 200, "every lookup of a word all titles share finds one");
        // Re-adding titles still in the list must not duplicate them.
        let listed: Vec<String> = t.inner.lock().unwrap().list.clone();
        for s in &listed {
            t.add(s, &mut rng);
        }
        let mut now: Vec<String> = t.inner.lock().unwrap().list.clone();
        now.sort();
        now.dedup();
        assert_eq!(now.len(), 50, "list holds duplicates");
    }
}
