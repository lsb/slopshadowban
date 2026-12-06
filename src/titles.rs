//! Page titles: link text and URLs for the slop site. Everything here is a pure function of its
//! arguments: the site keeps no record of what it has served (`site`).
//!
//! Titles are written by the model at runtime: for each page it lists titles of related articles
//! (`Slop::related_titles`) and concepts, and the `##` headings it writes are kept too. Every
//! title has one URL, `/{section}/{slug}.html`, and the slug spells the title closely enough that
//! un-slugging it gives the title back (`for_path`), so a link's text and the page it leads to
//! agree without the site remembering anything. Pages with no title of their own (index pages)
//! and link lists that need more targets use the rotating cast (`cast`): fixed light titles.

use crate::jsonslop::{Rng, hash};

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

/// The URL slug of a title: words joined by `-`; `&` becomes "and", apostrophes go; a colon
/// becomes `--`. Words are lowercased unless they have a capital after their first letter
/// ("API", "WordPress", "iPhone"), so that `unslug` can give them back as written.
pub fn slugify(title: &str) -> String {
    let parts: Vec<String> = title.split(':').map(slug_part).filter(|s| !s.is_empty()).collect();
    parts.join("--")
}

fn slug_part(title: &str) -> String {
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
        if w.chars().skip(1).any(|c| c.is_ascii_uppercase()) {
            s.push_str(&w);
        } else {
            s.push_str(&w.to_ascii_lowercase());
        }
    }
    s
}

/// Title case from a slug-ish string: "how-to-grow-tomatoes" -> "How to Grow Tomatoes",
/// "wordpress-basics--the-API" -> "Wordpress Basics: The API". The inverse of `slugify` for
/// titles in title case without other punctuation.
pub fn unslug(stem: &str) -> String {
    let parts: Vec<String> = stem.split("--").map(unslug_part).filter(|p| !p.is_empty()).collect();
    if parts.is_empty() { "Home".to_string() } else { parts.join(": ") }
}

fn unslug_part(stem: &str) -> String {
    let words: Vec<String> = stem
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .enumerate()
        .map(|(i, w)| {
            let lw = w.to_ascii_lowercase();
            if w.chars().skip(1).any(|c| c.is_ascii_uppercase()) {
                w.to_string() // as written ("API", "iPhone")
            } else if i > 0 && SMALL.contains(&lw.as_str()) {
                lw
            } else {
                let mut c = w.chars();
                c.next().map(|f| f.to_ascii_uppercase().to_string() + c.as_str()).unwrap_or_default()
            }
        })
        .collect();
    words.join(" ")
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

/// Most series names a chart URL spells (`chart_url`): each costs a topic check per request.
pub const CHART_NAMES: usize = 4;

/// The chart for a title whose series are named `names`, spelled in the URL so the chart
/// needs no stored state: `/images/{title-slug}/{name-slug}_{name-slug}….png`. Slugs never
/// contain `_`. With no names, `image_url`.
pub fn chart_url(title: &str, names: &[String], svg: bool) -> String {
    let names: Vec<String> = names.iter().map(|n| slugify(n)).filter(|s| !s.is_empty()).take(CHART_NAMES).collect();
    if names.is_empty() {
        return image_url(title, svg);
    }
    format!("/images/{}/{}.{}", slugify(title), names.join("_"), if svg { "svg" } else { "png" })
}

/// For a chart URL that spells its series names (`chart_url`): the title's slug and the names
/// (at most `CHART_NAMES`).
pub fn chart_names(path: &str) -> Option<(&str, Vec<String>)> {
    let rest = path.split('?').next()?.strip_prefix("/images/")?;
    let (slug, last) = rest.split_once('/')?;
    if slug.is_empty() || last.contains('/') {
        return None;
    }
    let stem = last.rsplit_once('.').map_or(last, |(s, _)| s);
    let names: Vec<String> = stem.split('_').filter(|s| s.chars().any(|c| c.is_ascii_alphanumeric())).take(CHART_NAMES).map(unslug).collect();
    (!names.is_empty()).then_some((slug, names))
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

/// The title of the page at `path`, from the path alone: a scanner probe's fixed title
/// (`probes`), else the un-slugged last segment (for a chart that spells its series names,
/// `chart_url`, the segment before them).
pub fn for_path(path: &str) -> String {
    match crate::probes::probe_title(path) {
        Some(t) => t.to_string(),
        None => unslug(chart_names(path).map_or_else(|| path_stem(path), |(slug, _)| slug)),
    }
}

/// Whether `path` is an index page (`/`, `/learn/`): a "featured article" page (`page_title`).
/// A probe with a trailing slash (`/wp-admin/`) is a page of its own.
pub fn is_index(path: &str) -> bool {
    path.ends_with('/') && crate::probes::probe_title(path).is_none()
}

/// The title the page at `path` on `host` shows: for an index page, its featured article, a
/// title of the cast chosen by host and path (titled "Home"/"Learn", the model wrote about
/// houses and about learning, and random walks drained into them; step 11); else `for_path`.
pub fn page_title(host: &str, path: &str) -> String {
    if is_index(path) {
        let c = cast();
        c[(hash(host).rotate_left(23) ^ hash(path)) as usize % c.len()].to_string()
    } else {
        for_path(path)
    }
}

/// The rotating cast: about 100 fixed light titles (`assets/defaults.txt`), for pages without a
/// title of their own and for link targets beyond the page's own (`LinkWeaver::topical`, JSON).
/// Each one round-trips through its URL and passes the topic gate (tests).
pub fn cast() -> &'static [&'static str] {
    static CAST: std::sync::LazyLock<Vec<&'static str>> = std::sync::LazyLock::new(|| {
        include_str!("../assets/defaults.txt").lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect()
    });
    &CAST
}

/// A title of the cast.
pub fn cast_pick(rng: &mut Rng) -> &'static str {
    rng.pick(cast())
}

/// A title of the cast that contains `word`, if any does.
pub fn cast_about(word: &str, rng: &mut Rng) -> Option<&'static str> {
    let hits: Vec<&'static str> = cast().iter().copied().filter(|t| mentions(t, word)).collect();
    (!hits.is_empty()).then(|| *rng.pick(&hits))
}

#[cfg(test)]
mod tests;
