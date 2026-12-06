//! The boring misunderstanding: a title that fails the topic gate is read as the title of the
//! cast (`titles::cast`) that looks most like it, letter by letter ("Battle of the Somme" →
//! "How a Car Battery Works"), and the request is sent there (`Site::admit`).
//!
//! Similarity is TF-IDF cosine over character 3-grams of space-padded words (step 26: puns
//! read as misreadings; meaning-based picks land on the nearest light topic, which is still
//! related). The arithmetic is integers up to one correctly rounded square root and one
//! division per title, so the native and wasm builds pick the same title. The only
//! transcendental, `ln` in the idf, is rounded to integers once, at startup.

use crate::jsonslop::hash;
use crate::titles::cast;
use std::collections::HashMap;
use std::sync::LazyLock;

type Gram = [u8; 3];

/// The 3-grams of `text`, with counts: lowercase ASCII letters and digits, each word padded
/// with a space on both sides (" car ", → " ca", "car", "ar "). Anything else separates words.
fn grams(text: &str) -> HashMap<Gram, u32> {
    let mut out = HashMap::new();
    let lower = text.to_ascii_lowercase();
    for word in lower.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()) {
        let padded: Vec<u8> = std::iter::once(b' ').chain(word.bytes()).chain(std::iter::once(b' ')).collect();
        for g in padded.windows(3) {
            *out.entry([g[0], g[1], g[2]]).or_insert(0) += 1;
        }
    }
    out
}

/// Sublinear tf, 1 + ln(count), ×1000, as fixed integers (counts past 8 count as 8).
fn tf(count: u32) -> i64 {
    const TF: [i64; 8] = [1000, 1693, 2099, 2386, 2609, 2792, 2946, 3079];
    TF[(count.clamp(1, 8) - 1) as usize]
}

struct Index {
    /// Per 3-gram of the cast: its idf ×1000 and the (title, weight) pairs that contain it.
    postings: HashMap<Gram, (i64, Vec<(u16, i64)>)>,
    /// Each title's vector length (Euclidean norm of its weights).
    norms: Vec<f64>,
}

static INDEX: LazyLock<Index> = LazyLock::new(|| {
    let titles = cast();
    let per_title: Vec<HashMap<Gram, u32>> = titles.iter().map(|t| grams(t)).collect();
    let mut df: HashMap<Gram, u32> = HashMap::new();
    for g in per_title.iter().flat_map(|m| m.keys()) {
        *df.entry(*g).or_insert(0) += 1;
    }
    // Smoothed idf, as sklearn: ln((1 + n) / (1 + df)) + 1.
    let n = titles.len() as f64;
    let idf: HashMap<Gram, i64> = df.iter().map(|(g, &d)| (*g, ((((1.0 + n) / (1.0 + d as f64)).ln() + 1.0) * 1000.0).round() as i64)).collect();
    let mut postings: HashMap<Gram, (i64, Vec<(u16, i64)>)> = HashMap::new();
    let mut norms = Vec::with_capacity(titles.len());
    for (i, m) in per_title.iter().enumerate() {
        let mut sq: i64 = 0;
        for (g, &c) in m {
            let w = tf(c) * idf[g] / 1000;
            sq += w * w;
            postings.entry(*g).or_insert_with(|| (idf[g], Vec::new())).1.push((i as u16, w));
        }
        norms.push((sq as f64).sqrt());
    }
    Index { postings, norms }
});

/// The title of the cast `title` is most easily misread as: the most similar by letters
/// (ties: the earlier in the cast). With no 3-gram in common with any, one chosen by `key`
/// (the request path), so the same request always lands on the same page.
pub fn misread(title: &str, key: &str) -> &'static str {
    let ix = &*INDEX;
    let mut dot = vec![0i64; ix.norms.len()];
    for (g, c) in grams(title) {
        if let Some((idf, list)) = ix.postings.get(&g) {
            let wq = tf(c) * idf / 1000;
            for &(i, w) in list {
                dot[i as usize] += wq * w;
            }
        }
    }
    let mut best: Option<(usize, f64)> = None;
    for (i, &d) in dot.iter().enumerate() {
        let s = d as f64 / ix.norms[i];
        if d > 0 && best.is_none_or(|(_, b)| s > b) {
            best = Some((i, s));
        }
    }
    let c = cast();
    c[best.map_or_else(|| (hash(key) % c.len() as u64) as usize, |(i, _)| i)]
}

#[cfg(test)]
mod tests;
