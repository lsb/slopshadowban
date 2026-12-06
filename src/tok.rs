//! The model's tokenizer, read from its `tokenizer.json`: byte-level BPE (GPT-2 byte alphabet,
//! ranked merges), text split first on the special tokens and then by the GPT-4-style pattern
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
//!
//! Why not the `tokenizers` crate: with its regex engines and Unicode tables it was ~2.4 MB of
//! wasm (a module with only it: load, encode, decode), most of the 4.5 MB browser build, for one
//! fixed pattern and a 4096-token BPE. This is the same
//! algorithm, and gives the same ids and text as `tokenizers` 0.23 with this file: the tests
//! compare both on real and random text, and the character classes against `regex` for every
//! code point. Only what this file uses is supported (`from_str` rejects other settings).

use anyhow::{Context, Result, bail};
use std::collections::{BinaryHeap, HashMap};
use std::str::FromStr;
use unicode_general_category::{GeneralCategory as G, get_general_category};

pub struct Tokenizer {
    /// Id of each byte (as its byte-level character), if in the vocabulary.
    byte_id: [Option<u32>; 256],
    /// (left id, right id) → (rank, merged id).
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special tokens: (text, id), matched in the input before anything else.
    special: Vec<(String, u32)>,
    /// What each id decodes to (bytes); `None`: not a token (skipped, as `tokenizers` does).
    bytes: Vec<Option<Vec<u8>>>,
}

/// GPT-2's byte → character map: printable bytes map to themselves, the rest to U+0100.. in order.
fn byte_chars() -> [char; 256] {
    let printable = |b: u8| (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
    let mut out = ['\0'; 256];
    let mut n = 0;
    for b in 0..=255u8 {
        out[b as usize] = if printable(b) {
            b as char
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    out
}

impl FromStr for Tokenizer {
    type Err = anyhow::Error;

    fn from_str(json: &str) -> Result<Self> {
        let j: serde_json::Value = serde_json::from_str(json).context("tokenizer.json")?;
        let m = &j["model"];
        let expect = |what: &str, ok: bool| if ok { Ok(()) } else { Err(anyhow::anyhow!("tokenizer.json: unsupported {what}")) };
        expect("model", m["type"] == "BPE" && m["dropout"].is_null() && m["unk_token"].is_null() && m["byte_fallback"] != true && m["ignore_merges"] != true)?;
        expect("model affixes", m["continuing_subword_prefix"].is_null() && m["end_of_word_suffix"].is_null())?;
        expect("normalizer", j["normalizer"].is_null())?;
        expect("post_processor", j["post_processor"].is_null())?;
        expect("decoder", j["decoder"]["type"] == "ByteLevel")?;
        let pre = &j["pre_tokenizer"]["pretokenizers"];
        expect(
            "pre_tokenizer",
            j["pre_tokenizer"]["type"] == "Sequence"
                && pre[0]["type"] == "Split"
                && pre[0]["pattern"]["Regex"] == PATTERN
                && pre[0]["behavior"] == "Isolated"
                && pre[0]["invert"] == false
                && pre[1]["type"] == "ByteLevel"
                && pre[1]["add_prefix_space"] == false
                && pre[1]["use_regex"] == false
                && pre.as_array().is_some_and(|a| a.len() == 2),
        )?;

        let vocab: HashMap<String, u32> = serde_json::from_value(m["vocab"].clone()).context("vocab")?;
        let chars = byte_chars();
        let byte_id = std::array::from_fn(|b| vocab.get(chars[b].to_string().as_str()).copied());
        let mut merges = HashMap::new();
        for (rank, mg) in m["merges"].as_array().context("merges")?.iter().enumerate() {
            let (a, b) = match mg {
                serde_json::Value::Array(p) if p.len() == 2 => (p[0].as_str().context("merge")?, p[1].as_str().context("merge")?),
                serde_json::Value::String(s) => s.split_once(' ').context("merge")?,
                _ => bail!("tokenizer.json: merge {mg}"),
            };
            let id = |t: &str| vocab.get(t).copied().with_context(|| format!("merge token {t:?} not in vocab"));
            merges.insert((id(a)?, id(b)?), (rank as u32, id(&format!("{a}{b}"))?));
        }

        // Decoding: the byte-level characters back to bytes; a token with any other character
        // decodes to its own UTF-8 (the `tokenizers` ByteLevel decoder's rule).
        let mut char_byte = HashMap::new();
        for (b, &c) in chars.iter().enumerate() {
            char_byte.insert(c, b as u8);
        }
        let to_bytes = |t: &str| t.chars().map(|c| char_byte.get(&c).copied()).collect::<Option<Vec<u8>>>().unwrap_or_else(|| t.as_bytes().to_vec());
        let mut bytes: Vec<Option<Vec<u8>>> = Vec::new();
        let mut set = |id: u32, t: &str| {
            if bytes.len() <= id as usize {
                bytes.resize(id as usize + 1, None);
            }
            bytes[id as usize] = Some(to_bytes(t));
        };
        for (t, &id) in &vocab {
            set(id, t);
        }
        let mut special = Vec::new();
        for a in j["added_tokens"].as_array().context("added_tokens")? {
            let (t, id) = (a["content"].as_str().context("added token")?, a["id"].as_u64().context("added token id")? as u32);
            expect("added token", a["special"] == true && a["normalized"] == false && a["lstrip"] == false && a["rstrip"] == false && a["single_word"] == false && !t.is_empty())?;
            set(id, t);
            special.push((t.to_string(), id));
        }
        Ok(Tokenizer { byte_id, merges, special, bytes })
    }
}

/// The split pattern this module implements (`split`), as written in tokenizer.json.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn is_letter(c: char) -> bool {
    matches!(get_general_category(c), G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter)
}

fn is_number(c: char) -> bool {
    matches!(get_general_category(c), G::DecimalNumber | G::LetterNumber | G::OtherNumber)
}

/// `\s`: Unicode White_Space, which `char::is_whitespace` is.
fn is_space(c: char) -> bool {
    c.is_whitespace()
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// `c` matches the letter `l` case-insensitively (Unicode simple case folding: ſ is an s).
fn fold_eq(c: char, l: char) -> bool {
    c.to_ascii_lowercase() == l || (l == 's' && c == 'ſ')
}

/// End (char index) of the pattern's match at `i`: the leftmost-first alternative, with the
/// backtracking a Perl-style engine does. Every character starts a match.
fn match_at(cs: &[char], i: usize) -> usize {
    let n = cs.len();
    let c = cs[i];
    let run = |from: usize, f: &dyn Fn(char) -> bool| from + cs[from..].iter().take_while(|&&c| f(c)).count();
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if c == '\'' && i + 1 < n {
        let c1 = cs[i + 1];
        if ['s', 't', 'm', 'd'].iter().any(|&l| fold_eq(c1, l)) {
            return i + 2;
        }
        if i + 2 < n && [('r', 'e'), ('v', 'e'), ('l', 'l')].iter().any(|&(a, b)| fold_eq(c1, a) && fold_eq(cs[i + 2], b)) {
            return i + 3;
        }
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+
    if is_letter(c) {
        return run(i, &is_letter);
    }
    if !is_newline(c) && !is_number(c) && i + 1 < n && is_letter(cs[i + 1]) {
        return run(i + 1, &is_letter);
    }
    // \p{N}
    if is_number(c) {
        return i + 1;
    }
    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    let other = |c: char| !is_space(c) && !is_letter(c) && !is_number(c);
    let k = if c == ' ' { i + 1 } else { i };
    if k < n && other(cs[k]) {
        return run(run(k, &other), &is_newline);
    }
    // c is whitespace here. \s*[\r\n]+ : up to the run's last newline.
    let e = run(i, &is_space);
    if let Some(q) = (i..e).rev().find(|&q| is_newline(cs[q])) {
        return q + 1;
    }
    // \s+(?!\S) : the run, but leave its last space to the next match when one follows; else \s+
    if e < n && e - i >= 2 { e - 1 } else { e }
}

/// The pattern's matches, in order; together they are all of `s`.
pub(crate) fn split(s: &str) -> Vec<&str> {
    let (cs, at): (Vec<char>, Vec<usize>) = s.char_indices().map(|(b, c)| (c, b)).unzip();
    let byte = |i: usize| if i < at.len() { at[i] } else { s.len() };
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let j = match_at(&cs, i);
        out.push(&s[byte(i)..byte(j)]);
        i = j;
    }
    out
}

impl Tokenizer {
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        std::fs::read_to_string(path).with_context(|| format!("{}", path.display()))?.parse()
    }

    /// Token ids of `text`; special tokens written in it (`<|im_start|>`…) become their ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        // The leftmost special token, the longest one there.
        while let Some((at, len, id)) = self.special.iter().filter_map(|(t, id)| rest.find(t.as_str()).map(|at| (at, t.len(), *id))).min_by_key(|&(at, len, _)| (at, std::cmp::Reverse(len))) {
            self.encode_plain(&rest[..at], &mut ids);
            ids.push(id);
            rest = &rest[at + len..];
        }
        self.encode_plain(rest, &mut ids);
        ids
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) {
        for piece in split(text) {
            self.bpe(piece.as_bytes(), ids);
        }
    }

    /// Byte-level BPE of one piece: repeatedly merge the adjacent pair of lowest rank (leftmost
    /// first), as `tokenizers`' `Word::merge_all` does (its queue, stale-entry rule and all).
    fn bpe(&self, piece: &[u8], ids: &mut Vec<u32>) {
        #[derive(Clone, Copy)]
        struct Sym {
            id: u32,
            prev: isize,
            next: isize,
            gone: bool,
        }
        let mut s: Vec<Sym> = Vec::with_capacity(piece.len());
        for &b in piece {
            if let Some(id) = self.byte_id[b as usize] {
                let k = s.len() as isize;
                if let Some(last) = s.last_mut() {
                    last.next = k;
                }
                s.push(Sym { id, prev: k - 1, next: -1, gone: false });
            }
        }
        // Min-heap on (rank, position): (rank, pos, merged id).
        let mut queue: BinaryHeap<std::cmp::Reverse<(u32, usize, u32)>> = BinaryHeap::with_capacity(s.len());
        for p in 0..s.len().saturating_sub(1) {
            if let Some(&(rank, new)) = self.merges.get(&(s[p].id, s[p + 1].id)) {
                queue.push(std::cmp::Reverse((rank, p, new)));
            }
        }
        while let Some(std::cmp::Reverse((_, p, new))) = queue.pop() {
            if s[p].gone || s[p].next == -1 {
                continue;
            }
            let r = s[p].next as usize;
            // Skip entries made stale by an earlier merge.
            if self.merges.get(&(s[p].id, s[r].id)).is_none_or(|&(_, id)| id != new) {
                continue;
            }
            s[p].id = new;
            s[p].next = s[r].next;
            s[r].gone = true;
            if s[r].next >= 0 {
                let n = s[r].next as usize;
                s[n].prev = p as isize;
            }
            if s[p].prev >= 0 {
                let q = s[p].prev as usize;
                if let Some(&(rank, id)) = self.merges.get(&(s[q].id, s[p].id)) {
                    queue.push(std::cmp::Reverse((rank, q, id)));
                }
            }
            if s[p].next >= 0 {
                let n = s[p].next as usize;
                if let Some(&(rank, id)) = self.merges.get(&(s[p].id, s[n].id)) {
                    queue.push(std::cmp::Reverse((rank, p, id)));
                }
            }
        }
        ids.extend(s.iter().filter(|x| !x.gone).map(|x| x.id));
    }

    /// The text of `ids` (special tokens included; ids that are no token skipped); invalid
    /// UTF-8 (a character cut between tokens) becomes U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = Vec::new();
        for &id in ids {
            if let Some(Some(t)) = self.bytes.get(id as usize) {
                b.extend_from_slice(t);
            }
        }
        String::from_utf8_lossy(&b).into_owned()
    }
}

#[cfg(test)]
mod tests;
