//! Turning an HTTP request into slop: prompt construction and (constrained) generation.

use crate::json::JsonState;
use crate::model::{EOS, Model, State};
use crate::sample::{IM_END, REAL_VOCAB, Sampler};
use anyhow::Result;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Html,
    Json,
    Text,
    Xml,
    Js,
    Css,
}

impl Kind {
    pub fn content_type(self) -> &'static str {
        match self {
            Kind::Html => "text/html; charset=utf-8",
            Kind::Json => "application/json",
            Kind::Text => "text/plain; charset=utf-8",
            Kind::Xml => "application/xml",
            Kind::Js => "application/javascript",
            Kind::Css => "text/css",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Html => "HTML",
            Kind::Json => "JSON",
            Kind::Text => "plain text",
            Kind::Xml => "XML",
            Kind::Js => "JavaScript",
            Kind::Css => "CSS",
        }
    }

    /// From the path extension, then the Accept header; default HTML.
    pub fn of(path: &str, accept: &str) -> Kind {
        let last = path.split('?').next().unwrap_or("").rsplit('/').next().unwrap_or("");
        let ext = last.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
        match ext.as_deref() {
            Some("json") => return Kind::Json,
            Some("xml" | "rss") => return Kind::Xml,
            Some("txt" | "env" | "ini" | "cfg" | "conf" | "log" | "yml" | "yaml") => return Kind::Text,
            Some("js") => return Kind::Js,
            Some("css") => return Kind::Css,
            Some("html" | "htm" | "php" | "asp" | "aspx" | "jsp") => return Kind::Html,
            _ => {}
        }
        if accept.contains("application/json") && !accept.contains("text/html") { Kind::Json } else { Kind::Html }
    }
}

/// What the model gets to know about a request.
#[derive(Clone, Debug)]
pub struct Req {
    pub method: String,
    /// path and query
    pub path: String,
    pub host: String,
    pub body: String,
    /// Page title; derived from the path when absent.
    pub title: Option<String>,
}

pub struct Params {
    pub max_tokens: usize,
    /// End-of-turn tokens are masked until this many tokens were generated (non-JSON).
    pub min_tokens: usize,
    pub temp: f32,
    pub top_p: f32,
    pub seed: u64,
}

#[derive(Debug, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub tokens: usize,
    pub secs: f64,
    pub disconnected: bool,
    /// For JSON: characters the server appended to close the document at the token limit.
    pub completed_chars: usize,
}

/// What the output sink wants after a piece of text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Go,
    /// Stop generating (e.g. the page is complete).
    Stop,
    /// The client is gone.
    Gone,
}

/// A prompt variant: system text, user text and the start of the assistant's reply.
/// `{host}`, `{path}`, `{method}`, `{kind}`, `{body}`, `{title}` are substituted; a prefill
/// of `{head}` is the server-written page head (`htmlslop::page_head`).
pub struct Prompt {
    pub system: &'static str,
    pub user: &'static str,
    pub prefill: &'static str,
    /// Text-only output (Markdown): tokens containing '<' or '>' are masked.
    pub text_only: bool,
}

pub fn prompt_for(variant: &str, kind: Kind) -> Option<Prompt> {
    Some(match (variant, kind) {
        ("v1" | "v2" | "v3", Kind::Json) => Prompt {
            system: "You write the JSON API of {host}. Every response is one large JSON object with many keys, \
                     nested objects, long arrays of integers, and URLs of related pages (like \"/reports/annual-summary.html\") \
                     and related JSON files (like \"/api/stats/daily.json\").",
            user: "{method} {path}",
            prefill: "{\n  \"",
            text_only: false,
        },
        ("v1", Kind::Html) => Prompt {
            system: "You write the web pages of {host}. Every page is a long, detailed article with a title, headings and \
                     many paragraphs. Pages link generously: every paragraph contains links to other pages on the site \
                     (like <a href=\"/garden/tomato-care.html\">tomato care</a>) and to JSON data files \
                     (like <a href=\"/data/tomato-yields.json\">yield data</a>).",
            user: "Write the HTML page at {path}",
            prefill: "<!DOCTYPE html>\n<html>\n<head>\n<title>",
            text_only: false,
        },
        ("v2", Kind::Html) => Prompt {
            system: "You write the web pages of {host}. Every page is a long, detailed article: many paragraphs, \
                     several <h2> sections, lists, and plenty of specifics.",
            user: "Write the HTML page titled \"{title}\" at {path}",
            prefill: "{head}",
            text_only: false,
        },
        ("v3", Kind::Html) => Prompt {
            system: "You are a writer for {host}. You write long, detailed articles in Markdown: an introduction, then \
                     several sections with ## headings, each with paragraphs and bullet lists, and a conclusion. \
                     Write plain Markdown, never HTML.",
            user: "Write the article \"{title}\".",
            prefill: "",
            text_only: true,
        },
        // Titles of related pages (one per line), for link text and URLs; see `Slop::related_titles`.
        // t1 refused sometimes ("as an editor I don't have the ability to search for websites").
        ("titles" | "titles-t1", _) if variant == "titles-t1" => Prompt {
            system: "You are an editor for {host}.",
            user: "List 12 titles of other articles on a website that has an article called \"{title}\". \
                   One title per line, no numbering.",
            prefill: "",
            text_only: true,
        },
        ("titles" | "titles-t2", _) => Prompt {
            system: "You are a writer for {host}.",
            user: "Suggest 12 titles for new articles related to \"{title}\". Each title should be 5 to 10 words. \
                   One title per line.",
            prefill: "1.",
            text_only: true,
        },
        ("v1" | "v2" | "v3", _) => Prompt {
            system: "You are the web server for {host}. For each request, reply with only the {kind} content of the \
                     response body, with no explanation before or after it.",
            user: "{method} {path}",
            prefill: "",
            text_only: false,
        },
        _ => return None,
    })
}

/// Keep clients from injecting ChatML control tokens (`<|im_start|>` etc.) into the prompt.
pub fn defang(s: &str) -> String {
    s.replace("<|", "<\u{200B}|").replace("|>", "|\u{200B}>")
}

pub struct Slop {
    pub model: Model,
    pub tok: tokenizers::Tokenizer,
    /// Text of each token id when it is plain printable ASCII (allowed inside JSON), else None.
    ascii: Vec<Option<String>>,
    /// Text of each non-special token id (lossy for partial UTF-8 tokens).
    texts: Vec<Option<String>>,
}

const SPECIAL: [u32; 7] = [0, 1, 2, 4096, 4097, 4098, 4099];

impl Slop {
    pub fn new(model: Model, tok: tokenizers::Tokenizer) -> Result<Self> {
        let mut ascii = Vec::with_capacity(REAL_VOCAB);
        let mut texts = Vec::with_capacity(REAL_VOCAB);
        for id in 0..REAL_VOCAB as u32 {
            let t = if SPECIAL.contains(&id) { String::new() } else { tok.decode(&[id], false).map_err(anyhow::Error::msg)? };
            texts.push(if t.is_empty() { None } else { Some(t.clone()) });
            ascii.push(if !t.is_empty() && t.bytes().all(|b| (0x20..=0x7e).contains(&b) || b == b'\n' || b == b'\t') {
                Some(t)
            } else {
                None
            });
        }
        Ok(Slop { model, tok, ascii, texts })
    }

    pub fn render(&self, variant: &str, req: &Req, kind: Kind) -> Result<(String, String, bool)> {
        let p = prompt_for(variant, kind).ok_or_else(|| anyhow::anyhow!("no prompt variant {variant:?}"))?;
        let title = req.title.clone().unwrap_or_else(|| crate::htmlslop::title_from_path(&req.path));
        let fill = |t: &str| {
            t.replace("{title}", &title)
                .replace("{host}", &req.host)
                .replace("{path}", &req.path)
                .replace("{method}", &req.method)
                .replace("{kind}", kind.name())
                .replace("{body}", &req.body)
        };
        let prefill = if p.prefill == "{head}" { crate::htmlslop::page_head(&title) } else { p.prefill.to_string() };
        let text = format!(
            "<|im_start|>system\n{}\n\n/no_think<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{}",
            defang(&fill(p.system)),
            defang(&fill(p.user)),
            prefill
        );
        Ok((text, prefill, p.text_only))
    }

    /// Generate the response body for `req`, passing text pieces to `sink` as they complete
    /// (the prefill first). `sink` returns false when the client is gone.
    pub fn respond(&self, variant: &str, req: &Req, kind: Kind, p: &Params, sink: &mut dyn FnMut(&str) -> Flow) -> Result<Stats> {
        let t0 = Instant::now();
        let (prompt, prefill, text_only) = self.render(variant, req, kind)?;
        let mut ids = self.tok.encode(prompt, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
        let budget = self.model.max_context.saturating_sub(p.max_tokens).max(64);
        if ids.len() > budget {
            ids.drain(..ids.len() - budget);
        }
        let mut stats = Stats { prompt_tokens: ids.len(), ..Default::default() };
        if !prefill.is_empty() {
            match sink(&prefill) {
                Flow::Go => {}
                Flow::Stop => return Ok(stats),
                Flow::Gone => {
                    stats.disconnected = true;
                    return Ok(stats);
                }
            }
        }
        let mut json = (kind == Kind::Json).then(|| {
            let mut s = JsonState::default();
            assert!(s.feed_str(&prefill), "JSON prefill must be a valid prefix");
            s
        });
        let mut sampler = Sampler::new(p.temp, p.top_p, p.seed);
        let mut st = State::new();
        let mut logits = self.model.forward(&mut st, &ids, false);
        let mut out: Vec<u32> = Vec::new();
        let mut sent = 0usize;
        let mut masked = vec![0.0f32; REAL_VOCAB];
        let mut recent = String::new();
        for step in 0..p.max_tokens {
            masked.copy_from_slice(&logits[..REAL_VOCAB]);
            if let Some(js) = &json {
                for (id, m) in masked.iter_mut().enumerate() {
                    let ok = match &self.ascii[id] {
                        Some(t) => {
                            let mut s = *js;
                            s.feed_str(t)
                        }
                        None => false,
                    };
                    if !ok {
                        *m = f32::NEG_INFINITY;
                    }
                }
            } else if text_only {
                for (id, m) in masked.iter_mut().enumerate() {
                    if self.texts[id].as_ref().is_some_and(|t| t.contains('<') || t.contains('>')) {
                        *m = f32::NEG_INFINITY;
                    }
                }
                if step < p.min_tokens {
                    masked[IM_END as usize] = f32::NEG_INFINITY;
                    masked[EOS as usize] = f32::NEG_INFINITY;
                }
            } else if step < p.min_tokens {
                masked[IM_END as usize] = f32::NEG_INFINITY;
                masked[EOS as usize] = f32::NEG_INFINITY;
                if kind == Kind::Html {
                    // The page may not end yet: ban tokens that would start `</body` or `</html`.
                    for (id, m) in masked.iter_mut().enumerate() {
                        if let Some(t) = &self.texts[id] {
                            // short prefixes, so the model can't route around with </bodies>, </htmLink>
                            if completes(&recent, t, "</bo") || completes(&recent, t, "</ht") {
                                *m = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
            }
            let next = sampler.sample(&masked);
            if next == IM_END || next == EOS {
                break;
            }
            out.push(next);
            if let Some(js) = &mut json {
                js.feed_str(self.ascii[next as usize].as_deref().unwrap_or(""));
            }
            let text = self.tok.decode(&out, false).map_err(anyhow::Error::msg)?;
            recent.clear();
            let n = text.chars().count();
            recent.extend(text.chars().skip(n.saturating_sub(16)));
            if !text.ends_with('\u{FFFD}') && text.len() > sent {
                let flow = sink(&text[sent..]);
                sent = text.len();
                match flow {
                    Flow::Go => {}
                    Flow::Stop => break,
                    Flow::Gone => {
                        stats.disconnected = true;
                        break;
                    }
                }
            }
            if json.as_ref().is_some_and(|j| j.is_done()) {
                break;
            }
            logits = self.model.forward(&mut st, &[next], false);
        }
        stats.tokens = out.len();
        if let Some(js) = &json {
            if !js.is_done() && !stats.disconnected {
                let tail = js.completion();
                stats.completed_chars = tail.len();
                sink(&tail);
            }
        }
        stats.secs = t0.elapsed().as_secs_f64();
        Ok(stats)
    }
}

impl Slop {
    /// Ask the model for titles of pages related to `req.title`; stops after `n` usable ones.
    /// Lines cut off by the token limit are dropped.
    pub fn related_titles(&self, req: &Req, n: usize, max_tokens: usize, seed: u64) -> Result<(Vec<String>, Stats)> {
        self.related_titles_with("titles", req, n, max_tokens, seed)
    }

    pub fn related_titles_with(&self, variant: &str, req: &Req, n: usize, max_tokens: usize, seed: u64) -> Result<(Vec<String>, Stats)> {
        let p = Params { max_tokens, min_tokens: 0, temp: 0.8, top_p: 0.95, seed };
        let (mut line, mut out) = (String::new(), Vec::new());
        let debug = std::env::var_os("KLM_DEBUG_TITLES").is_some();
        let mut stats = self.respond(variant, req, Kind::Text, &p, &mut |piece| {
            if debug {
                eprint!("{piece}");
            }
            for c in piece.chars() {
                if c == '\n' {
                    if let Some(t) = crate::titles::clean_title(&line) {
                        out.push(t);
                    }
                    line.clear();
                } else {
                    line.push(c);
                }
            }
            if out.len() >= n { Flow::Stop } else { Flow::Go }
        })?;
        if stats.tokens < max_tokens && out.len() < n {
            // Ended on its own: the last line is complete.
            out.extend(crate::titles::clean_title(&line));
        }
        out.truncate(n);
        stats.completed_chars = 0;
        Ok((out, stats))
    }
}

/// Whether appending `tok` to text ending in `tail` would produce `pat` somewhere in the
/// appended part (including spanning the boundary).
pub fn completes(tail: &str, tok: &str, pat: &str) -> bool {
    if tok.contains(pat) {
        return true;
    }
    // pat split as pat[..k] at the end of tail and pat[k..] at the start of tok
    (1..pat.len()).any(|k| pat.is_char_boundary(k) && tail.ends_with(&pat[..k]) && tok.starts_with(&pat[k..]))
}

#[cfg(test)]
mod tests {
    use super::completes;

    #[test]
    fn completes_patterns() {
        assert!(completes("a>\n</b", "ody", "</body"));
        assert!(completes("a>\n</b", "ody>", "</body"));
        assert!(completes("x", "</body>", "</body"));
        assert!(completes("<", "/body", "</body"));
        assert!(!completes("</b", "od", "</body"));
        assert!(!completes("</p>", "body", "</body"));
    }
}
