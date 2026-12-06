//! Turning an HTTP request into slop: prompt construction and generation.

use crate::model::{EOS, Model, State};
use crate::sample::{IM_END, REAL_VOCAB, Sampler};
use anyhow::Result;
use web_time::Instant; // std::time::Instant panics in the browser

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Html,
    Json,
    Text,
    Xml,
    Js,
    Css,
    /// Procedural images (imgslop): PNG (also served for .jpg/.gif/.webp), SVG, favicon.
    Png,
    Svg,
    Icon,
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
            Kind::Png => "image/png",
            Kind::Svg => "image/svg+xml",
            Kind::Icon => "image/x-icon",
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
            Kind::Png => "PNG",
            Kind::Svg => "SVG",
            Kind::Icon => "icon",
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
            Some("png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp") => return Kind::Png,
            Some("svg") => return Kind::Svg,
            Some("ico") => return Kind::Icon,
            Some("html" | "htm" | "php" | "asp" | "aspx" | "jsp") => return Kind::Html,
            _ => {}
        }
        if accept.contains("application/json") && !accept.contains("text/html") { Kind::Json } else { Kind::Html }
    }
}

/// What the model gets to know about a request. Build it with `Req::new`, which keeps only
/// known-good characters, so nothing a client sends can become markup in the page or a
/// control token (`<eos>`, `<|im_end|>`, `</think>`…) in the prompt.
#[derive(Clone, Debug)]
pub struct Req {
    pub method: String,
    /// The URL path only (no query), from the characters `A-Za-z0-9/_.-`.
    pub path: String,
    /// From the characters `A-Za-z0-9.-:`.
    pub host: String,
    /// Page title; derived from the path when absent.
    pub title: Option<String>,
}

/// Keep characters in `ok`; each run of other characters becomes one '-'. At most `max` bytes.
fn allow(s: &str, ok: impl Fn(char) -> bool, max: usize) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if out.len() >= max {
            break;
        }
        if ok(c) {
            out.push(c);
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    out
}

impl Req {
    pub fn new(method: &str, path: &str, host: &str) -> Self {
        let method = if !method.is_empty() && method.len() <= 16 && method.bytes().all(|b| b.is_ascii_uppercase()) { method } else { "GET" };
        let path = allow(path.split('?').next().unwrap_or(""), |c| c.is_ascii_alphanumeric() || "/_.-".contains(c), 200);
        let host = allow(host, |c| c.is_ascii_alphanumeric() || ".-:".contains(c), 100);
        Req {
            method: method.to_string(),
            path: if path.starts_with('/') { path } else { format!("/{path}") },
            host: if host.is_empty() { "example.com".to_string() } else { host },
            title: None,
        }
    }
}

pub struct Params {
    pub max_tokens: usize,
    /// End-of-turn tokens are masked until this many tokens were generated.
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

/// Where a generation may stop for a moment: before the prompt and once per token. The
/// browser build yields to the worker's event loop there, so it hears when the reader left the
/// page (its generation loop is otherwise synchronous); natively nothing waits (`NoPause`).
pub trait Pause {
    /// `Flow::Gone` stops the generation: the reader is gone.
    fn pause(&self) -> impl Future<Output = Flow>;
}

/// Never pauses: native callers, driven by `block_on`.
pub struct NoPause;

impl Pause for NoPause {
    fn pause(&self) -> impl Future<Output = Flow> {
        std::future::ready(Flow::Go)
    }
}

/// Run `f` to completion on this thread. For futures that never wait on anything outside
/// themselves (generation with `NoPause`): they finish on the first poll.
pub fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

/// A prompt: system text, user text and the start of the assistant's reply.
/// `{host}`, `{path}`, `{method}`, `{kind}`, `{title}` are substituted.
pub struct Prompt {
    pub system: &'static str,
    pub user: &'static str,
    pub prefill: &'static str,
    /// Text-only output (Markdown): tokens containing '<' or '>' are masked.
    pub text_only: bool,
}

/// Prompts by variant name. Earlier variants (v1/v2 HTML, LLM-written JSON, titles t1) and
/// their measurements are in RESEARCH_LOG.md and git history.
pub fn prompt_for(variant: &str, kind: Kind) -> Option<Prompt> {
    Some(match (variant, kind) {
        // HTML articles: the model writes Markdown; htmlslop renders it into a page frame.
        ("v3", Kind::Html) => Prompt {
            system: "You are a writer for {host}. You write long, detailed articles in Markdown: an introduction, then \
                     several sections with ## headings, each with paragraphs and bullet lists, and a conclusion. \
                     Write plain Markdown, never HTML.",
            user: "Write the article \"{title}\".",
            prefill: "",
            text_only: true,
        },
        // Titles of related pages (one per line), for link text and URLs; see `Slop::related_titles`.
        ("titles", _) => Prompt {
            system: "You are a writer for {host}.",
            user: "Suggest 12 titles for new articles related to \"{title}\". Each title should be 5 to 10 words. \
                   One title per line.",
            prefill: "1.",
            text_only: true,
        },
        // Short names of connected things (Wikipedia-style link targets); see `Slop::concepts`.
        ("concepts", _) => Prompt {
            system: "You are a writer for {host}.",
            // Concrete kinds only: asking for "people" gave invented names ("Emily Brown") and
            // "ideas" gave abstractions ("Success"); walks sank into those (RESEARCH_LOG step 11).
            user: "Name 12 places, objects, materials, foods, animals, events or inventions mentioned in the \
                   encyclopedia article \"{title}\". Short names only, one to three words each, one per line.",
            prefill: "1.",
            text_only: true,
        },
        // Everything that is neither HTML nor JSON (JSON is procedural: jsonslop).
        ("v3", _) => Prompt {
            system: "You are the web server for {host}. For each request, reply with only the {kind} content of the \
                     response body, with no explanation before or after it.",
            user: "{method} {path}",
            prefill: "",
            text_only: false,
        },
        _ => return None,
    })
}

const SPECIAL: [u32; 7] = [0, 1, 2, 4096, 4097, 4098, 4099];
/// Special tokens other than the two that end generation (`<eos>`, `<|im_end|>`): `<pad>`,
/// `<bos>`, `<|im_start|>`, `<think>`, `</think>`.
const CONTROL: [u32; 5] = [0, 1, 4096, 4098, 4099];

pub struct Slop {
    pub model: Model,
    pub tok: tokenizers::Tokenizer,
    /// Whether each token id's text contains '<' or '>' (masked in text-only output).
    angle: Vec<bool>,
}

impl Slop {
    pub fn new(model: Model, tok: tokenizers::Tokenizer) -> Result<Self> {
        let mut angle = Vec::with_capacity(REAL_VOCAB);
        for id in 0..REAL_VOCAB as u32 {
            let t = tok.decode(&[id], false).map_err(anyhow::Error::msg)?;
            // Special tokens (<|im_end|> etc.) are not text: never masked here.
            angle.push(!SPECIAL.contains(&id) && (t.contains('<') || t.contains('>')));
        }
        Ok(Slop { model, tok, angle })
    }

    pub fn render(variant: &str, req: &Req, kind: Kind) -> Result<(String, String, bool)> {
        let p = prompt_for(variant, kind).ok_or_else(|| anyhow::anyhow!("no prompt variant {variant:?}"))?;
        let title = req.title.clone().unwrap_or_else(|| crate::htmlslop::title_from_path(&req.path));
        let fill = |t: &str| {
            t.replace("{title}", &title)
                .replace("{host}", &req.host)
                .replace("{path}", &req.path)
                .replace("{method}", &req.method)
                .replace("{kind}", kind.name())
        };
        let prefill = p.prefill.to_string();
        let text = format!(
            "<|im_start|>system\n{}\n\n/no_think<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{}",
            fill(p.system),
            fill(p.user),
            prefill
        );
        Ok((text, prefill, p.text_only))
    }

    /// Generate the response body for `req`, passing text pieces to `sink` as they complete
    /// (the prefill first). `sink` returns `Flow::Gone` when the client is gone; so does `pause`.
    pub async fn respond(&self, variant: &str, req: &Req, kind: Kind, p: &Params, pause: &impl Pause, sink: &mut dyn FnMut(&str) -> Flow) -> Result<Stats> {
        let t0 = Instant::now();
        let (prompt, prefill, text_only) = Self::render(variant, req, kind)?;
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
        let mut sampler = Sampler::new(p.temp, p.top_p, p.seed);
        let mut st = State::new();
        if pause.pause().await == Flow::Gone {
            stats.disconnected = true;
            return Ok(stats);
        }
        let mut logits = self.model.forward(&mut st, &ids, false);
        let mut out: Vec<u32> = Vec::new();
        let mut sent = 0usize;
        let mut masked = vec![0.0f32; REAL_VOCAB];
        for step in 0..p.max_tokens {
            masked.copy_from_slice(&logits[..REAL_VOCAB]);
            if text_only {
                for (m, &a) in masked.iter_mut().zip(&self.angle) {
                    if a {
                        *m = f32::NEG_INFINITY;
                    }
                }
            }
            if step < p.min_tokens {
                masked[IM_END as usize] = f32::NEG_INFINITY;
                masked[EOS as usize] = f32::NEG_INFINITY;
            }
            for id in CONTROL {
                masked[id as usize] = f32::NEG_INFINITY; // never text, and not a way to stop
            }
            let next = sampler.sample(&masked);
            if next == IM_END || next == EOS {
                break;
            }
            out.push(next);
            let text = self.tok.decode(&out, false).map_err(anyhow::Error::msg)?;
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
            if pause.pause().await == Flow::Gone {
                stats.disconnected = true;
                break;
            }
            logits = self.model.forward(&mut st, &[next], false);
        }
        stats.tokens = out.len();
        stats.secs = t0.elapsed().as_secs_f64();
        Ok(stats)
    }
}

impl Slop {
    /// Ask the model for titles of pages related to `req.title`; stops after `n` usable ones.
    /// Lines cut off by the token limit are dropped.
    pub async fn related_titles(&self, req: &Req, n: usize, max_tokens: usize, seed: u64, pause: &impl Pause) -> Result<(Vec<String>, Stats)> {
        self.list_with("titles", req, n, max_tokens, seed, pause).await
    }

    /// Short names of people, places, things and ideas connected to `req.title`.
    pub async fn concepts(&self, req: &Req, n: usize, max_tokens: usize, seed: u64, pause: &impl Pause) -> Result<(Vec<String>, Stats)> {
        self.list_with("concepts", req, n, max_tokens, seed, pause).await
    }


    /// Run a one-item-per-line prompt and keep up to `n` usable items (cleaned as concepts for
    /// variants starting with "concepts", else as titles).
    /// Stopped by `pause` (`stats.disconnected`): the items so far.
    pub async fn list_with(&self, variant: &str, req: &Req, n: usize, max_tokens: usize, seed: u64, pause: &impl Pause) -> Result<(Vec<String>, Stats)> {
        let clean = if variant.starts_with("concepts") { crate::titles::clean_concept } else { crate::titles::clean_title };
        let p = Params { max_tokens, min_tokens: 0, temp: 0.8, top_p: 0.95, seed };
        let (mut line, mut out) = (String::new(), Vec::new());
        let stats = self.respond(variant, req, Kind::Text, &p, pause, &mut |piece| {
            for c in piece.chars() {
                if c == '\n' {
                    if let Some(t) = clean(&line) {
                        out.push(t);
                    }
                    line.clear();
                } else {
                    line.push(c);
                }
            }
            if out.len() >= n { Flow::Stop } else { Flow::Go }
        }).await?;
        if stats.tokens < max_tokens && out.len() < n && !stats.disconnected {
            // Ended on its own: the last line is complete.
            out.extend(clean(&line));
        }
        out.truncate(n);
        Ok((out, stats))
    }
}

#[cfg(test)]
mod tests;
