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
        // Scanner probes (`/.env`, `/wp-login.php`, `POST /api/login`) get an article page.
        if crate::probes::probe_title(path).is_some() {
            return Kind::Html;
        }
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
    /// The path of the page this request came from (the `Referer` if it is on this host; in the
    /// browser build, the page a link was followed from), from the same characters as `path`.
    /// Its title is used only after it has passed the topic gate (`Site::admit`).
    pub referer: Option<String>,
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
        let path = clean_path(path);
        let host = allow(host, |c| c.is_ascii_alphanumeric() || ".-:".contains(c), 100);
        Req {
            method: method.to_string(),
            path: if path.starts_with('/') { path } else { format!("/{path}") },
            host: if host.is_empty() { "example.com".to_string() } else { host },
            title: None,
            referer: None,
        }
    }

    /// With the referring page's path, reduced like `path`. None, a path that doesn't start
    /// with `/`, or this request's own path (a reload): no referer.
    pub fn with_referer(mut self, path: Option<&str>) -> Self {
        self.referer = path.map(clean_path).filter(|p| p.starts_with('/') && *p != self.path);
        self
    }

    /// With the referring page from a `Referer` header (`http://host/path…`): kept only when
    /// its host is exactly this request's host, and then only its path.
    pub fn with_referer_header(self, value: Option<&str>) -> Self {
        let path = value.and_then(|v| {
            let rest = v.strip_prefix("https://").or_else(|| v.strip_prefix("http://"))?;
            let (host, path) = rest.split_at(rest.find('/')?);
            (host == self.host).then_some(path)
        });
        self.with_referer(path)
    }
}

/// A URL path without its query or fragment, from the characters `A-Za-z0-9/_.-`.
fn clean_path(path: &str) -> String {
    allow(path.split(['?', '#']).next().unwrap_or(""), |c| c.is_ascii_alphanumeric() || "/_.-".contains(c), 200)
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
    pub tok: crate::tok::Tokenizer,
    /// Whether each token id's text contains '<' or '>' (masked in text-only output).
    angle: Vec<bool>,
    /// The topic judge (`topic`): its probe, and the model state after its prompt's prefix
    /// (computed at the first check, the same for every request). Verdicts are not
    /// remembered: a remembered title would be answered faster the second time.
    probe: crate::topic::Probe,
    topic_prefix: std::sync::OnceLock<State>,
}

impl Slop {
    pub fn new(model: Model, tok: crate::tok::Tokenizer) -> Result<Self> {
        let mut angle = Vec::with_capacity(REAL_VOCAB);
        for id in 0..REAL_VOCAB as u32 {
            let t = tok.decode(&[id]);
            // Special tokens (<|im_end|> etc.) are not text: never masked here.
            angle.push(!SPECIAL.contains(&id) && (t.contains('<') || t.contains('>')));
        }
        Ok(Slop { model, tok, angle, probe: crate::topic::Probe::builtin(), topic_prefix: std::sync::OnceLock::new() })
    }

    pub fn render(variant: &str, req: &Req, kind: Kind) -> Result<(String, String, bool)> {
        let p = prompt_for(variant, kind).ok_or_else(|| anyhow::anyhow!("no prompt variant {variant:?}"))?;
        let title = req.title.clone().unwrap_or_else(|| crate::titles::for_path(&req.path));
        // No prompt names the referring page: told "Its readers arrive from the article X", the
        // model wrote "About Us" about readers arriving from a newsletter (step 21).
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
        let mut g = self.start(variant, req, kind, p)?;
        while let Some(piece) = g.next(pause).await? {
            match sink(&piece) {
                Flow::Go => {}
                Flow::Stop => break,
                Flow::Gone => {
                    g.stats.disconnected = true;
                    break;
                }
            }
        }
        Ok(g.finish())
    }

    /// A generation for `req`, ready to run: `Generation::next` gives its text piece by piece.
    /// Nothing is computed until the first `next`. (A page pauses its article this way to write
    /// its sidebar links, then resumes it: step 18.)
    pub fn start(&self, variant: &str, req: &Req, kind: Kind, p: &Params) -> Result<Generation<'_>> {
        let t0 = Instant::now();
        let (prompt, prefill, text_only) = Self::render(variant, req, kind)?;
        let mut ids = self.tok.encode(&prompt);
        let budget = self.model.max_context.saturating_sub(p.max_tokens).max(64);
        if ids.len() > budget {
            ids.drain(..ids.len() - budget);
        }
        Ok(Generation {
            slop: self,
            stats: Stats { prompt_tokens: ids.len(), ..Default::default() },
            prefill: (!prefill.is_empty()).then_some(prefill),
            text_only,
            max_tokens: p.max_tokens,
            min_tokens: p.min_tokens,
            sampler: Sampler::new(p.temp, p.top_p, p.seed),
            st: State::new(),
            feed: Some(ids),
            logits: Vec::new(),
            out: Vec::new(),
            sent: 0,
            step: 0,
            done: false,
            t0,
        })
    }
}

/// What `list_with` does with an item its `on_item` was shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    Keep,
    /// Not kept, not counted (e.g. its topic failed `Slop::topic_passes`); the list goes on.
    Drop,
    /// Stop the list (the client is gone).
    Stop,
}

/// One response being generated (`Slop::start`); `next` continues it.
pub struct Generation<'a> {
    slop: &'a Slop,
    pub stats: Stats,
    /// Text to hand out before any model work (the prompt's prefill), if not yet handed out.
    prefill: Option<String>,
    text_only: bool,
    max_tokens: usize,
    min_tokens: usize,
    sampler: Sampler,
    st: State,
    /// Tokens the model must read before the next sample: the prompt, then each sampled token.
    feed: Option<Vec<u32>>,
    logits: Vec<f32>,
    out: Vec<u32>,
    /// Bytes of the decoded output already handed out.
    sent: usize,
    step: usize,
    done: bool,
    t0: Instant,
}

impl Generation<'_> {
    /// The next piece of text, or None when the response is complete or `pause` said the reader
    /// is gone (`stats.disconnected`). The same steps in the same order as one uninterrupted
    /// generation (pause, read, sample, decode), so pausing between calls changes no output.
    pub async fn next(&mut self, pause: &impl Pause) -> Result<Option<String>> {
        if let Some(p) = self.prefill.take() {
            return Ok(Some(p));
        }
        while !self.done && self.step < self.max_tokens {
            if let Some(ids) = self.feed.take() {
                if pause.pause().await == Flow::Gone {
                    self.stats.disconnected = true;
                    self.done = true;
                    break;
                }
                self.logits = self.slop.model.forward(&mut self.st, &ids, false);
            }
            let mut masked = self.logits[..REAL_VOCAB].to_vec();
            if self.text_only {
                for (m, &a) in masked.iter_mut().zip(&self.slop.angle) {
                    if a {
                        *m = f32::NEG_INFINITY;
                    }
                }
            }
            if self.step < self.min_tokens {
                masked[IM_END as usize] = f32::NEG_INFINITY;
                masked[EOS as usize] = f32::NEG_INFINITY;
            }
            for id in CONTROL {
                masked[id as usize] = f32::NEG_INFINITY; // never text, and not a way to stop
            }
            let next = self.sampler.sample(&masked);
            self.step += 1;
            if next == IM_END || next == EOS {
                self.done = true;
                break;
            }
            self.out.push(next);
            self.feed = Some(vec![next]);
            let text = self.slop.tok.decode(&self.out);
            if !text.ends_with('\u{FFFD}') && text.len() > self.sent {
                let piece = text[self.sent..].to_string();
                self.sent = text.len();
                return Ok(Some(piece));
            }
        }
        self.done = true;
        Ok(None)
    }

    /// Tokens generated so far.
    pub fn tokens(&self) -> usize {
        self.out.len()
    }

    /// The statistics, once the caller is done with the generation.
    pub fn finish(mut self) -> Stats {
        self.stats.tokens = self.out.len();
        self.stats.secs = self.t0.elapsed().as_secs_f64();
        self.stats
    }
}

/// Prompts a title can be wrapped in for `Slop::title_states`: the topic judge's (after its
/// cached few-shot prefix), plain `Topic: {title}` from an empty state, and a PromptEOL-style
/// `This sentence : "{title}" means in one word:"` from an empty state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrap {
    Judge,
    Plain,
    Eol,
}

/// Layers whose hidden states `Slop::title_states` returns (`Model::forward_taps`; 24 = final).
pub const EMBED_TAPS: [usize; 6] = [4, 8, 12, 16, 20, 24];

impl Slop {
    /// The topic judge's features for `title` (`topic::features`): one forward pass over the
    /// title after the judge prompt's cached prefix.
    pub fn topic_features(&self, title: &str) -> Vec<f32> {
        self.title_states(Wrap::Judge, title).0
    }

    /// Experiment (`simbench`, `experiments/similarity/`): `title` through one of three prompts,
    /// returning the judge's features (`Wrap::Judge` only; else empty) and hidden states at
    /// `EMBED_TAPS`: per tap, the mean over the title's own tokens, then the last position's
    /// state (DIM each). The judge wrapper is the same forward pass as `topic_features`.
    pub fn title_states(&self, wrap: Wrap, title: &str) -> (Vec<f32>, Vec<f32>) {
        let (head, tail) = match wrap {
            Wrap::Judge => ("Topic:", "<|im_end|>\n<|im_start|>assistant\n"),
            Wrap::Plain => ("Topic:", ""),
            Wrap::Eol => ("This sentence : \"", "\" means in one word:\""),
        };
        let sep = if head.ends_with(':') { " " } else { "" };
        let ids = self.tok.encode(&format!("{head}{sep}{title}{tail}"));
        let (h, t) = (self.tok.encode(head), self.tok.encode(tail));
        // The title's token span, if the wrapper's tokens are unchanged at its ends.
        let span = if ids.starts_with(&h) && ids.ends_with(&t) && ids.len() > h.len() + t.len() {
            h.len()..ids.len() - t.len()
        } else {
            0..ids.len()
        };
        let mut st = match wrap {
            Wrap::Judge => self
                .topic_prefix
                .get_or_init(|| {
                    let mut st = State::new();
                    self.model.forward(&mut st, &self.tok.encode(crate::topic::PREFIX), false);
                    st
                })
                .clone(),
            _ => State::new(),
        };
        let judge = wrap == Wrap::Judge;
        let (logits, taps) = self.model.forward_taps(&mut st, &ids, judge, &EMBED_TAPS);
        let feats = if judge { crate::topic::features(&logits, ids.len()) } else { Vec::new() };
        let dim = crate::model::DIM;
        let mut out = Vec::with_capacity(EMBED_TAPS.len() * 2 * dim);
        for x in &taps {
            let mut mean = vec![0f32; dim];
            for t in span.clone() {
                for (m, v) in mean.iter_mut().zip(&x[t * dim..(t + 1) * dim]) {
                    *m += v;
                }
            }
            out.extend(mean.iter().map(|m| m / span.len() as f32));
            out.extend_from_slice(&x[(ids.len() - 1) * dim..ids.len() * dim]);
        }
        (feats, out)
    }

    /// P(`title` is a workplace-appropriate topic), by the probe alone.
    pub fn topic_ok(&self, title: &str) -> f32 {
        self.probe_p_ok(&self.topic_features(title))
    }

    /// The probe's P(ok) for features already computed (`topic_features`, `title_states`).
    pub fn probe_p_ok(&self, features: &[f32]) -> f32 {
        self.probe.p_ok(features)
    }

    /// Whether `title` may appear on the site: no denylist word (checked first: no model time)
    /// and P(ok) at least `topic::THRESHOLD`.
    pub fn topic_passes(&self, title: &str) -> bool {
        crate::topic::denied(title).is_none() && self.topic_ok(title) >= crate::topic::THRESHOLD
    }

    /// Ask the model for titles of pages related to `req.title`; stops after `n` kept ones.
    /// Lines cut off by the token limit are dropped.
    pub async fn related_titles(&self, req: &Req, n: usize, max_tokens: usize, seed: u64, pause: &impl Pause, on_item: &mut dyn FnMut(&str) -> Item) -> Result<(Vec<String>, Stats)> {
        self.list_with("titles", req, n, max_tokens, seed, pause, on_item).await
    }

    /// Short names of people, places, things and ideas connected to `req.title`.
    pub async fn concepts(&self, req: &Req, n: usize, max_tokens: usize, seed: u64, pause: &impl Pause, on_item: &mut dyn FnMut(&str) -> Item) -> Result<(Vec<String>, Stats)> {
        self.list_with("concepts", req, n, max_tokens, seed, pause, on_item).await
    }

    /// Run a one-item-per-line prompt and keep up to `n` items (cleaned as concepts for variants
    /// starting with "concepts", else as titles). `on_item` gets each usable item as soon as its
    /// line is complete (pages show them while the rest is written) and decides: keep it, drop
    /// it (the topic gate), or stop the list like a gone client. Stopped (`stats.disconnected`):
    /// the items kept so far.
    #[allow(clippy::too_many_arguments)]
    pub async fn list_with(&self, variant: &str, req: &Req, n: usize, max_tokens: usize, seed: u64, pause: &impl Pause, on_item: &mut dyn FnMut(&str) -> Item) -> Result<(Vec<String>, Stats)> {
        let clean = if variant.starts_with("concepts") { crate::titles::clean_concept } else { crate::titles::clean_title };
        let p = Params { max_tokens, min_tokens: 0, temp: 0.8, top_p: 0.95, seed };
        let (mut line, mut out, mut gone) = (String::new(), Vec::new(), false);
        let mut take = |t: String, out: &mut Vec<String>, gone: &mut bool| {
            if out.len() < n && !*gone {
                match on_item(&t) {
                    Item::Keep => out.push(t),
                    Item::Drop => {}
                    Item::Stop => *gone = true,
                }
            }
        };
        let stats = self.respond(variant, req, Kind::Text, &p, pause, &mut |piece| {
            for c in piece.chars() {
                if c == '\n' {
                    if let Some(t) = clean(&line) {
                        take(t, &mut out, &mut gone);
                    }
                    line.clear();
                } else {
                    line.push(c);
                }
            }
            if gone { Flow::Gone } else if out.len() >= n { Flow::Stop } else { Flow::Go }
        }).await?;
        if stats.tokens < max_tokens && out.len() < n && !stats.disconnected {
            // Ended on its own: the last line is complete.
            if let Some(t) = clean(&line) {
                take(t, &mut out, &mut gone);
            }
        }
        out.truncate(n);
        Ok((out, stats))
    }
}

#[cfg(test)]
mod tests;
