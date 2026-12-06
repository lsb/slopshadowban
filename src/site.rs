//! One request, one response: shared by the HTTP server (`src/bin/server.rs`) and the browser
//! build (`web/`), so both serve the same site. Which kind of response a path gets is
//! `Kind::of`; JSON, charts and icons come from code (`procedural`), pages and other text
//! from the model (`generate`).
//!
//! The site is stateless: a response depends only on its request (method, path, host and the
//! referring page), fixed built-in data (word list, the cast of default titles, fonts), the
//! model, and, for model-written responses, the sampling seed. Nothing one request sees or
//! writes is kept for another, so no response says anything about earlier requests, in its
//! content or in its timing. `Site` holds only constants.

use crate::htmlslop::{PageStats, render_page};
use crate::imgslop;
use crate::jsonslop::{JsonSlop, Words};
use crate::slop::{Flow, Kind, Params, Pause, Req, Slop};
use crate::titles::{is_index, page_title, path_stem};
use bytes::Bytes;

/// Generation settings (the server's command-line defaults).
pub struct Config {
    pub max_tokens: usize,
    /// End-of-turn is masked until this many article tokens.
    pub min_tokens: usize,
    pub temp: f32,
    pub top_p: f32,
    /// Prompt variant (`slop::prompt_for`).
    pub variant: String,
    /// Share of article words woven into links.
    pub link_rate: f64,
}

impl Default for Config {
    fn default() -> Self {
        Config { max_tokens: 1024, min_tokens: 400, temp: 0.7, top_p: 0.9, variant: "v3".into(), link_rate: 0.12 }
    }
}

/// The site: the model, the word list, settings and the logo. Constants only.
pub struct Site {
    pub slop: Slop,
    pub words: Words,
    pub cfg: Config,
    /// The site logo, drawn once: `favicon.ico` and `apple-touch-icon*.png`.
    favicon: Bytes,
    touch_icon: Bytes,
}

/// Whether a path of this kind is the site logo rather than a chart.
fn is_logo(kind: Kind, path: &str) -> bool {
    let stem = path_stem(path);
    kind == Kind::Icon || (kind == Kind::Png && (stem.starts_with("apple-touch-icon") || stem.starts_with("favicon")))
}

/// Pages whose titles are fixed data rather than taken from the request, so the topic gate
/// needn't judge them: index pages (a title of the cast) and well-known scanner probes
/// (`probes`: `/wp-login.php` → "How Logging In to WordPress Works").
fn fixed_title(path: &str) -> bool {
    is_index(path) || crate::probes::probe_title(path).is_some()
}

/// Where a request about `title` (which failed the topic gate) is sent instead: the URL of the
/// same kind (page, JSON or chart) for the cast title it is most easily misread as
/// (`misread`): "Battle of the Somme" → "How a Car Battery Works". Every cast title passes
/// the gate, so a redirect never leads to another.
pub fn misread_location(kind: Kind, title: &str, path: &str) -> String {
    let t = crate::misread::misread(title, path);
    match kind {
        Kind::Json => crate::titles::json_url(t),
        Kind::Png | Kind::Svg => crate::titles::image_url(t, kind == Kind::Svg),
        _ => crate::titles::html_url(t),
    }
}

impl Site {
    pub fn new(slop: Slop, cfg: Config) -> Self {
        Site { slop, words: Words::builtin(), cfg, favicon: Bytes::from(imgslop::favicon_ico()), touch_icon: Bytes::from(imgslop::logo_png(180)) }
    }

    /// The topic gate (`Slop::topic_passes`) on a request, before anything is generated for it:
    /// `Err(location)` if the topic of the page its path names fails (pages, and also JSON,
    /// charts and other text, whose bodies use the path's words), a light page it can be
    /// misread as (`misread_location`); else the request to answer,
    /// without its referer if the referring page's title fails (a hostile `Referer` is ignored,
    /// never put into a prompt or a page). Callers pass only admitted requests to `procedural`
    /// and `generate`. Not checked: titles that are fixed data (`fixed_title`) and the site's icons.
    pub fn admit(&self, kind: Kind, req: &Req) -> Result<Req, String> {
        let title = page_title(&req.host, &req.path);
        if !is_logo(kind, &req.path) && !fixed_title(&req.path) && !self.slop.topic_passes(&title) {
            return Err(misread_location(kind, &title, &req.path));
        }
        // A chart URL can spell series names (`titles::chart_url`); they reach the chart, so
        // each must pass too. The site's own pages only spell names that already passed.
        if let Some((_, names)) = crate::titles::chart_names(&req.path).filter(|_| matches!(kind, Kind::Png | Kind::Svg)) {
            if let Some(bad) = names.iter().find(|n| !self.slop.topic_passes(n)) {
                return Err(misread_location(kind, &format!("{title} {bad}"), &req.path));
            }
        }
        Ok(self.gate_referer(req))
    }

    /// `req`, without its referer if the referring page's title fails the topic gate.
    pub fn gate_referer(&self, req: &Req) -> Req {
        let mut req = req.clone();
        if req.referer.as_deref().is_some_and(|r| !fixed_title(r) && !self.slop.topic_passes(&page_title(&req.host, r))) {
            req.referer = None;
        }
        req
    }

    /// The title of the page an admitted request came from, if any.
    pub fn context(req: &Req) -> Option<String> {
        req.referer.as_deref().map(|r| page_title(&req.host, r))
    }

    /// The body of a procedural response (JSON, chart or icon: valid by construction,
    /// deterministic per URL and referer, no model time) and what it is ("code" JSON, "chart",
    /// "logo"). None: the model writes this kind (`generate`). `req` comes from `admit`.
    pub fn procedural(&self, kind: Kind, req: &Req) -> Option<(Bytes, &'static str)> {
        if let Some(c) = self.chart(kind, req) {
            let body = if kind == Kind::Svg { imgslop::render_svg(&c).into_bytes() } else { imgslop::render_png(&c) };
            return Some((Bytes::from(body), "chart"));
        }
        Some(match kind {
            Kind::Icon => (self.favicon.clone(), "logo"),
            Kind::Png => (self.touch_icon.clone(), "logo"),
            Kind::Json => {
                let doc = JsonSlop::new(&self.words, &req.host, &req.path, 16_000).with_context(Self::context(req).as_deref()).generate();
                (Bytes::from(doc), "code")
            }
            _ => return None,
        })
    }

    /// The chart an image request gets (about the page its slug names), or None: not an
    /// image, or the logo. `req` comes from `admit`.
    pub fn chart(&self, kind: Kind, req: &Req) -> Option<imgslop::Chart> {
        (matches!(kind, Kind::Png | Kind::Svg) && !is_logo(kind, &req.path))
            .then(|| imgslop::chart(&self.words, &req.host, &req.path, Self::context(req).as_deref()))
    }

    /// A model-written response, streamed to `sink` (false: the client is gone): an HTML page
    /// (`render_page`) or, for other text kinds, the model's reply to the generic prompt.
    /// `req` comes from `admit`.
    pub async fn generate(&self, kind: Kind, req: &Req, seed: u64, pause: &impl Pause, sink: &mut dyn FnMut(&str) -> bool) -> anyhow::Result<PageStats> {
        let c = &self.cfg;
        let p = Params { max_tokens: c.max_tokens, min_tokens: c.min_tokens, temp: c.temp, top_p: c.top_p, seed };
        if kind == Kind::Html {
            render_page(&self.slop, &c.variant, req, &p, c.link_rate, pause, sink).await
        } else {
            let p = Params { min_tokens: 0, ..p };
            let s = self.slop.respond(&c.variant, req, kind, &p, pause, &mut |piece| if sink(piece) { Flow::Go } else { Flow::Gone }).await?;
            Ok(PageStats { article: s, ..Default::default() })
        }
    }
}

#[cfg(test)]
mod tests;
