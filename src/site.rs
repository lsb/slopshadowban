//! One request, one response: shared by the HTTP server (`src/bin/server.rs`) and the browser
//! build (`web/`), so both serve the same site. Which kind of response a path gets is
//! `Kind::of`; JSON, charts and icons come from code (`procedural`), pages and other text
//! from the model (`generate`).

use crate::htmlslop::{PageStats, SnippetPool, render_page};
use crate::imgslop;
use crate::jsonslop::{JsonSlop, Words};
use crate::slop::{Flow, Kind, Params, Pause, Req, Slop};
use crate::titles::{Titles, path_stem};
use bytes::Bytes;

/// Where a request whose page topic fails the topic gate is sent instead (`Site::redirect`).
pub const REDIRECT_TO: &str = "/learn/painting-lessons.html";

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

/// The site's state: the model, and what it has written so far (titles, snippets).
pub struct Site {
    pub slop: Slop,
    pub words: Words,
    pub titles: Titles,
    pub pool: SnippetPool,
    pub cfg: Config,
    /// The site logo, drawn once: `favicon.ico` and `apple-touch-icon*.png`.
    favicon: Bytes,
    touch_icon: Bytes,
}

impl Site {
    pub fn new(slop: Slop, cfg: Config) -> Self {
        Site {
            slop,
            words: Words::builtin(),
            titles: Titles::new(5000),
            pool: SnippetPool::builtin(2000),
            cfg,
            favicon: Bytes::from(imgslop::favicon_ico()),
            touch_icon: Bytes::from(imgslop::logo_png(180)),
        }
    }

    /// Where to send this request instead, if the topic of the page its path names fails the
    /// topic gate (`Slop::topic_passes`): pages, and also JSON, charts and other text, whose
    /// bodies use the path's words. Checked before anything is generated, so a failing title is
    /// never stored and never reaches a prompt. Not checked: index pages (they show a featured
    /// title the site already has), the site's icons, `REDIRECT_TO` itself, and well-known
    /// scanner probes (`probes`: fixed titles, such as `/wp-login.php` → "How Logging In to
    /// WordPress Works").
    pub fn redirect(&self, kind: Kind, req: &Req) -> Option<&'static str> {
        let stem = path_stem(&req.path);
        let icon = kind == Kind::Icon || (kind == Kind::Png && (stem.starts_with("apple-touch-icon") || stem.starts_with("favicon")));
        // Well-known scanner probes have fixed, boring titles (`probes`).
        if icon || req.path.ends_with('/') || req.path == REDIRECT_TO || crate::probes::probe_title(&req.path).is_some() {
            return None;
        }
        (!self.slop.topic_passes(&self.titles.for_path(&req.path))).then_some(REDIRECT_TO)
    }

    /// The body of a procedural response (JSON, chart or icon: valid by construction,
    /// deterministic per URL given the titles so far, no model time) and what it is
    /// ("code" JSON, "chart", "logo"). None: the model writes this kind (`generate`). Callers
    /// ask `redirect` first (the server and the worker do).
    pub fn procedural(&self, kind: Kind, req: &Req) -> Option<(Bytes, &'static str)> {
        let stem = path_stem(&req.path);
        Some(match kind {
            Kind::Icon => (self.favicon.clone(), "logo"),
            Kind::Png if stem.starts_with("apple-touch-icon") || stem.starts_with("favicon") => (self.touch_icon.clone(), "logo"),
            Kind::Png | Kind::Svg => {
                // A chart about the page the slug names.
                let c = imgslop::chart(&self.words, &self.titles, &req.host, &req.path);
                let body = if kind == Kind::Svg { imgslop::render_svg(&c).into_bytes() } else { imgslop::render_png(&c) };
                (Bytes::from(body), "chart")
            }
            Kind::Json => {
                let doc = JsonSlop::new(&self.words, &req.host, &req.path, 16_000).with_titles(&self.titles).generate();
                (Bytes::from(doc), "code")
            }
            _ => return None,
        })
    }

    /// A model-written response, streamed to `sink` (false: the client is gone): an HTML page
    /// (`render_page`) or, for other text kinds, the model's reply to the generic prompt.
    /// Callers ask `redirect` first.
    pub async fn generate(&self, kind: Kind, req: &Req, seed: u64, pause: &impl Pause, sink: &mut dyn FnMut(&str) -> bool) -> anyhow::Result<PageStats> {
        let c = &self.cfg;
        let p = Params { max_tokens: c.max_tokens, min_tokens: c.min_tokens, temp: c.temp, top_p: c.top_p, seed };
        if kind == Kind::Html {
            render_page(&self.slop, &c.variant, req, &p, &self.titles, &self.pool, c.link_rate, pause, sink).await
        } else {
            let p = Params { min_tokens: 0, ..p };
            let s = self.slop.respond(&c.variant, req, kind, &p, pause, &mut |piece| if sink(piece) { Flow::Go } else { Flow::Gone }).await?;
            Ok(PageStats { article: s, ..Default::default() })
        }
    }
}

#[cfg(test)]
mod tests;
