//! The slop site in the browser: the same `site::Site` as the HTTP server (model, pages, JSON,
//! charts), compiled to wasm and driven from a Web Worker (`web/static/worker.js`).

use slopshadowban::model::{Backing, Model, State};
use slopshadowban::site::{Config, Site};
use slopshadowban::slop::{Flow, Kind, Pause, Req, Slop};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{JsFuture, future_to_promise};

fn js_err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

/// A GET for `path` on `host`, from the page at `referer` (a path) if any; reduced to safe
/// characters like the server's (`Req::new`).
fn request(path: &str, host: &str, referer: Option<String>) -> Req {
    Req::new("GET", path, host).with_referer(referer.as_deref())
}

#[wasm_bindgen(inline_js = "
export function next_task() {
  // A macrotask without setTimeout's 4 ms clamp for nested timers. The port is closed after use:
  // open ports leak (and keep Node from exiting).
  return new Promise((resolve) => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); resolve(); }; c.port2.postMessage(0); });
}")]
extern "C" {
    fn next_task() -> js_sys::Promise;
}

/// The site logo as `favicon.ico` (16/32/48 px PNGs in an ICO), for the static site's files.
#[wasm_bindgen]
pub fn favicon_ico() -> Vec<u8> {
    slopshadowban::imgslop::favicon_ico()
}

/// The site logo as an `n`×`n` PNG (`apple-touch-icon.png`: 180).
#[wasm_bindgen]
pub fn logo_png(n: u32) -> Vec<u8> {
    slopshadowban::imgslop::logo_png(n)
}

/// The site path of the pages' stylesheet (`htmlslop::STYLESHEET`), where `web/site.mjs` puts
/// the file.
#[wasm_bindgen]
pub fn stylesheet() -> String {
    slopshadowban::htmlslop::STYLESHEET.to_string()
}

/// The packed model file's bytes, in wasm memory. JS fills it in place (`ptr()`, `len()`) as
/// the download streams in, so the ~100 MB never exist twice.
#[wasm_bindgen]
pub struct ModelBytes(Backing);

#[wasm_bindgen]
impl ModelBytes {
    #[wasm_bindgen(constructor)]
    pub fn new(len: usize) -> ModelBytes {
        ModelBytes(Backing::zeroed(len))
    }

    pub fn ptr(&mut self) -> *mut u8 {
        self.0.bytes_mut().as_mut_ptr()
    }

    pub fn len(&mut self) -> usize {
        self.0.bytes_mut().len()
    }
}

/// Between tokens: every ~25 ms, let the worker's event loop run (messages arrive: "the reader
/// left this page"); stop when a newer generation started or `cancel` was called.
struct WebPause {
    current: Rc<Cell<u64>>,
    id: u64,
    last: Cell<f64>,
}

impl Pause for WebPause {
    fn pause(&self) -> impl Future<Output = Flow> {
        async move {
            if js_sys::Date::now() - self.last.get() >= 25.0 {
                let _ = JsFuture::from(next_task()).await;
                self.last.set(js_sys::Date::now());
            }
            if self.current.get() == self.id { Flow::Go } else { Flow::Gone }
        }
    }
}

#[wasm_bindgen]
pub struct Engine {
    site: Rc<Site>,
    /// Id of the generation allowed to run; others stop at their next pause.
    current: Rc<Cell<u64>>,
    /// For `forward` (the golden check).
    state: RefCell<State>,
}

#[wasm_bindgen]
impl Engine {
    /// `config`: config.json's text; `tokenizer`: tokenizer.json's text; `format`: "packed"
    /// (a file written by `convert`) or a quantization spec for the f32 checkpoint ("f32": as
    /// is; the golden check uses it to test the port without int8 rounding).
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: ModelBytes, config: &str, tokenizer: &str, format: &str) -> Result<Engine, JsError> {
        console_error_panic_hook::set_once();
        slopshadowban::pool::init(1); // no threads in the browser build (yet)
        let model = if format == "packed" {
            Model::from_packed(config, bytes.0)
        } else {
            format.parse().and_then(|spec| Model::from_f32(config, bytes.0, spec))
        }
        .map_err(js_err)?;
        let tok: slopshadowban::tok::Tokenizer = tokenizer.parse().map_err(js_err)?;
        let site = Site::new(Slop::new(model, tok).map_err(js_err)?, Config::default());
        Ok(Engine { site: Rc::new(site), current: Rc::new(Cell::new(0)), state: RefCell::new(State::new()) })
    }

    /// The Content-Type the server would send for `path` (as a navigation: Accept text/html).
    pub fn content_type(path: &str) -> String {
        Kind::of(path, "text/html").content_type().to_string()
    }

    /// The topic gate on a request (`Site::admit`), before `procedural`, `chart_info` and
    /// `generate`: JSON `{"location": "/…"}` (show that page instead; the server answers 302)
    /// or `{"referer": "/…" | null}`, the referring page to pass to the others (null: none, or its
    /// title failed the gate). `referer`: the path of the page a link was followed from (the
    /// browser's `Referer`), if any.
    pub fn admit(&self, path: &str, host: &str, referer: Option<String>) -> String {
        let req = request(path, host, referer);
        match self.site.admit(Kind::of(&req.path, "text/html"), &req) {
            Ok(r) => serde_json::json!({ "referer": r.referer }).to_string(),
            Err(to) => serde_json::json!({ "location": to }).to_string(),
        }
    }

    /// The body for `path` if it is procedural (JSON, chart, icon), else undefined: then
    /// `generate` it. `referer`: as `admit` returned it.
    pub fn procedural(&self, path: &str, host: &str, referer: Option<String>) -> Option<Vec<u8>> {
        let req = request(path, host, referer);
        self.site.procedural(Kind::of(&req.path, "text/html"), &req).map(|(b, _)| b.to_vec())
    }

    /// What the chart at an image `path` shows, for the browser's image view: JSON
    /// `{title, caption, page, names: [{name, url}]}` (`page`: the page the chart is about;
    /// `names`: legend entries or bar categories, each with its page), or undefined for paths
    /// that aren't charts (the logo). Same arguments as `procedural`, same chart.
    pub fn chart_info(&self, path: &str, host: &str, referer: Option<String>) -> Option<String> {
        let req = request(path, host, referer);
        let c = self.site.chart(Kind::of(&req.path, "text/html"), &req)?;
        let url = slopshadowban::titles::html_url;
        let names: Vec<_> = c.names().iter().map(|n| serde_json::json!({ "name": n, "url": url(n) })).collect();
        Some(serde_json::json!({ "title": c.title, "caption": c.caption, "page": url(&c.title), "names": names }).to_string())
    }

    /// Write the response for `path` with the model (a page, or other text), passing pieces of
    /// it to `on_chunk(string)` as they are ready. `referer`: as `admit` returned it. Resolves to
    /// a JSON summary; a newer `generate` or `cancel` stops this one at its next token
    /// (`"stopped": true`).
    pub fn generate(&self, path: &str, host: &str, referer: Option<String>, seed: f64, on_chunk: js_sys::Function) -> js_sys::Promise {
        let id = self.current.get() + 1;
        self.current.set(id);
        let pause = WebPause { current: self.current.clone(), id, last: Cell::new(js_sys::Date::now()) };
        let site = self.site.clone();
        let req = request(path, host, referer);
        future_to_promise(async move {
            let kind = Kind::of(&req.path, "text/html");
            let mut sink = |s: &str| on_chunk.call1(&JsValue::NULL, &JsValue::from_str(s)).is_ok();
            let ps = site.generate(kind, &req, seed as u64, &pause, &mut sink).await.map_err(|e| JsValue::from_str(&e.to_string()))?;
            let summary = serde_json::json!({
                "kind": kind.name(),
                "titles": ps.related.len(), "title_tokens": ps.titles.tokens, "title_secs": ps.titles.secs,
                "concepts": ps.concepts.len(), "concept_tokens": ps.concept_stats.tokens, "concept_secs": ps.concept_stats.secs,
                "prompt_tokens": ps.article.prompt_tokens, "tokens": ps.article.tokens, "secs": ps.article.secs,
                "links": ps.links, "dropped": ps.dropped.len(), "gate_secs": ps.gate_secs,
                "stopped": ps.article.disconnected,
            });
            Ok(JsValue::from_str(&summary.to_string()))
        })
    }


    /// The topic judge's P(ok) for `title` (`Slop::topic_ok`; agreement check with native).
    pub fn topic_ok(&self, title: &str) -> f32 {
        self.site.slop.topic_ok(title)
    }

    /// The topic judge's features for `title` (`Slop::topic_features`), for training the probe
    /// on what this build computes (`web/topiccheck.mjs --dump`).
    pub fn topic_features(&self, title: &str) -> Vec<f32> {
        self.site.slop.topic_features(title)
    }

    /// Experiment: hidden states of `title` (`Slop::title_states`; wrap 0 judge, 1 plain, 2
    /// eol), for the native/wasm agreement of title similarity (`web/simstates.mjs`).
    pub fn title_states(&self, wrap: u32, title: &str) -> Vec<f32> {
        let w = [slopshadowban::slop::Wrap::Judge, slopshadowban::slop::Wrap::Plain, slopshadowban::slop::Wrap::Eol][wrap as usize];
        self.site.slop.title_states(w, title).1
    }

    /// Stop the running generation at its next token.
    pub fn cancel(&self) {
        self.current.set(self.current.get() + 1);
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, JsError> {
        Ok(self.site.slop.tok.encode(text))
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, JsError> {
        Ok(self.site.slop.tok.decode(ids))
    }

    pub fn reset(&self) {
        *self.state.borrow_mut() = State::new();
    }

    /// Feed `ids` to the model; logits of every position (`all`) or the last one.
    pub fn forward(&self, ids: &[u32], all: bool) -> Vec<f32> {
        self.site.slop.model.forward(&mut self.state.borrow_mut(), ids, all)
    }
}
