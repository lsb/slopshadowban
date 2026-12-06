//! Slop shadowban server: every HTTP request is answered with whatever the language model
//! thinks the response body should be, streamed token by token.
//!
//! HTML: server-built page frame + the model's Markdown article (streamed, links woven in) +
//! glued-on snippets. JSON and images (charts, the favicon): procedural, from code. Other
//! types: the model, plain prompt.
//!
//! usage: server [--listen 127.0.0.1:8080] [--model DIR] [--format SPEC|FILE.safetensors]
//!               [--variant v3] [--threads 4] [--max-tokens 1024] [--min-tokens 400]
//!               [--max-concurrent 4] [--temp 0.7] [--top-p 0.9]

use anyhow::Result;
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Request, State as AxState};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::Response;
use slopshadowban::htmlslop::{PageStats, SnippetPool, render_page};
use slopshadowban::imgslop;
use slopshadowban::jsonslop::{JsonSlop, Words};
use slopshadowban::model::Model;
use slopshadowban::titles::Titles;
use slopshadowban::slop::{Flow, Kind, NoPause, Params, Req, Slop, block_on};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::ReceiverStream;

struct Config {
    max_tokens: usize,
    min_tokens: usize,
    temp: f32,
    top_p: f32,
    variant: String,
    link_rate: f64,
}

struct App {
    slop: Slop,
    words: Words,
    titles: Titles,
    pool: SnippetPool,
    cfg: Config,
    slots: Semaphore,
    next_id: AtomicU64,
    /// The site logo, drawn once at startup: `favicon.ico` and `apple-touch-icon*.png`.
    favicon: Bytes,
    touch_icon: Bytes,
}

#[tokio::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut listen = "127.0.0.1:8080".to_string();
    let mut model_dir = "models/KLM-1.6-Chat".to_string();
    let mut format = "models/KLM-1.6-Chat/model.i8b128.safetensors".to_string();
    let mut variant = "v3".to_string();
    let (mut threads, mut max_tokens, mut min_tokens, mut max_concurrent, mut temp, mut top_p) =
        (4usize, 1024usize, 400usize, 4usize, 0.7f32, 0.9f32);
    while let Some(a) = args.next() {
        let mut val = || args.next().expect("missing value");
        match a.as_str() {
            "--listen" => listen = val(),
            "--model" => model_dir = val(),
            "--format" => format = val(),
            "--variant" => variant = val(),
            "--threads" => threads = val().parse()?,
            "--max-tokens" => max_tokens = val().parse()?,
            "--min-tokens" => min_tokens = val().parse()?,
            "--max-concurrent" => max_concurrent = val().parse()?,
            "--temp" => temp = val().parse()?,
            "--top-p" => top_p = val().parse()?,
            _ => anyhow::bail!("unknown argument {a:?}"),
        }
    }
    slopshadowban::pool::init(threads);
    let dir = std::path::PathBuf::from(&model_dir);
    let t0 = Instant::now();
    let model = Model::open(&dir, &format)?;
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    eprintln!(
        "loaded {format} in {:.1} ms ({:.1} MB weights, mapped: {}), {threads} threads, prompt {variant}",
        t0.elapsed().as_secs_f64() * 1e3, model.weight_bytes() as f64 / 1e6, model.fully_mapped()
    );
    let app = Arc::new(App {
        slop: Slop::new(model, tok)?,
        words: Words::builtin(),
        titles: Titles::new(5000),
        pool: SnippetPool::builtin(2000),
        cfg: Config { max_tokens, min_tokens, temp, top_p, variant, link_rate: 0.12 },
        slots: Semaphore::new(max_concurrent),
        next_id: AtomicU64::new(1),
        favicon: Bytes::from(imgslop::favicon_ico()),
        touch_icon: Bytes::from(imgslop::logo_png(180)),
    });
    let router = Router::new().fallback(handle).with_state(app);
    let listener = tokio::net::TcpListener::bind(&listen).await?;
    eprintln!("listening on http://{listen}");
    axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>()).await?;
    Ok(())
}

async fn handle(AxState(app): AxState<Arc<App>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request) -> Response {
    let id = app.next_id.fetch_add(1, Ordering::Relaxed);
    let (parts, _body) = req.into_parts();
    let accept = parts.headers.get(header::ACCEPT).and_then(|v| v.to_str().ok()).unwrap_or("");
    let kind = Kind::of(parts.uri.path(), accept);
    let host = parts.headers.get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or("");
    // Only the path (not `uri.to_string()`: absolute-form requests carry scheme and host),
    // reduced to known-good characters like the host and method.
    let sreq = Req::new(parts.method.as_str(), parts.uri.path(), host);
    let uri = sreq.path.clone();
    let mut resp_headers = HeaderMap::new();
    resp_headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(kind.content_type()));
    resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));

    if matches!(kind, Kind::Png | Kind::Svg | Kind::Icon) {
        // Procedural like JSON: the logo for icon paths, else a chart about the page the slug names.
        let t0 = Instant::now();
        let stem = slopshadowban::titles::path_stem(&uri);
        let (body, what) = if kind == Kind::Icon {
            (app.favicon.clone(), "logo")
        } else if kind == Kind::Png && (stem.starts_with("apple-touch-icon") || stem.starts_with("favicon")) {
            (app.touch_icon.clone(), "logo")
        } else {
            let c = imgslop::chart(&app.words, &app.titles, &sreq.host, &uri);
            if kind == Kind::Svg { (Bytes::from(imgslop::render_svg(&c)), "chart") } else { (Bytes::from(imgslop::render_png(&c)), "chart") }
        };
        eprintln!("#{id} {peer} {} {uri} -> {} {what}: {} bytes in {:.2} ms", sreq.method, kind.name(), body.len(), t0.elapsed().as_secs_f64() * 1e3);
        let mut resp = Response::new(Body::from(body));
        *resp.headers_mut() = resp_headers;
        return resp;
    }

    if kind == Kind::Json {
        // Procedural: valid by construction, deterministic per URL, no model time.
        let t0 = Instant::now();
        let doc = JsonSlop::new(&app.words, &sreq.host, &uri, 16_000).with_titles(&app.titles).generate();
        eprintln!("#{id} {peer} {} {uri} -> JSON (code): {} bytes in {:.2} ms", sreq.method, doc.len(), t0.elapsed().as_secs_f64() * 1e3);
        let mut resp = Response::new(Body::from(doc));
        *resp.headers_mut() = resp_headers;
        return resp;
    }

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let app2 = app.clone();
    tokio::spawn(async move {
        let permit = app2.slots.acquire().await;
        let app3 = app2.clone();
        let method = sreq.method.clone();
        let res = tokio::task::spawn_blocking(move || -> Result<PageStats> {
            let a = &app3;
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
            let p = Params { max_tokens: a.cfg.max_tokens, min_tokens: a.cfg.min_tokens, temp: a.cfg.temp, top_p: a.cfg.top_p, seed: now ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15) };
            let mut send = |s: &str| tx.blocking_send(Ok(Bytes::copy_from_slice(s.as_bytes()))).is_ok();
            if kind == Kind::Html {
                block_on(render_page(&a.slop, &a.cfg.variant, &sreq, &p, &a.titles, &a.pool, a.cfg.link_rate, &NoPause, &mut send))
            } else {
                let p = Params { min_tokens: 0, ..p };
                let s = block_on(a.slop.respond(&a.cfg.variant, &sreq, kind, &p, &NoPause, &mut |piece| if send(piece) { Flow::Go } else { Flow::Gone }))?;
                Ok(PageStats { article: s, ..Default::default() })
            }
        })
        .await;
        drop(permit);
        match res {
            Ok(Ok(PageStats { article: s, titles: ts, related, links, concepts, concept_stats: cs, .. })) => eprintln!(
                "#{id} {peer} {method} {uri} -> {}: {} titles ({} tok, {:.2}s), {} concepts ({} tok, {:.2}s), article prompt {} tok, {} tok in {:.2}s ({:.1} ms/tok), {links} links, pool {}, site titles {}{}",
                kind.name(), related.len(), ts.tokens, ts.secs, concepts.len(), cs.tokens, cs.secs, s.prompt_tokens, s.tokens, s.secs, s.secs * 1e3 / s.tokens.max(1) as f64, app2.pool.len(), app2.titles.len(),
                if s.disconnected { ", client disconnected" } else { "" }
            ),
            Ok(Err(e)) => eprintln!("#{id} {peer} {method} {uri}: error {e}"),
            Err(e) => eprintln!("#{id} {peer} {method} {uri}: panic {e}"),
        }
    });
    let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    *resp.status_mut() = StatusCode::OK;
    *resp.headers_mut() = resp_headers;
    resp
}
