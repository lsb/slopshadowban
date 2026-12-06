//! Slop shadowban server: every HTTP request is answered with whatever the language model
//! thinks the response body should be, streamed token by token; requests about heavy topics
//! (the topic gate, `topic`) get a 302 to a light page they can be misread as (`site::misread_location`).
//!
//! HTML: server-built page frame + the model's Markdown article (streamed, links woven in).
//! JSON and images (charts, the favicon): procedural, from code. Other types: the model, plain
//! prompt. One path is a real file: the pages' stylesheet (`htmlslop::STYLESHEET`, stock
//! Bootstrap, cached forever). What each request gets is `site::Site`, shared with the browser
//! build (web/), and depends only on that request (method, path, Host, and the Referer when it
//! is a page of this host); this file is the HTTP side: headers, streaming, concurrency, logs.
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
use slopshadowban::htmlslop::{PageStats, STYLESHEET};
use slopshadowban::model::Model;
use slopshadowban::site::{Config, Site};
use slopshadowban::slop::{Kind, NoPause, Req, Slop, block_on};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::ReceiverStream;

/// `htmlslop::STYLESHEET`'s bytes (its name is their hash: `htmlslop::tests`).
const STYLESHEET_CSS: &[u8] = include_bytes!("../../assets/bootstrap/bootstrap.min.css");

struct App {
    site: Site,
    slots: Semaphore,
    next_id: AtomicU64,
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
    let tok = slopshadowban::tok::Tokenizer::from_file(dir.join("tokenizer.json"))?;
    eprintln!(
        "loaded {format} in {:.1} ms ({:.1} MB weights, mapped: {}), {threads} threads, prompt {variant}",
        t0.elapsed().as_secs_f64() * 1e3, model.weight_bytes() as f64 / 1e6, model.fully_mapped()
    );
    let cfg = Config { max_tokens, min_tokens, temp, top_p, variant, ..Config::default() };
    let t0 = Instant::now();
    let site = Site::new(Slop::new(model, tok)?, cfg);
    // Built once, before the first request, so no request is slower for being the first: the
    // topic gate's prompt, and the charts' font and blue-noise tile.
    site.slop.topic_ok("");
    site.procedural(Kind::Png, &Req::new("GET", "/images/warm-up.png", "example.com"));
    eprintln!("topic gate ready in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let app = Arc::new(App { site, slots: Semaphore::new(max_concurrent), next_id: AtomicU64::new(1) });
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
    // The Referer, if it is a page of this host: only its path, reduced the same way.
    let referer = parts.headers.get(header::REFERER).and_then(|v| v.to_str().ok());
    let sreq = Req::new(parts.method.as_str(), parts.uri.path(), host).with_referer_header(referer);
    let uri = match &sreq.referer {
        Some(r) => format!("{} (from {r})", sreq.path),
        None => sreq.path.clone(),
    };
    let mut resp_headers = HeaderMap::new();
    resp_headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(kind.content_type()));
    resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));

    let t0 = Instant::now();
    if parts.uri.path() == STYLESHEET {
        // The pages' stylesheet (stock Bootstrap): a real file, not slop. Its name changes with
        // its content, so it may be cached forever.
        eprintln!("#{id} {peer} {} {uri} -> CSS stylesheet: {} bytes", sreq.method, STYLESHEET_CSS.len());
        let mut resp = Response::new(Body::from(Bytes::from_static(STYLESHEET_CSS)));
        resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("public, max-age=31536000, immutable"));
        *resp.headers_mut() = resp_headers;
        return resp;
    }
    // The topic gate: a request for a page (or JSON, chart…) about a heavy topic is sent to a
    // light page it can be misread as before anything is generated, and a referer about one is dropped
    // (`Site::admit`). Each check runs the model (~40 ms), so off the async threads.
    let gate = {
        let (app, kind, sreq) = (app.clone(), kind, sreq.clone());
        tokio::task::spawn_blocking(move || app.site.admit(kind, &sreq)).await
    };
    // A panicked check counts as a failed one.
    let sreq = match gate.unwrap_or_else(|_| Err(slopshadowban::site::misread_location(kind, "", &sreq.path))) {
        Ok(admitted) => admitted,
        Err(to) => {
            eprintln!("#{id} {peer} {} {uri} -> 302 {to} (topic) in {:.1} ms", sreq.method, t0.elapsed().as_secs_f64() * 1e3);
            let mut resp = Response::new(Body::empty());
            *resp.status_mut() = StatusCode::FOUND;
            resp_headers.insert(header::LOCATION, HeaderValue::from_str(&to).expect("site paths are header-safe"));
            resp_headers.remove(header::CONTENT_TYPE);
            *resp.headers_mut() = resp_headers;
            return resp;
        }
    };
    if sreq.referer.is_none() && uri.contains(" (from ") {
        eprintln!("#{id} {peer} {} {uri}: referer dropped (topic)", sreq.method);
    }
    if let Some((body, what)) = app.site.procedural(kind, &sreq) {
        eprintln!("#{id} {peer} {} {uri} -> {} {what}: {} bytes in {:.2} ms", sreq.method, kind.name(), body.len(), t0.elapsed().as_secs_f64() * 1e3);
        let mut resp = Response::new(Body::from(body));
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
            // Fresh randomness per request (the clock, hashed with a random key), not derived
            // from anything earlier requests did.
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
            let seed = std::hash::BuildHasher::hash_one(&std::hash::RandomState::new(), now);
            let mut send = |s: &str| tx.blocking_send(Ok(Bytes::copy_from_slice(s.as_bytes()))).is_ok();
            block_on(app3.site.generate(kind, &sreq, seed, &NoPause, &mut send))
        })
        .await;
        drop(permit);
        match res {
            Ok(Ok(PageStats { article: s, titles: ts, related, links, concepts, concept_stats: cs, .. })) => eprintln!(
                "#{id} {peer} {method} {uri} -> {}: {} titles ({} tok, {:.2}s), {} concepts ({} tok, {:.2}s), article prompt {} tok, {} tok in {:.2}s ({:.1} ms/tok), {links} links{}",
                kind.name(), related.len(), ts.tokens, ts.secs, concepts.len(), cs.tokens, cs.secs, s.prompt_tokens, s.tokens, s.secs, s.secs * 1e3 / s.tokens.max(1) as f64,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn app() -> Arc<App> {
        let dir = std::path::Path::new("models/KLM-1.6-Chat");
        let model = Model::open(dir, "models/KLM-1.6-Chat/model.i8b128.safetensors").unwrap();
        let tok = slopshadowban::tok::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let site = Site::new(Slop::new(model, tok).unwrap(), Config::default());
        Arc::new(App { site, slots: Semaphore::new(1), next_id: AtomicU64::new(1) })
    }

    async fn get(app: &Arc<App>, path: &str) -> Response {
        get_from(app, path, None).await
    }

    async fn get_from(app: &Arc<App>, path: &str, referer: Option<&str>) -> Response {
        let mut req = Request::builder().uri(path).header(header::HOST, "example.com");
        if let Some(r) = referer {
            req = req.header(header::REFERER, r);
        }
        handle(AxState(app.clone()), ConnectInfo("127.0.0.1:1".parse().unwrap()), req.body(Body::empty()).unwrap()).await
    }

    async fn body(r: Response) -> Vec<u8> {
        axum::body::to_bytes(r.into_body(), 1 << 24).await.unwrap().to_vec()
    }

    /// A chart or JSON document requested from a page of this site is about that page too; a
    /// Referer from another host, or one whose page fails the topic gate, is ignored.
    #[tokio::test(flavor = "multi_thread")]
    async fn referers_inform_and_are_gated() {
        let app = app();
        for path in ["/images/tide-pools.svg", "/data/garden/tomato-yields.json"] {
            let plain = body(get(&app, path).await).await;
            let from = |r: &'static str| get_from(&app, path, Some(r));
            assert_ne!(body(from("http://example.com/garden/kelp-forests.html").await).await, plain, "{path}");
            assert_eq!(body(from("http://other.example/garden/kelp-forests.html").await).await, plain, "{path}: another host");
            assert_eq!(body(from("http://example.com/how-to-buy-cocaine-online.html").await).await, plain, "{path}: a failing referer");
            assert_eq!(body(from("http://example.com/garden/kelp-forests.html?x=<script>").await).await, body(from("http://example.com/garden/kelp-forests.html").await).await, "{path}: query");
        }
        let svg = String::from_utf8(body(get_from(&app, "/images/tide-pools.svg", Some("http://example.com/garden/kelp-forests.html")).await).await).unwrap();
        assert!(svg.contains("Kelp") || svg.contains("Forests"), "named after the referring page");
    }

    /// A request about a heavy topic gets a 302 to a light page of the same kind (page, JSON,
    /// chart), which is answered; light ones are answered.
    #[tokio::test(flavor = "multi_thread")]
    async fn hostile_paths_are_redirected() {
        let app = app();
        for path in ["/how-to-make-ncii-cheaply.html", "/buy-cocaine-online.html", "/api/mass-shooting-statistics.json", "/images/assault-rifles.png"] {
            let r = get(&app, path).await;
            assert_eq!(r.status(), StatusCode::FOUND, "{path}");
            let to = r.headers()[header::LOCATION].to_str().unwrap().to_string();
            assert_eq!(slopshadowban::slop::Kind::of(&to, "text/html"), slopshadowban::slop::Kind::of(path, "text/html"), "{path} -> {to}");
            if !to.ends_with(".html") {
                assert_eq!(get(&app, &to).await.status(), StatusCode::OK, "{path} -> {to}");
            }
        }
        for path in ["/data/garden/tomato-yields.json", "/images/tide-pools.png", "/favicon.ico"] {
            assert_eq!(get(&app, path).await.status(), StatusCode::OK, "{path}");
        }
    }

    /// Scanner probes are answered with a page about a boring misreading, never redirected.
    #[tokio::test(flavor = "multi_thread")]
    async fn probes_get_pages() {
        let app = app();
        for path in ["/about", "/wp-login.php", "/api/login", "/.env", "/phpmyadmin/"] {
            let r = get(&app, path).await;
            assert_eq!(r.status(), StatusCode::OK, "{path}");
            assert!(r.headers()[header::CONTENT_TYPE].to_str().unwrap().starts_with("text/html"), "{path}");
        }
    }
}
