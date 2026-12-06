//! Slop shadowban server: every HTTP request is answered with whatever the language model
//! thinks the response body should be, streamed token by token.
//!
//! usage: server [--listen 127.0.0.1:8080] [--model DIR] [--format SPEC|FILE.safetensors]
//!               [--threads 4] [--max-tokens 1024] [--max-concurrent 4] [--temp 0.7] [--top-p 0.9]

use anyhow::Result;
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Request, State as AxState};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::Response;
use slopshadowban::model::{EOS, Model, State};
use slopshadowban::sample::{IM_END, Sampler};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::ReceiverStream;

struct Config {
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    max_body_bytes: usize,
}

struct App {
    model: Model,
    tok: tokenizers::Tokenizer,
    cfg: Config,
    slots: Semaphore,
    next_id: AtomicU64,
}

#[tokio::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut listen = "127.0.0.1:8080".to_string();
    let mut model_dir = "models/KLM-1.6-Chat".to_string();
    let mut format = "models/KLM-1.6-Chat/model.i8b128.safetensors".to_string();
    let (mut threads, mut max_tokens, mut max_concurrent, mut temp, mut top_p) = (4usize, 1024usize, 4usize, 0.7f32, 0.9f32);
    while let Some(a) = args.next() {
        let mut val = || args.next().expect("missing value");
        match a.as_str() {
            "--listen" => listen = val(),
            "--model" => model_dir = val(),
            "--format" => format = val(),
            "--threads" => threads = val().parse()?,
            "--max-tokens" => max_tokens = val().parse()?,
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
        "loaded {format} in {:.1} ms ({:.1} MB weights, mapped: {}), {threads} threads",
        t0.elapsed().as_secs_f64() * 1e3, model.weight_bytes() as f64 / 1e6, model.fully_mapped()
    );
    let app = Arc::new(App {
        model,
        tok,
        cfg: Config { max_tokens, temp, top_p, max_body_bytes: 2048 },
        slots: Semaphore::new(max_concurrent),
        next_id: AtomicU64::new(1),
    });
    let router = Router::new().fallback(handle).with_state(app);
    let listener = tokio::net::TcpListener::bind(&listen).await?;
    eprintln!("listening on http://{listen}");
    axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>()).await?;
    Ok(())
}

/// What kind of document the client seems to want, from the path extension, then Accept.
fn content_kind(path: &str, headers: &HeaderMap) -> (&'static str, &'static str) {
    let ext = path.rsplit('/').next().unwrap_or("").rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
    let by_ext = match ext.as_deref() {
        Some("json") => Some(("application/json", "JSON")),
        Some("xml") | Some("rss") => Some(("application/xml", "XML")),
        Some("txt") | Some("env") | Some("ini") | Some("cfg") | Some("conf") | Some("log") | Some("yml") | Some("yaml") => {
            Some(("text/plain; charset=utf-8", "plain text"))
        }
        Some("js") => Some(("application/javascript", "JavaScript")),
        Some("css") => Some(("text/css", "CSS")),
        Some("html") | Some("htm") | Some("php") | Some("asp") | Some("aspx") | Some("jsp") => Some(("text/html; charset=utf-8", "HTML")),
        _ => None,
    };
    if let Some(k) = by_ext {
        return k;
    }
    let accept = headers.get(header::ACCEPT).and_then(|v| v.to_str().ok()).unwrap_or("");
    if accept.contains("application/json") && !accept.contains("text/html") {
        ("application/json", "JSON")
    } else {
        ("text/html; charset=utf-8", "HTML")
    }
}

/// Keep clients from injecting ChatML control tokens (`<|im_start|>` etc.) into the prompt.
fn defang(s: &str) -> String {
    s.replace("<|", "<\u{200B}|").replace("|>", "|\u{200B}>")
}

/// The request as the model sees it, and the chat prompt around it.
fn build_prompt(method: &Method, uri: &str, headers: &HeaderMap, body: &[u8], kind: &str, max_body: usize) -> String {
    let mut req = format!("{method} {uri} HTTP/1.1\n");
    for name in [header::HOST, header::USER_AGENT, header::ACCEPT, header::CONTENT_TYPE, header::REFERER] {
        if let Some(v) = headers.get(&name).and_then(|v| v.to_str().ok()) {
            req.push_str(&format!("{}: {}\n", name.as_str(), v));
        }
    }
    if !body.is_empty() {
        let b = String::from_utf8_lossy(&body[..body.len().min(max_body)]);
        req.push('\n');
        req.push_str(&b);
        if body.len() > max_body {
            req.push_str("\n[...]");
        }
    }
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or("this website");
    let system = format!(
        "You are the web server for {host}. For each HTTP request, reply with only the {kind} \
         content of the response body, with no explanation before or after it.\n\n/no_think"
    );
    format!(
        "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        defang(&system),
        defang(&req)
    )
}

async fn handle(AxState(app): AxState<Arc<App>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request) -> Response {
    let id = app.next_id.fetch_add(1, Ordering::Relaxed);
    let (parts, body) = req.into_parts();
    let body = axum::body::to_bytes(body, 1 << 20).await.unwrap_or_default();
    let uri = parts.uri.to_string();
    let (ctype, kind) = content_kind(parts.uri.path(), &parts.headers);
    let prompt = build_prompt(&parts.method, &uri, &parts.headers, &body, kind, app.cfg.max_body_bytes);
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let method = parts.method.clone();
    let app2 = app.clone();
    tokio::spawn(async move {
        let permit = app2.slots.acquire().await;
        let queued = permit.is_ok();
        let app3 = app2.clone();
        let res = tokio::task::spawn_blocking(move || generate(&app3, id, &prompt, tx)).await;
        drop(permit);
        match res {
            Ok(Ok(s)) => eprintln!(
                "#{id} {peer} {method} {uri} -> {kind}: prompt {} tok, {} tok in {:.2}s ({:.1} ms/tok){}{}",
                s.prompt_tokens, s.tokens, s.secs, s.secs * 1e3 / s.tokens.max(1) as f64,
                if s.disconnected { ", client disconnected" } else { "" },
                if queued { "" } else { ", semaphore closed" }
            ),
            Ok(Err(e)) => eprintln!("#{id} {peer} {method} {uri}: error {e}"),
            Err(e) => eprintln!("#{id} {peer} {method} {uri}: panic {e}"),
        }
    });
    let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    *resp.status_mut() = StatusCode::OK;
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(ctype));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

struct GenStats {
    prompt_tokens: usize,
    tokens: usize,
    secs: f64,
    disconnected: bool,
}

/// Generate the body, sending each newly completed piece of text down `tx`.
fn generate(app: &App, id: u64, prompt: &str, tx: mpsc::Sender<Result<Bytes, std::io::Error>>) -> Result<GenStats> {
    let t0 = Instant::now();
    let ids = app.tok.encode(prompt, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    // Leave room for the reply inside the trained context.
    let budget = app.model.max_context.saturating_sub(app.cfg.max_tokens).max(64);
    let ids = if ids.len() > budget { ids[ids.len() - budget..].to_vec() } else { ids };
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let mut sampler = Sampler::new(app.cfg.temp, app.cfg.top_p, now ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut st = State::new();
    let mut logits = app.model.forward(&mut st, &ids, false);
    let mut out: Vec<u32> = Vec::new();
    let mut sent = 0usize;
    let mut disconnected = false;
    for _ in 0..app.cfg.max_tokens {
        let next = sampler.sample(&logits);
        if next == IM_END || next == EOS {
            break;
        }
        out.push(next);
        let text = app.tok.decode(&out, false).map_err(anyhow::Error::msg)?;
        if !text.ends_with('\u{FFFD}') && text.len() > sent {
            if tx.blocking_send(Ok(Bytes::copy_from_slice(&text.as_bytes()[sent..]))).is_err() {
                disconnected = true;
                break;
            }
            sent = text.len();
        }
        logits = app.model.forward(&mut st, &[next], false);
    }
    Ok(GenStats { prompt_tokens: ids.len(), tokens: out.len(), secs: t0.elapsed().as_secs_f64(), disconnected })
}
