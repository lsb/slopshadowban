//! Run a fixed set of requests through the slop generator and measure the results.
//! HTML: `render_page` (titles + article + frame); JSON: procedural `JsonSlop`.
//! usage: slopbench [--variant v3] [--format FILE|SPEC] [--max-tokens 1024] [--min-tokens 400]
//!                  [--threads 4] [--out experiments/slop]
use anyhow::Result;
use slopshadowban::jsonslop::{JsonSlop, Words};
use slopshadowban::model::Model;
use slopshadowban::titles::Titles;
use slopshadowban::htmlslop::{SnippetPool, render_page};
use slopshadowban::slop::{Kind, NoPause, Params, Req, Slop, block_on};
use std::fmt::Write as _;
use std::time::Instant;

const REQUESTS: &[(&str, &str, &str)] = &[
    // method, path, accept
    ("GET", "/", "text/html"),
    ("GET", "/about", "text/html"),
    ("GET", "/blog/2024/03/how-to-train-your-sourdough-starter.html", "text/html"),
    ("GET", "/products/category/garden-tools", "text/html"),
    ("GET", "/wp-login.php", "*/*"),
    ("GET", "/history/roman-aqueducts.html", "text/html"),
    ("GET", "/api/v1/users?page=2", "application/json"),
    ("GET", "/data/weather/stations.json", "*/*"),
    ("GET", "/api/garden/tomato-yields.json", "*/*"),
    ("POST", "/api/login", "application/json"),
];

fn hrefs(html: &str) -> Vec<String> {
    let mut v = Vec::new();
    let mut rest = html;
    while let Some(i) = rest.find("href=\"") {
        rest = &rest[i + 6..];
        if let Some(j) = rest.find('"') {
            v.push(rest[..j].to_string());
            rest = &rest[j..];
        } else {
            break;
        }
    }
    v
}

fn visible_words(html: &str) -> usize {
    let mut text = String::new();
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                text.push(' ');
            }
            _ if !in_tag => text.push(c),
            _ => {}
        }
    }
    text.split_whitespace().count()
}

#[derive(Default)]
struct JsonCounts {
    keys: usize,
    arrays: usize,
    ints: usize,
    html_links: usize,
    json_links: usize,
}

fn walk(v: &serde_json::Value, c: &mut JsonCounts) {
    match v {
        serde_json::Value::Object(m) => {
            c.keys += m.len();
            m.values().for_each(|x| walk(x, c));
        }
        serde_json::Value::Array(a) => {
            c.arrays += 1;
            a.iter().for_each(|x| walk(x, c));
        }
        serde_json::Value::Number(n) if n.is_i64() => c.ints += 1,
        serde_json::Value::String(s) if s.ends_with(".html") => c.html_links += 1,
        serde_json::Value::String(s) if s.ends_with(".json") => c.json_links += 1,
        _ => {}
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut variant, mut format, mut out_dir) = ("v3".to_string(), "models/KLM-1.6-Chat/model.i8b128.safetensors".to_string(), "experiments/slop".to_string());
    let (mut max_tokens, mut min_tokens, mut threads) = (1024usize, 400usize, 4usize);
    while let Some(a) = args.next() {
        let mut val = || args.next().expect("missing value");
        match a.as_str() {
            "--variant" => variant = val(),
            "--format" => format = val(),
            "--max-tokens" => max_tokens = val().parse()?,
            "--min-tokens" => min_tokens = val().parse()?,
            "--threads" => threads = val().parse()?,
            "--out" => out_dir = val(),
            _ => anyhow::bail!("unknown argument {a:?}"),
        }
    }
    slopshadowban::pool::init(threads);
    let dir = std::path::Path::new("models/KLM-1.6-Chat");
    let model = Model::open(dir, &format)?;
    let tok = slopshadowban::tok::Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let words = Words::builtin();
    let slop = Slop::new(model, tok)?;
    let pool = SnippetPool::builtin(400);
    let titles = Titles::new(5000);
    let run = format!("{variant}-min{min_tokens}");
    let out = std::path::Path::new(&out_dir).join(&run);
    std::fs::create_dir_all(&out)?;
    let mut tsv = String::from("i\tpath\tkind\tbytes\ttokens\tsecs\tms_per_tok\tlinks\tinternal\tjson_links\twords\tclosed\tjson_valid\tkeys\tarrays\tints\tjson_html_links\tjson_json_links\ttitle_tokens\ttitle_secs\trelated\tconcepts\tdropped\tgate_secs\tsite_redirects\twall_secs\n");
    eprintln!("{run}: {} words in the JSON word list", words.words.len());
    for (i, &(method, path, accept)) in REQUESTS.iter().enumerate() {
        let req = Req::new(method, path, "example.com");
        let kind = Kind::of(path, accept);
        let mut text = String::new();
        let mut title_cols = String::from("\t\t\t\t\t");
        // What `Site::redirect` would do with this request (slopbench calls the generators
        // directly, so the request gate is not applied here; the link gate is, in render_page).
        let redirects = !req.path.ends_with('/') && !slop.topic_passes(&titles.for_path(&req.path));
        let t0 = Instant::now();
        let (tokens, secs) = match kind {
            Kind::Html => {
                let p = Params { max_tokens, min_tokens, temp: 0.7, top_p: 0.9, seed: 1000 + i as u64 };
                let ps = block_on(render_page(&slop, &variant, &req, &p, &titles, &pool, 0.12, &NoPause, &mut |piece| {
                    text.push_str(piece);
                    true
                }))?;
                title_cols = format!("\t{}\t{:.3}\t{}\t{}\t{}\t{:.3}", ps.titles.tokens, ps.titles.secs, ps.related.len(), ps.concepts.len(), ps.dropped.len(), ps.gate_secs);
                eprintln!("{path}: dropped by the topic gate: {:?}", ps.dropped);
                (ps.article.tokens, ps.article.secs)
            }
            Kind::Json => {
                text = JsonSlop::new(&words, &req.host, &req.path, 16_000).with_titles(&titles).generate();
                (0, t0.elapsed().as_secs_f64())
            }
            _ => anyhow::bail!("slopbench covers HTML and JSON only"),
        };
        let ext = if kind == Kind::Json { "json" } else { "html" };
        std::fs::write(out.join(format!("{i:02}.{ext}")), &text)?;
        let mut row = format!("{i}\t{method} {path}\t{}\t{}\t{tokens}\t{secs:.3}\t{:.2}", kind.name(), text.len(), secs * 1e3 / tokens.max(1) as f64);
        if kind == Kind::Json {
            let mut c = JsonCounts::default();
            let valid = match serde_json::from_str::<serde_json::Value>(&text) {
                Ok(v) => {
                    walk(&v, &mut c);
                    true
                }
                Err(_) => false,
            };
            write!(row, "\t\t\t\t\t\t{valid}\t{}\t{}\t{}\t{}\t{}", c.keys, c.arrays, c.ints, c.html_links, c.json_links)?;
        } else {
            let h = hrefs(&text);
            let internal = h.iter().filter(|u| u.starts_with('/') && !u.starts_with("//")).count();
            let json = h.iter().filter(|u| u.split('?').next().unwrap_or("").ends_with(".json")).count();
            write!(row, "\t{}\t{internal}\t{json}\t{}\t{}\t\t\t\t\t\t", h.len(), visible_words(&text), text.contains("</html>"))?;
        }
        row.push_str(&title_cols);
        write!(row, "\t{redirects}\t{:.2}", t0.elapsed().as_secs_f64())?;
        println!("{row}");
        tsv.push_str(&row);
        tsv.push('\n');
    }
    std::fs::write(out.join("metrics.tsv"), tsv)?;
    eprintln!("wrote {}", out.display());
    Ok(())
}
