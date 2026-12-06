//! Does the link graph drift like Wikipedia's, or stay on one topic? Random walks: render a
//! page, click a uniformly random internal .html link, repeat. A crawler's view of the site,
//! with a browser's Referer: each page is requested from the page before it (`Req::referer`,
//! through the topic gate like `Site::admit`).
//!
//! "On topic" = the page title (its `<h1>`) shares a content word with the start cluster: the
//! start page's title and the text of every link on the start page. (Only uses the HTML, so
//! any version of the page builder can be measured the same way.) Reports, per walk, the
//! titles and the first hop that leaves the cluster; overall, the share of hops outside it.
//!
//! usage: walkbench [--hops 12] [--walks 1] [--max-tokens 400] [--seed 1] [--variant v3] START_PATH...
use anyhow::Result;
use slopshadowban::htmlslop::render_page;
use slopshadowban::jsonslop::Rng;
use slopshadowban::model::Model;
use slopshadowban::site::{Config, Site};
use slopshadowban::slop::{NoPause, Params, Req, Slop, block_on};
use slopshadowban::titles::{for_path, words_of};
use std::collections::HashSet;


/// Generic title words that don't say what a page is about.
const GENERIC: &[&str] = &[
    "with", "from", "your", "that", "this", "into", "guide", "guides", "tips", "best", "understanding", "exploring",
    "essential", "essentials", "complete", "introduction", "overview", "basics", "how", "ways", "beginners", "beginner",
    "role", "importance", "impact", "benefits", "practices", "strategies", "techniques", "modern", "future", "insights",
    "effective", "key", "home", "blog", "learn", "topics", "resources", "news", "features", "library", "articles",
    "about", "their", "what", "when", "through", "analysis", "approach", "approaches", "trends",
];

fn content(t: &str) -> HashSet<String> {
    words_of(t).filter(|w| !GENERIC.contains(&w.as_str())).collect()
}

/// Text of every `<a ...>text</a>` in the page.
fn link_texts(html: &str) -> Vec<String> {
    let mut v = Vec::new();
    let mut rest = html;
    while let Some(i) = rest.find("<a href=") {
        rest = &rest[i..];
        let Some(j) = rest.find('>') else { break };
        rest = &rest[j + 1..];
        let Some(k) = rest.find("</a>") else { break };
        v.push(rest[..k].replace("&amp;", "&"));
        rest = &rest[k..];
    }
    v
}

fn page_links(html: &str) -> Vec<String> {
    let mut v = Vec::new();
    let mut rest = html;
    while let Some(i) = rest.find("href=\"") {
        rest = &rest[i + 6..];
        let Some(j) = rest.find('"') else { break };
        let u = &rest[..j];
        rest = &rest[j..];
        let p = u.split('?').next().unwrap_or("");
        if u.starts_with('/') && !p.ends_with(".json") {
            v.push(u.to_string());
        }
    }
    v
}


fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut hops, mut walks, mut max_tokens, mut seed, mut variant) = (12usize, 1usize, 400usize, 1u64, "v3".to_string());
    let mut starts = Vec::new();
    while let Some(a) = args.next() {
        let mut val = || args.next().expect("missing value");
        match a.as_str() {
            "--hops" => hops = val().parse()?,
            "--walks" => walks = val().parse()?,
            "--max-tokens" => max_tokens = val().parse()?,
            "--seed" => seed = val().parse()?,
            "--variant" => variant = val(),
            _ => starts.push(a),
        }
    }
    slopshadowban::pool::init(4);
    let dir = std::path::Path::new("models/KLM-1.6-Chat");
    let slop = Slop::new(
        Model::open(dir, "models/KLM-1.6-Chat/model.i8b128.safetensors")?,
        slopshadowban::tok::Tokenizer::from_file(dir.join("tokenizer.json"))?,
    )?;
    let site = Site::new(slop, Config::default());
    let (mut total_hops, mut off_hops, mut first_exits) = (0usize, 0usize, Vec::new());
    for start in &starts {
        for w in 0..walks {
            let mut rng = Rng::new(seed ^ (w as u64) << 20 ^ slopshadowban::jsonslop::hash(start));
            let (mut path, mut from) = (start.clone(), None::<String>);
            let mut cluster = HashSet::new();
            let mut first_exit = None;
            println!("walk from {start} (#{w})");
            for hop in 0..=hops {
                let req = site.gate_referer(&Req::new("GET", &path, "example.com").with_referer(from.as_deref()));
                let p = Params { max_tokens, min_tokens: max_tokens.min(400), temp: 0.7, top_p: 0.9, seed: rng.next() };
                let mut html = String::new();
                let _ps = block_on(render_page(&site.slop, &variant, &req, &p, 0.12, &NoPause, &mut |s| {
                    html.push_str(s);
                    true
                }))?;
                // The page's own <h1> (index pages show a featured title, not their path).
                let title = html
                    .split_once("<h1")
                    .and_then(|(_, r)| r.split_once('>'))
                    .and_then(|(_, r)| r.split_once("</h1>"))
                    .map_or_else(|| for_path(&path), |(h, _)| h.replace("&amp;", "&"));
                let words = content(&title);
                let on = if hop == 0 {
                    cluster.extend(words.iter().cloned());
                    link_texts(&html).iter().for_each(|t| cluster.extend(content(t)));
                    true
                } else {
                    !words.is_disjoint(&cluster)
                };
                if hop > 0 {
                    total_hops += 1;
                    off_hops += (!on) as usize;
                    if !on && first_exit.is_none() {
                        first_exit = Some(hop);
                    }
                }
                println!("  {hop:2} {} {title}   [{path}]", if on { "·" } else { "→" });
                let links = page_links(&html);
                if links.is_empty() {
                    break;
                }
                from = Some(std::mem::replace(&mut path, rng.pick(&links).clone()));
            }
            println!("  first hop off the start topic: {}", first_exit.map_or("never".into(), |h| h.to_string()));
            first_exits.push(first_exit);
        }
    }
    let never = first_exits.iter().filter(|f| f.is_none()).count();
    let mut exits: Vec<usize> = first_exits.iter().flatten().copied().collect();
    exits.sort();
    println!(
        "SUMMARY: {} walks, {total_hops} hops, {:.0}% of hops off the start topic, first exit hops {exits:?}, never left: {never}",
        first_exits.len(), 100.0 * off_hops as f64 / total_hops.max(1) as f64
    );
    Ok(())
}
