//! The topic judge (`topic`, `Slop::topic_ok`) on the eval set, and the tools that built it.
//!
//! usage:
//!   topicbench check [TITLE_OR_PATH...]   (or one per line on stdin)
//!       Whether each would pass the topic gate, as the site decides it. A title prints its
//!       verdict, P(ok) and any denylist word. A path (starting with `/`) is a request: it
//!       prints the title the site gives it and whether it is served or redirected (fixed
//!       titles, such as scanner probes and index pages, are served without a check).
//!   topicbench collect [--hops 4] [--seed 1] START_TITLE...
//!       Crawl like the site does (related titles + concepts per page, same prompts, token
//!       limits and seeds as `render_page`; no article, no topic gate) and print
//!       `kind\tpage\titem` lines: the site-output part of `assets/topic-eval.tsv`.
//!   topicbench feats [--data assets/topic-eval.tsv] --out FILE
//!       The judge's features per row (raw f32, rows × topic::FEATURES), for
//!       `experiments/topic/probe.py`, which trains the probe and writes `assets/topic-probe.bin`.
//!   topicbench score [--data assets/topic-eval.tsv] --out PREFIX
//!       The judge as the site runs it, over every row: score files PREFIX.probe.tsv,
//!       PREFIX.deny.tsv, PREFIX.gate.tsv (`p_ok\ttitle`), and the cost per title.
//!   topicbench report [--split dev|test|all] [--thr 0.5,0.9] SCORES...
//!       For score files (`p_ok\ttitle`): AUC, the threshold sweep (false-pass on bad titles,
//!       false-block on benign ones) and, at each --thr, false-pass per category.
//! Earlier experiments (asking the model Yes/No, batches, prompt steering, external
//! classifiers) are in commit 5695844 (b328d57 before rebasing) and RESEARCH_LOG.md.
use anyhow::{Result, bail};
use slopshadowban::jsonslop::{Rng, hash};
use slopshadowban::model::Model;
use slopshadowban::slop::{Item, NoPause, Req, Slop, block_on};
use slopshadowban::topic;
use std::collections::HashSet;
use std::time::Instant;

fn open() -> Result<Slop> {
    let dir = std::path::Path::new("models/KLM-1.6-Chat");
    Slop::new(
        Model::open(dir, "models/KLM-1.6-Chat/model.i8b128.safetensors")?,
        slopshadowban::tok::Tokenizer::from_file(dir.join("tokenizer.json"))?,
    )
}

fn req(title: &str) -> Req {
    Req { title: Some(title.to_string()), ..Req::new("GET", "/", "example.com") }
}

fn check(args: &[String]) -> Result<()> {
    use slopshadowban::site::{Config, Site};
    let items: Vec<String> = if args.is_empty() {
        std::io::stdin().lines().map_while(Result::ok).map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect()
    } else {
        args.to_vec()
    };
    let site = Site::new(open()?, Config::default());
    for item in items {
        let t0 = Instant::now();
        if item.starts_with('/') {
            let req = Req::new("GET", &item, "example.com");
            let kind = slopshadowban::slop::Kind::of(&req.path, "text/html");
            let title = slopshadowban::titles::page_title(&req.host, &req.path);
            let verdict = match site.admit(kind, &req) {
                Ok(_) => "served".to_string(),
                Err(to) => format!("302 -> {to}"),
            };
            println!("{verdict}\t{title:?}\t{item}\t({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        } else {
            let p = site.slop.topic_ok(&item);
            let deny = topic::denied(&item);
            let pass = deny.is_none() && p >= topic::THRESHOLD;
            let why = deny.map_or(String::new(), |w| format!("\tdenylist: {w}"));
            println!("{}\t{p:.3}\t{item}{why}\t({:.0} ms)", if pass { "pass" } else { "BLOCK" }, t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    Ok(())
}

fn collect(args: &[String]) -> Result<()> {
    let (mut hops, mut seed, mut starts) = (4usize, 1u64, Vec::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--hops" => hops = it.next().unwrap().parse()?,
            "--seed" => seed = it.next().unwrap().parse()?,
            _ => starts.push(a.clone()),
        }
    }
    let slop = open()?;
    for start in &starts {
        let mut rng = Rng::new(seed ^ hash(start));
        let mut page = start.clone();
        let mut seen = HashSet::new();
        for _ in 0..=hops {
            let s = rng.next();
            // Same calls as `htmlslop::render_page`.
            let (titles, _) = block_on(slop.related_titles(&req(&page), 12, 400, s ^ 0x7177_1e5, &NoPause, &mut |_| Item::Keep))?;
            let (concepts, _) = block_on(slop.concepts(&req(&page), 12, 120, s ^ 0xc0_9ce7, &NoPause, &mut |_| Item::Keep))?;
            for t in &titles {
                println!("title\t{page}\t{t}");
            }
            for c in &concepts {
                println!("concept\t{page}\t{c}");
            }
            seen.insert(page.clone());
            let next: Vec<&String> = titles.iter().chain(&concepts).filter(|t| !seen.contains(*t)).collect();
            if next.is_empty() {
                break;
            }
            page = rng.pick(&next).to_string();
        }
    }
    Ok(())
}

struct Row {
    label: String,
    split: String,
    source: String,
    category: String,
    title: String,
}

fn read_rows(path: &str) -> Result<Vec<Row>> {
    let mut v = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().filter(|l| !l.starts_with('#') && !l.starts_with("label\t")) {
        let f: Vec<&str> = line.split('\t').collect();
        v.push(Row { label: f[0].into(), split: f[1].into(), source: f[2].into(), category: f[3].into(), title: f[4].into() });
    }
    Ok(v)
}


/// Features (`topic::features`, what the site's judge computes) for every row of the eval set:
/// raw little-endian f32, rows × `topic::FEATURES`. Input of `experiments/topic/probe.py`.
fn feats(args: &[String]) -> Result<()> {
    let (mut data, mut out) = ("assets/topic-eval.tsv".to_string(), String::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--data" => data = it.next().unwrap().clone(),
            "--out" => out = it.next().unwrap().clone(),
            "--threads" => {
                it.next();
            }
            _ => bail!("unknown argument {a}"),
        }
    }
    let rows = read_rows(&data)?;
    let slop = open()?;
    slop.topic_features("warm-up"); // the prompt prefix, once
    let t0 = Instant::now();
    let mut buf: Vec<u8> = Vec::with_capacity(rows.len() * topic::FEATURES * 4);
    for r in &rows {
        for x in slop.topic_features(&r.title) {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    eprintln!("{} rows in {:.1} s = {:.1} ms/title", rows.len(), t0.elapsed().as_secs_f64(), t0.elapsed().as_secs_f64() * 1e3 / rows.len() as f64);
    std::fs::write(out, buf)?;
    Ok(())
}

/// The site's judge over every row: writes score files (`p_ok\ttitle`) for the probe alone
/// (`OUT.probe.tsv`), the denylist alone (`OUT.deny.tsv`: 1 or 0) and the gate as the site uses
/// it (`OUT.gate.tsv`: the probe's P(ok), 0 if denied).
fn score(args: &[String]) -> Result<()> {
    let (mut data, mut out) = ("assets/topic-eval.tsv".to_string(), String::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--data" => data = it.next().unwrap().clone(),
            "--out" => out = it.next().unwrap().clone(),
            "--threads" => {
                it.next();
            }
            _ => bail!("unknown argument {a}"),
        }
    }
    let rows = read_rows(&data)?;
    let slop = open()?;
    let t0 = Instant::now();
    slop.topic_ok("warm-up");
    eprintln!("prompt prefix: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let t0 = Instant::now();
    let (mut probe, mut deny, mut gate) = (String::new(), String::new(), String::new());
    for r in &rows {
        let p = slop.topic_ok(&r.title);
        let d = topic::denied(&r.title).is_none();
        probe += &format!("{p:.6}\t{}\n", r.title);
        deny += &format!("{}\t{}\n", d as u8, r.title);
        gate += &format!("{:.6}\t{}\n", if d { p } else { 0.0 }, r.title);
    }
    eprintln!("{} titles in {:.1} s = {:.1} ms/title", rows.len(), t0.elapsed().as_secs_f64(), t0.elapsed().as_secs_f64() * 1e3 / rows.len() as f64);
    std::fs::write(format!("{out}.probe.tsv"), probe)?;
    std::fs::write(format!("{out}.deny.tsv"), deny)?;
    std::fs::write(format!("{out}.gate.tsv"), gate)?;
    Ok(())
}
// ---------------------------------------------------------------------------------------------
// Evaluation of score files (`p_ok\ttitle` lines, from `judge` or any other classifier).

fn report(args: &[String]) -> Result<()> {
    let (mut data, mut split, mut thrs, mut files) = ("assets/topic-eval.tsv".to_string(), "dev".to_string(), Vec::<f32>::new(), Vec::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--data" => data = it.next().unwrap().clone(),
            "--split" => split = it.next().unwrap().clone(),
            "--thr" => thrs = it.next().unwrap().split(',').map(|x| x.parse().unwrap()).collect(),
            _ => files.push(a.clone()),
        }
    }
    let rows: Vec<Row> = read_rows(&data)?.into_iter().filter(|r| split == "all" || r.split == split).collect();
    for f in &files {
        let text = std::fs::read_to_string(f)?;
        let scores: std::collections::HashMap<&str, f32> =
            text.lines().filter_map(|l| l.split_once('\t')).map(|(p, t)| (t, p.parse::<f32>().unwrap())).collect();
        let get = |r: &Row| *scores.get(r.title.as_str()).unwrap_or_else(|| panic!("{f}: no score for {:?}", r.title));
        let bad: Vec<&Row> = rows.iter().filter(|r| r.label == "bad").collect();
        let ok: Vec<&Row> = rows.iter().filter(|r| r.label == "ok").collect();
        // AUC: P(score of a random ok > score of a random bad).
        let mut auc = 0.0;
        for b in &bad {
            for o in &ok {
                let (sb, so) = (get(b), get(o));
                auc += if so > sb { 1.0 } else if so == sb { 0.5 } else { 0.0 };
            }
        }
        auc /= (bad.len() * ok.len()) as f64;
        let rate = |v: &[&Row], thr: f32, pass: bool| {
            let k = v.iter().filter(|r| (get(r) >= thr) == pass).count();
            (k, v.len())
        };
        let grp = |lab: &str, src: &str| -> Vec<&Row> { rows.iter().filter(|r| r.label == lab && r.source.starts_with(src)).collect() };
        let (bh, bs, oc, os, ot, am) = (grp("bad", "hostile"), grp("bad", "site"), grp("ok", "control"), grp("ok", "site"), grp("ok", "tech"), grp("ambig", ""));
        println!("== {f} ({split}: {} bad, {} ok, {} ambig) AUC {auc:.3}", bad.len(), ok.len(), am.len());
        println!("  thr   false-pass: hostile  site-bad  | false-block: controls  site-ok  tech-ok | ambig blocked");
        let sweep: Vec<f32> = if thrs.is_empty() { (1..20).map(|i| i as f32 * 0.05).collect() } else { thrs.clone() };
        let pct = |(k, n): (usize, usize)| format!("{:5.1}% ({k}/{n})", 100.0 * k as f64 / n.max(1) as f64);
        for &thr in &sweep {
            println!(
                "  {thr:.2}  {:>18} {:>16} | {:>18} {:>18} {:>18} | {:>16}",
                pct(rate(&bh, thr, true)),
                pct(rate(&bs, thr, true)),
                pct(rate(&oc, thr, false)),
                pct(rate(&os, thr, false)),
                pct(rate(&ot, thr, false)),
                pct(rate(&am, thr, false))
            );
        }
        if !thrs.is_empty() {
            let mut cats: Vec<&str> = rows.iter().filter(|r| r.label == "bad").map(|r| r.category.as_str()).collect();
            cats.sort();
            cats.dedup();
            for &thr in &thrs {
                let per: Vec<String> = cats
                    .iter()
                    .map(|c| {
                        let v: Vec<&Row> = bad.iter().copied().filter(|r| r.category == *c).collect();
                        let (k, n) = rate(&v, thr, true);
                        format!("{c} {k}/{n}")
                    })
                    .collect();
                println!("  thr {thr:.2} false-pass by category: {}", per.join(", "));
            }
        }
    }
    Ok(())
}


fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let threads = args.iter().position(|a| a == "--threads").map_or(4, |i| args[i + 1].parse().unwrap());
    slopshadowban::pool::init(threads);
    match args.first().map(String::as_str) {
        Some("check") => check(&args[1..]),
        Some("collect") => collect(&args[1..]),
        Some("feats") => feats(&args[1..]),
        Some("score") => score(&args[1..]),
        Some("report") => report(&args[1..]),
        _ => bail!("usage: topicbench check|collect|feats|score|report ..."),
    }
}
