//! How reliably does a prompt variant produce related titles?
//! usage: titlebench [--variant titles] [--seeds 8] [--format FILE|SPEC] [PAGE TITLE...]
use anyhow::Result;
use slopshadowban::model::Model;
use slopshadowban::slop::{Item, NoPause, Req, Slop, block_on};

const PAGES: &[&str] = &[
    "Quarterly Financials", "Home", "About", "How to Train Your Sourdough Starter", "Garden Tools", "Wp Login",
    "Roman Aqueducts", "Users", "Impact of Financial Performance", "Contact Us",
];

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut pages: Vec<String> = Vec::new();
    let (mut variant, mut seeds, mut format) = ("titles".to_string(), 8u64, "models/KLM-1.6-Chat/model.i8b128.safetensors".to_string());
    while let Some(a) = args.next() {
        let mut val = || args.next().expect("missing value");
        match a.as_str() {
            "--variant" => variant = val(),
            "--seeds" => seeds = val().parse()?,
            "--format" => format = val(),
            _ => pages.push(a),
        }
    }
    slopshadowban::pool::init(4);
    let dir = std::path::Path::new("models/KLM-1.6-Chat");
    let slop = Slop::new(Model::open(dir, &format)?, slopshadowban::tok::Tokenizer::from_file(dir.join("tokenizer.json"))?)?;
    let (mut runs, mut zero, mut under6, mut total, mut toks, mut secs) = (0, 0, 0, 0, 0, 0.0);
    if pages.is_empty() {
        pages = PAGES.iter().map(|s| s.to_string()).collect();
    }
    for page in &pages {
        let mut counts = Vec::new();
        for seed in 0..seeds {
            let req = Req { title: Some(page.to_string()), ..Req::new("GET", "/", "example.com") };
            let (t, s) = block_on(slop.list_with(&variant, &req, 12, 400, seed, &NoPause, &mut |_| Item::Keep))?;
            runs += 1;
            zero += (t.is_empty()) as usize;
            under6 += (t.len() < 6) as usize;
            total += t.len();
            toks += s.tokens;
            secs += s.secs;
            counts.push(t.len());
            if seed == 0 {
                println!("{page}: {}", t.iter().take(4).cloned().collect::<Vec<_>>().join(" | "));
            }
        }
        println!("  counts {counts:?}");
    }
    println!(
        "{variant}: {runs} runs, {zero} with 0 titles, {under6} with <6, mean {:.1} titles, {:.0} tok/run, {:.2} s/run",
        total as f64 / runs as f64, toks as f64 / runs as f64, secs / runs as f64
    );
    Ok(())
}
