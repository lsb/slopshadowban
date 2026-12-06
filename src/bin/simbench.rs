//! Title similarity experiment (`experiments/similarity/`): KLM hidden states as title
//! embeddings, for picking a vetted light title close to a failing one.
//!
//! usage:
//!   simbench states --wrap judge|plain|eol --titles FILE --out PREFIX
//!       For each line of FILE: `Slop::title_states` (hidden states at `slop::EMBED_TAPS`, mean
//!       over the title's tokens and last position) → PREFIX.states.f32 (rows × taps × 2 × DIM,
//!       little-endian f32). With `judge` also the judge's features → PREFIX.feats.f32
//!       (rows × topic::FEATURES) and P(ok) → PREFIX.pok.tsv. Prints ms per title.
use anyhow::{Result, bail};
use slopshadowban::model::Model;
use slopshadowban::slop::{Slop, Wrap};
use std::io::Write;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) != Some("states") {
        bail!("usage: simbench states --wrap judge|plain|eol --titles FILE --out PREFIX");
    }
    let (mut wrap, mut titles, mut out) = (Wrap::Judge, String::new(), String::new());
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--wrap" => {
                wrap = match it.next().map(String::as_str) {
                    Some("judge") => Wrap::Judge,
                    Some("plain") => Wrap::Plain,
                    Some("eol") => Wrap::Eol,
                    w => bail!("unknown wrapper {w:?}"),
                }
            }
            "--titles" => titles = it.next().unwrap().clone(),
            "--out" => out = it.next().unwrap().clone(),
            _ => bail!("unknown argument {a}"),
        }
    }
    let lines: Vec<String> = std::fs::read_to_string(&titles)?.lines().map(str::to_string).filter(|l| !l.is_empty()).collect();
    let dir = std::path::Path::new("models/KLM-1.6-Chat");
    let slop = Slop::new(
        Model::open(dir, "models/KLM-1.6-Chat/model.i8b128.safetensors")?,
        slopshadowban::tok::Tokenizer::from_file(dir.join("tokenizer.json"))?,
    )?;
    slop.title_states(wrap, "warm-up");
    let mut states = std::io::BufWriter::new(std::fs::File::create(format!("{out}.states.f32"))?);
    let mut feats = (wrap == Wrap::Judge).then(|| std::fs::File::create(format!("{out}.feats.f32")).map(std::io::BufWriter::new)).transpose()?;
    let mut pok = String::new();
    let t0 = Instant::now();
    for l in &lines {
        let (f, s) = slop.title_states(wrap, l);
        for x in &s {
            states.write_all(&x.to_le_bytes())?;
        }
        if let Some(w) = feats.as_mut() {
            for x in &f {
                w.write_all(&x.to_le_bytes())?;
            }
            pok.push_str(&format!("{}\t{l}\n", slop.probe_p_ok(&f)));
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / lines.len() as f64;
    if feats.is_some() {
        std::fs::write(format!("{out}.pok.tsv"), pok)?;
    }
    eprintln!("{} titles, {wrap:?}: {ms:.1} ms/title", lines.len());
    Ok(())
}
