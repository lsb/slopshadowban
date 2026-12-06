//! Max |logit difference| between two model formats/files over a text (teacher forced).
//! usage: compare MODEL_DIR FORMAT_A FORMAT_B TEXT_FILE [chunk]
use anyhow::Result;
use slopshadowban::model::{Model, State};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    let chunk: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(512);
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    let ids = tok.encode(std::fs::read_to_string(&a[4])?, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    let (ma, mb) = (Model::open(&dir, &a[2])?, Model::open(&dir, &a[3])?);
    let (mut maxd, mut n, mut identical) = (0.0f32, 0usize, true);
    for c in ids.chunks(chunk) {
        let la = ma.forward(&mut State::new(), c, true);
        let lb = mb.forward(&mut State::new(), c, true);
        for (x, y) in la.iter().zip(&lb) {
            identical &= x.to_bits() == y.to_bits();
            maxd = maxd.max((x - y).abs());
        }
        n += c.len();
    }
    println!("{} vs {}: {n} tokens, max |dlogit| {maxd:e}, bitwise identical: {identical}", a[2], a[3]);
    Ok(())
}
