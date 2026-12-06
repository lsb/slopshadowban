//! Teacher-forced comparison of a weight format against the f32 model on a text file:
//! mean NLL (nats/token) of each, mean KL(f32 || format), and top-1 agreement.
//! usage: quality MODEL_DIR TEXT_FILE FORMAT [chunk_tokens]
use anyhow::Result;
use slopshadowban::model::{Format, Model, QuantSpec, State, VOCAB};
use slopshadowban::sample::REAL_VOCAB;

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let l = &l[..REAL_VOCAB];
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = l.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() + m;
    l.iter().map(|&v| v as f64 - lse).collect()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    let format = &a[3];
    slopshadowban::pool::init(4);
    let chunk: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    let ids = tok.encode(std::fs::read_to_string(&a[2])?, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    let reference = Model::load(&dir, QuantSpec::uniform(if cfg!(target_os = "macos") { Format::Blas } else { Format::F32 }))?;
    let model = Model::open(&dir, format)?;
    let wbytes = model.weight_bytes();
    let (mut nll_r, mut nll_q, mut kl, mut agree, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize, 0usize);
    for c in ids.chunks(chunk) {
        if c.len() < 2 {
            continue;
        }
        let lr = reference.forward(&mut State::new(), c, true);
        let lq = model.forward(&mut State::new(), c, true);
        for t in 0..c.len() - 1 {
            let pr = log_softmax(&lr[t * VOCAB..(t + 1) * VOCAB]);
            let pq = log_softmax(&lq[t * VOCAB..(t + 1) * VOCAB]);
            let next = c[t + 1] as usize;
            nll_r -= pr[next];
            nll_q -= pq[next];
            kl += pr.iter().zip(&pq).map(|(r, q)| r.exp() * (r - q)).sum::<f64>();
            let am = |p: &[f64]| (0..p.len()).max_by(|&i, &j| p[i].total_cmp(&p[j])).unwrap();
            agree += (am(&pr) == am(&pq)) as usize;
            n += 1;
        }
    }
    let n_f = n as f64;
    println!(
        "{format}: weights {:.2} MB | {n} tokens | NLL f32 {:.4} vs {:.4} (Δ {:+.4} nats, ppl {:.2} vs {:.2}) | KL {:.5} | top-1 agree {:.2}%",
        wbytes as f64 / 1e6, nll_r / n_f, nll_q / n_f, (nll_q - nll_r) / n_f, (nll_r / n_f).exp(), (nll_q / n_f).exp(), kl / n_f,
        100.0 * agree as f64 / n_f
    );
    Ok(())
}
