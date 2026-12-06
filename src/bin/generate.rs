//! Chat generation with timing.
//! usage: generate [--model DIR] [--format blas|f32|f16|f8] [--threads N] [--temp T] [--top-p P]
//!                 [--seed S] [--max-tokens N] [--think] [--quiet] PROMPT...
use anyhow::Result;
use slopshadowban::model::{EOS, Model, State};
use slopshadowban::sample::{IM_END, Sampler};
use std::io::Write;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut model_dir, mut format, mut threads) = ("models/KLM-1.6-Chat".to_string(), "f32".to_string(), 4usize);
    let (mut temp, mut top_p, mut seed, mut max_tokens, mut think, mut quiet) = (0.7f32, 0.9f32, 0u64, 2048usize, false, false);
    let mut prompt = Vec::new();
    while let Some(a) = args.next() {
        let mut val = || args.next().expect("missing value");
        match a.as_str() {
            "--model" => model_dir = val(),
            "--format" => format = val(),
            "--threads" => threads = val().parse()?,
            "--temp" => temp = val().parse()?,
            "--top-p" => top_p = val().parse()?,
            "--seed" => seed = val().parse()?,
            "--max-tokens" => max_tokens = val().parse()?,
            "--think" => think = true,
            "--quiet" => quiet = true,
            _ => prompt.push(a),
        }
    }
    slopshadowban::pool::init(threads);
    let dir = std::path::PathBuf::from(model_dir);
    let t_load = Instant::now();
    let model = Model::open(&dir, &format)?;
    eprintln!("[loaded {format} in {:.1} ms, weights {:.2} MB, mapped {}]", t_load.elapsed().as_secs_f64() * 1e3, model.weight_bytes() as f64 / 1e6, model.fully_mapped());
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    let user = if prompt.is_empty() { "please write ten paragraphs about regular expressions".into() } else { prompt.join(" ") };
    let text = format!(
        "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{}",
        if think { "/think" } else { "/no_think" },
        if think { "<think>\n" } else { "<think>\n\n</think>\n\n" }
    );
    let ids = tok.encode(text, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    let mut sampler = Sampler::new(temp, top_p, seed);
    let mut st = State::new();
    let t0 = Instant::now();
    let mut logits = model.forward(&mut st, &ids, false);
    let prefill = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let mut out: Vec<u32> = Vec::new();
    let mut printed = 0;
    let mut stdout = std::io::stdout();
    for _ in 0..max_tokens {
        let next = sampler.sample(&logits);
        if next == IM_END || next == EOS {
            break;
        }
        out.push(next);
        if !quiet {
            let s = tok.decode(&out, false).map_err(anyhow::Error::msg)?;
            // print only complete UTF-8 prefixes
            if !s.ends_with('\u{FFFD}') {
                print!("{}", &s[printed..]);
                stdout.flush()?;
                printed = s.len();
            }
        }
        logits = model.forward(&mut st, &[next], false);
    }
    let dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "\n[{format}, {threads} threads] prefill {} tok {:.0} tok/s | decode {} tok in {:.2}s = {:.1} ms/tok, {:.0} tok/s",
        ids.len(), ids.len() as f64 / prefill, out.len(), dt, dt * 1e3 / out.len() as f64, out.len() as f64 / dt
    );
    Ok(())
}
