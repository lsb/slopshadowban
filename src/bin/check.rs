//! Compare the Rust port with golden outputs from the PyTorch reference (reference/golden.py).
use anyhow::Result;
use slopshadowban::model::{Model, State, VOCAB};
use std::time::Instant;

fn argmax_suppressed(l: &[f32]) -> u32 {
    let mut best = 0;
    for i in 0..4100 {
        if l[i] > l[best] {
            best = i;
        }
    }
    best as u32
}

fn main() -> Result<()> {
    // usage: check [model_dir] [golden_dir] [format] [dump_dir]
    // dump_dir: write each prompt's prefill logits ({name}.logits.bin, f32 LE) and greedy ids
    // ({name}.greedy.json), the reference for the browser build's check (web/check.mjs).
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).map(String::as_str).unwrap_or("models/KLM-1.6"));
    let gdir = args.get(2).cloned().unwrap_or("golden".into());
    let t0 = Instant::now();
    let model = Model::open(&dir, args.get(3).map(String::as_str).unwrap_or("f32"))?;
    println!("loaded in {:?}", t0.elapsed());
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    let mut ok = true;
    let mut names: Vec<String> = std::fs::read_dir(&gdir)?
        .filter_map(|e| e.ok()?.file_name().into_string().ok()?.strip_suffix(".json").map(String::from))
        .collect();
    names.sort();
    for name in &names {
        let g: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{gdir}/{name}.json"))?)?;
        let ids: Vec<u32> = g["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let greedy: Vec<u32> = g["greedy"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let enc = tok.encode(g["text"].as_str().unwrap(), false).map_err(anyhow::Error::msg)?;
        let tok_ok = enc.get_ids() == ids.as_slice();
        let gold: Vec<f32> = std::fs::read(format!("{gdir}/{name}.logits.bin"))?
            .chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();

        // 1. whole prompt in one forward
        let t0 = Instant::now();
        let mut st = State::new();
        let logits = model.forward(&mut st, &ids, true);
        let prefill = t0.elapsed();
        let maxdiff = logits.iter().zip(&gold).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

        // 2. prompt in two chunks, then token-by-token for the last few: tests the cache paths
        let mut st2 = State::new();
        let split = ids.len() / 2;
        model.forward(&mut st2, &ids[..split], false);
        let mut last = Vec::new();
        for &t in &ids[split..] {
            last = model.forward(&mut st2, &[t], false);
        }
        let n = ids.len();
        let chunk_diff = last.iter().zip(&gold[(n - 1) * VOCAB..]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

        // 3. greedy decode with the cache
        let t0 = Instant::now();
        let mut out = Vec::new();
        let mut l = logits[(n - 1) * VOCAB..].to_vec();
        for _ in 0..greedy.len() {
            let next = argmax_suppressed(&l);
            out.push(next);
            l = model.forward(&mut st, &[next], false);
        }
        let dt = t0.elapsed();
        let same = out == greedy;
        if let Some(d) = args.get(4) {
            std::fs::create_dir_all(d)?;
            std::fs::write(format!("{d}/{name}.logits.bin"), logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            std::fs::write(format!("{d}/{name}.greedy.json"), serde_json::to_string(&out)?)?;
        }
        ok &= tok_ok && maxdiff < 1e-2 && chunk_diff < 1e-2 && same;
        println!(
            "{name}: tokenizer {} | prefill {} tok {:?} maxdiff {:.2e} | chunked maxdiff {:.2e} | greedy {} ({:.1} ms/tok)",
            if tok_ok { "ok" } else { "MISMATCH" }, n, prefill, maxdiff, chunk_diff,
            if same { "MATCH" } else { "DIFFERS" }, dt.as_secs_f64() * 1000.0 / greedy.len() as f64,
        );
        if !same {
            println!("  rust: {:?}\n  gold: {:?}", tok.decode(&out, false), g["greedy_text"]);
        }
    }
    println!("{}", if ok { "ALL OK" } else { "FAILURES" });
    Ok(())
}
