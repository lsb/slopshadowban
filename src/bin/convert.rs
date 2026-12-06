//! Write a quantized, self-describing safetensors file that `Model::load_packed` memory-maps.
//! Every float is stored at f16 precision or narrower.
//! usage: convert MODEL_DIR SPEC OUT.safetensors
//!   e.g. convert models/KLM-1.6-Chat i8b128,lm=f16,emb=f16,ng=i8 models/KLM-1.6-Chat/model.i8b128.safetensors
use anyhow::{Context, Result, bail};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use slopshadowban::linear::{Format, Linear, f32_to_f16};
use slopshadowban::model::{DIM, PACKED_FORMAT, VOCAB};
use slopshadowban::quant::{QuantSpec, Table, TableFormat};
use std::collections::HashMap;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 4 {
        bail!("usage: convert MODEL_DIR SPEC OUT.safetensors");
    }
    if std::env::var_os("KLM_QUANT_ONLY").is_some() || std::env::var_os("KLM_QUANT_EXCEPT").is_some() {
        bail!("unset KLM_QUANT_ONLY / KLM_QUANT_EXCEPT: the spec alone defines the file");
    }
    let dir = std::path::Path::new(&a[1]);
    let mut spec: QuantSpec = a[2].parse()?;
    spec.small_f16 = true;
    for f in [spec.linear, spec.lm_head] {
        if !matches!(f, Format::F16 | Format::I8(_)) {
            bail!("linear formats must be f16 or int8 to serialize (got {f:?})");
        }
    }
    for f in [spec.embed, spec.ngram] {
        if f == TableFormat::F32 {
            bail!("tables must be f16, i8 or i4 to serialize (max f16 precision)");
        }
    }
    let src = std::fs::read(dir.join("model.safetensors")).context("read model.safetensors")?;
    let st = SafeTensors::deserialize(&src)?;
    let f32s = |t: &TensorView| -> Vec<f32> { t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() };

    let mut out: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
    names.sort();
    for full in &names {
        let t = st.tensor(full)?;
        let name = full.strip_prefix("model.").unwrap_or(full);
        let shape = t.shape().to_vec();
        match name {
            "embed.weight" => {
                let w = f32s(&t);
                if spec.lm_head == Format::F16 && spec.embed == TableFormat::F16 {
                    out.extend(Table::new(w, VOCAB, DIM, TableFormat::F16).export("embed")?); // shared
                } else {
                    out.extend(Table::new(w.clone(), VOCAB, DIM, spec.embed).export("embed")?);
                    out.extend(Linear::new(w, VOCAB, DIM, spec.lm_head).export("lm_head")?);
                }
            }
            "memory.bigram.weight" | "memory.trigram.weight" => {
                out.extend(Table::new(f32s(&t), shape[0], shape[1], spec.ngram).export(name.trim_end_matches(".weight"))?);
            }
            _ if t.dtype() != Dtype::F32 => out.push((name.to_string(), t.dtype(), shape, t.data().to_vec())), // integer keys
            _ if shape.len() == 2 && name.ends_with(".weight") && !name.starts_with("attn_res") => {
                let l = Linear::new(f32s(&t), shape[0], shape[1], spec.linear);
                out.extend(l.export(name.trim_end_matches(".weight"))?);
            }
            _ => {
                let h: Vec<u16> = f32s(&t).iter().map(|&v| f32_to_f16(v)).collect();
                out.push((name.to_string(), Dtype::F16, shape, slopshadowban::buf::bytes_of(&h)));
            }
        }
    }
    let views: Vec<(String, TensorView)> = out
        .iter()
        .map(|(n, d, s, b)| Ok((n.clone(), TensorView::new(*d, s.clone(), b)?)))
        .collect::<Result<_>>()?;
    let meta: HashMap<String, String> = [
        ("klm.format".to_string(), PACKED_FORMAT.to_string()),
        ("klm.spec".to_string(), a[2].clone()),
        ("klm.source".to_string(), format!("{} ({} bytes)", dir.join("model.safetensors").display(), src.len())),
    ]
    .into();
    safetensors::serialize_to_file(views, Some(meta), std::path::Path::new(&a[3]))?;
    let size = std::fs::metadata(&a[3])?.len();
    println!(
        "{}: {} tensors, {} bytes = {:.2} MB = {:.2} MiB",
        a[3], out.len(), size, size as f64 / 1e6, size as f64 / 1048576.0
    );
    Ok(())
}
