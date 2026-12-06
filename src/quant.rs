//! Quantization spec for a whole model, and row-lookup tables (embedding, n-gram memory).

use crate::buf::{Buf, bytes_of};
use crate::linear::{Format, f16_to_f32, f32_to_f16};
use safetensors::Dtype;
use std::str::FromStr;

/// Storage of a lookup table: rows are gathered by index, never multiplied as a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableFormat {
    F32,
    F16,
    /// int8, one f16 scale per row
    I8,
    /// int4 (symmetric, -7..7), two per byte, one f16 scale per row
    I4,
}

impl FromStr for TableFormat {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "f32" => TableFormat::F32,
            "f16" => TableFormat::F16,
            "i8" => TableFormat::I8,
            "i4" => TableFormat::I4,
            _ => anyhow::bail!("unknown table format {s:?} (f32, f16, i8, i4)"),
        })
    }
}

/// How every part of the model is stored.
/// Parsed from e.g. "i8b32,lm=f16,emb=f16,ng=i8": first the format of the linear layers, then
/// optional overrides: lm = output projection (tied embedding), emb = input embedding table,
/// ng = n-gram memory tables. Defaults: lm = linear format, emb = f32, ng = f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantSpec {
    pub linear: Format,
    pub lm_head: Format,
    pub embed: TableFormat,
    pub ngram: TableFormat,
    /// Round the small tensors (norms, conv taps, biases, gates) to f16, as a serialized model
    /// stores them. Spec key `sm=f16`.
    pub small_f16: bool,
}

impl QuantSpec {
    pub fn uniform(f: Format) -> Self {
        QuantSpec { linear: f, lm_head: f, embed: TableFormat::F32, ngram: TableFormat::F32, small_f16: false }
    }
}

impl FromStr for QuantSpec {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        let mut parts = s.split(',');
        let mut spec = QuantSpec::uniform(parts.next().unwrap_or("f32").parse()?);
        for p in parts {
            let (k, v) = p.split_once('=').ok_or_else(|| anyhow::anyhow!("expected key=value, got {p:?}"))?;
            match k {
                "lm" => spec.lm_head = v.parse()?,
                "emb" => spec.embed = v.parse()?,
                "ng" => spec.ngram = v.parse()?,
                "sm" => {
                    spec.small_f16 = match v {
                        "f16" => true,
                        "f32" => false,
                        _ => anyhow::bail!("sm must be f16 or f32"),
                    }
                }
                _ => anyhow::bail!("unknown spec key {k:?} (lm, emb, ng, sm)"),
            }
        }
        Ok(spec)
    }
}

pub enum TableData {
    F32(Buf<f32>),
    F16(Buf<u16>),
    I8 { q: Buf<i8>, scale: Buf<u16> },
    I4 { q: Buf<u8>, scale: Buf<u16> },
}

pub struct Table {
    pub rows: usize,
    pub dim: usize,
    pub data: TableData,
}

impl Table {
    pub fn new(w: Vec<f32>, rows: usize, dim: usize, format: TableFormat) -> Self {
        assert_eq!(w.len(), rows * dim);
        let data = match format {
            TableFormat::F32 => TableData::F32(w.into()),
            TableFormat::F16 => TableData::F16(w.iter().map(|&v| f32_to_f16(v)).collect::<Vec<_>>().into()),
            TableFormat::I8 | TableFormat::I4 => {
                let qmax = if format == TableFormat::I8 { 127.0 } else { 7.0 };
                let mut scale = Vec::with_capacity(rows);
                let mut vals = Vec::with_capacity(w.len());
                for r in w.chunks(dim) {
                    let m = r.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let s16 = f32_to_f16(m / qmax);
                    let s = f16_to_f32(s16);
                    scale.push(s16);
                    let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
                    vals.extend(r.iter().map(|&v| (v * inv).round().clamp(-qmax, qmax) as i8));
                }
                if format == TableFormat::I8 {
                    TableData::I8 { q: vals.into(), scale: scale.into() }
                } else {
                    assert_eq!(dim % 2, 0);
                    let q: Vec<u8> = vals.chunks(2).map(|p| ((p[0] as u8) & 0x0f) | (((p[1] as u8) & 0x0f) << 4)).collect();
                    TableData::I4 { q: q.into(), scale: scale.into() }
                }
            }
        };
        Table { rows, dim, data }
    }

    /// Tensors to serialize this table under `name`.
    pub fn export(&self, name: &str) -> anyhow::Result<Vec<(String, Dtype, Vec<usize>, Vec<u8>)>> {
        let (r, d) = (self.rows, self.dim);
        Ok(match &self.data {
            TableData::F32(_) => anyhow::bail!("{name}: f32 tables are not serialized (max f16)"),
            TableData::F16(v) => vec![(format!("{name}.weight"), Dtype::F16, vec![r, d], bytes_of(v))],
            TableData::I8 { q, scale } => vec![
                (format!("{name}.q"), Dtype::I8, vec![r, d], bytes_of(q)),
                (format!("{name}.s"), Dtype::F16, vec![r], bytes_of(scale)),
            ],
            TableData::I4 { q, scale } => vec![
                (format!("{name}.q4"), Dtype::U8, vec![r, d / 2], bytes_of(q)),
                (format!("{name}.s"), Dtype::F16, vec![r], bytes_of(scale)),
            ],
        })
    }

    pub fn is_mapped(&self) -> bool {
        match &self.data {
            TableData::F32(v) => v.is_mapped(),
            TableData::F16(v) => v.is_mapped(),
            TableData::I8 { q, .. } => q.is_mapped(),
            TableData::I4 { q, .. } => q.is_mapped(),
        }
    }

    pub fn bytes(&self) -> usize {
        match &self.data {
            TableData::F32(v) => v.len() * 4,
            TableData::F16(v) => v.len() * 2,
            TableData::I8 { q, scale } => q.len() + scale.len() * 2,
            TableData::I4 { q, scale } => q.len() + scale.len() * 2,
        }
    }

    /// Write row `r`, dequantized, into `out` (len dim).
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let d = self.dim;
        match &self.data {
            TableData::F32(v) => out.copy_from_slice(&v[r * d..(r + 1) * d]),
            TableData::F16(v) => out.iter_mut().zip(&v[r * d..(r + 1) * d]).for_each(|(o, &h)| *o = f16_to_f32(h)),
            TableData::I8 { q, scale } => {
                let s = f16_to_f32(scale[r]);
                out.iter_mut().zip(&q[r * d..(r + 1) * d]).for_each(|(o, &v)| *o = v as f32 * s);
            }
            TableData::I4 { q, scale } => {
                let s = f16_to_f32(scale[r]);
                for (i, &b) in q[r * d / 2..(r + 1) * d / 2].iter().enumerate() {
                    out[2 * i] = (((b << 4) as i8) >> 4) as f32 * s;
                    out[2 * i + 1] = ((b as i8) >> 4) as f32 * s;
                }
            }
        }
    }

    /// The whole table dequantized to f32 (rows, dim).
    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.rows * self.dim];
        for (r, o) in out.chunks_mut(self.dim).enumerate() {
            self.row(r, o);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_roundtrip() {
        let w: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) / 10.0).collect();
        for (f, tol) in [(TableFormat::F32, 0.0), (TableFormat::F16, 2e-3), (TableFormat::I8, 0.013), (TableFormat::I4, 0.23)] {
            let t = Table::new(w.clone(), 2, 32, f);
            let back = t.to_f32();
            for (a, b) in w.iter().zip(&back) {
                assert!((a - b).abs() <= tol, "{f:?}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn spec_parse() {
        let s: QuantSpec = "i8b32,lm=f16,emb=f16,ng=i4".parse().unwrap();
        assert_eq!(s.linear, Format::I8(32));
        assert_eq!(s.lm_head, Format::F16);
        assert_eq!(s.embed, TableFormat::F16);
        assert_eq!(s.ngram, TableFormat::I4);
        assert_eq!("f16".parse::<QuantSpec>().unwrap(), QuantSpec::uniform(Format::F16));
    }
}
