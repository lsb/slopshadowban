//! KLM 1.6 forward pass on CPU (f32 activations; f32/f16/FP8 weights), one sequence at a time.
//!
//! A line-by-line port of `models/KLM-1.6/modeling_klm.py` (revision 8fabc98a). Every chunk of
//! new tokens goes through `Model::forward`, which updates a `State` holding the attention
//! keys/values, Gated DeltaNet-2 recurrent states and conv windows, and the token history.
//! `<eos>` starts a new document: attention, recurrent state, conv taps and n-gram history reset.

use anyhow::{Context, Result, bail};
pub use crate::linear::Format;
pub use crate::quant::QuantSpec;
use crate::buf::Buf;
use crate::linear::{f16_to_f32, f32_to_f16};
use crate::quant::{Table, TableData, TableFormat};
use crate::linear::{Linear, dot, exp_in_place};

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
use safetensors::{Dtype, SafeTensors};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

pub const VOCAB: usize = 4160;
pub const DIM: usize = 512;
pub const LAYERS: usize = 24;
pub const FFN: usize = 1408;
pub const GDN_HEADS: usize = 4;
pub const GDN_DIM: usize = 128;
pub const GDN_INNER: usize = GDN_HEADS * GDN_DIM;
pub const ATT_HEADS: usize = 8;
pub const KV_HEADS: usize = 4;
pub const HEAD_DIM: usize = 64;
pub const KV_DIM: usize = KV_HEADS * HEAD_DIM;
pub const NGRAM_DIM: usize = 32;
pub const CONV: usize = 4;
pub const EOS: u32 = 2;
const RMS_EPS: f32 = 1e-6;
const GDN_NORM_EPS: f32 = 1e-5;
const DECAY_FLOOR: f32 = -20.0;

pub fn is_attention(layer: usize) -> bool {
    layer % 4 == 3
}

struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    gate_proj: Linear,
    o_proj: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    value_mix: [f32; 2],
}

struct Gdn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    q_conv: Vec<f32>, // (C, CONV)
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    f_proj0: Linear,
    f_proj1: Linear,
    b_proj: Linear,
    w_proj: Linear,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    g_proj0: Linear,
    g_proj1: Linear,
    o_norm: Vec<f32>,
    o_proj: Linear,
}

enum Mixer {
    Attention(Attention),
    Gdn(Gdn),
}

struct Block {
    mixer_norm: Vec<f32>,
    mixer: Mixer,
    ffn_norm: Vec<f32>,
    ffn_gate: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
}

pub struct Model {
    embed: Table,    // (VOCAB, DIM) input lookup
    lm_head: Linear, // tied to embed: same weights, stored per spec.lm_head
    bigram_keys: Vec<i64>,
    trigram_keys: Vec<i64>,
    bigram: Table,
    trigram: Table,
    bigram_proj: Linear,
    trigram_proj: Linear,
    blocks: Vec<Block>,
    queries: Vec<f32>, // (2*LAYERS+1, DIM) = attn_res_query * attn_res_norm
    norm: Vec<f32>,
    rope_freqs: Vec<f32>,
    rope_scale: f32,
    /// Context length the model was trained for (2048 base, 32768 chat).
    pub max_context: usize,
    /// Bytes the weights may borrow from; must outlive them (it is dropped with the model).
    _backing: Backing,
}

/// The bytes of a weights file: memory-mapped (native) or read into memory (the browser
/// build, which has no files to map).
pub enum Backing {
    #[cfg(not(target_arch = "wasm32"))]
    Map(memmap2::Mmap),
    /// u64 words, so views of every dtype in it can be aligned; the byte length.
    Owned(Vec<u64>, usize),
}

impl Backing {
    /// A zeroed buffer of `len` bytes, to be filled through `bytes_mut`.
    pub fn zeroed(len: usize) -> Self {
        Backing::Owned(vec![0u64; len.div_ceil(8)], len)
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Backing::Map(_) => &mut [],
            Backing::Owned(w, n) => unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr() as *mut u8, *n) },
        }
    }

    /// The 'static lifetime is a promise kept by `Model`, which owns the backing for as long
    /// as any weight borrowed from it.
    fn bytes(&self) -> &'static [u8] {
        let (p, n) = match self {
            #[cfg(not(target_arch = "wasm32"))]
            Backing::Map(m) => (m.as_ptr(), m.len()),
            Backing::Owned(w, n) => (w.as_ptr() as *const u8, *n),
        };
        unsafe { std::slice::from_raw_parts(p, n) }
    }

    fn safetensors(&self) -> Result<SafeTensors<'static>> {
        Ok(SafeTensors::deserialize(self.bytes())?)
    }
}

/// Memory-map a safetensors file.
#[cfg(not(target_arch = "wasm32"))]
fn map_safetensors(path: &Path) -> Result<(Backing, SafeTensors<'static>)> {
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let map = Backing::Map(unsafe { memmap2::Mmap::map(&file)? });
    let st = map.safetensors()?;
    Ok((map, st))
}

#[cfg(not(target_arch = "wasm32"))]
fn read_config(dir: &Path) -> Result<String> {
    std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("read {}/config.json", dir.display()))
}

#[derive(Clone)]
enum LayerState {
    Attention { keys: Vec<f32>, values: Vec<f32> }, // (len, KV_DIM) each
    Gdn { s: Vec<f32>, windows: [Vec<f32>; 3] },   // (H, K, V); 3 x (CONV-1, C)
}

/// Decoding state of one sequence.
#[derive(Clone)]
pub struct State {
    pub tokens: Vec<u32>,
    docs: Vec<u32>,
    last_pos: usize,
    layers: Vec<LayerState>,
}

impl State {
    pub fn new() -> Self {
        let layers = (0..LAYERS)
            .map(|i| {
                if is_attention(i) {
                    LayerState::Attention { keys: Vec::new(), values: Vec::new() }
                } else {
                    LayerState::Gdn {
                        s: vec![0.0; GDN_HEADS * GDN_DIM * GDN_DIM],
                        windows: std::array::from_fn(|_| vec![0.0; (CONV - 1) * GDN_INNER]),
                    }
                }
            })
            .collect();
        State { tokens: Vec::new(), docs: Vec::new(), last_pos: 0, layers }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

/// Where weights come from: the original f32 checkpoint (quantized at load per `QuantSpec`), or
/// a file written by `convert` (viewed in place, zero-copy, from a memory map).
enum Weights {
    F32(SafeTensors<'static>, QuantSpec),
    Packed(SafeTensors<'static>),
}

/// Format tag in a packed file's safetensors metadata.
pub const PACKED_FORMAT: &str = "klm-quant-1";

impl Weights {
    fn st(&self) -> &SafeTensors<'static> {
        match self {
            Weights::F32(st, _) | Weights::Packed(st) => st,
        }
    }

    fn tensor(&self, name: &str) -> Result<safetensors::tensor::TensorView<'static>> {
        let full = match self {
            Weights::F32(..) => format!("model.{name}"),
            Weights::Packed(_) => name.to_string(),
        };
        self.st().tensor(&full).with_context(|| format!("missing tensor {full}"))
    }

    fn has(&self, name: &str) -> bool {
        self.st().tensor(name).is_ok()
    }

    /// Ablation: with KLM_QUANT_ONLY=<substring>, only matrices whose name contains it use the
    /// requested format; with KLM_QUANT_EXCEPT=<substring>, those matrices don't. The others
    /// use f16 (lossless for this model, measured). Only for the f32 source.
    fn fmt_for(&self, name: &str) -> Format {
        let Weights::F32(_, spec) = self else { unreachable!() };
        let f = if name == "lm_head" { spec.lm_head } else { spec.linear };
        if matches!(f, Format::F32 | Format::Blas) {
            return f;
        }
        if let Ok(pat) = std::env::var("KLM_QUANT_ONLY") {
            if !name.contains(&pat) {
                return Format::F16;
            }
        }
        if let Ok(pat) = std::env::var("KLM_QUANT_EXCEPT") {
            if name.contains(&pat) {
                return Format::F16;
            }
        }
        f
    }

    /// An f32 tensor from the original checkpoint, exactly as stored.
    fn raw_f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        if t.dtype() != Dtype::F32 || t.shape() != shape {
            bail!("{name}: expected F32 {shape:?}, got {:?} {:?}", t.dtype(), t.shape());
        }
        Ok(t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }

    /// A small tensor (norms, conv taps, biases, gates) as f32. Packed files store it as f16;
    /// the f32 source rounds through f16 too when the spec says `sm=f16`.
    fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        match self {
            Weights::F32(_, spec) => {
                let v = self.raw_f32(name, shape)?;
                Ok(if spec.small_f16 { v.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect() } else { v })
            }
            Weights::Packed(_) => {
                let t = self.tensor(name)?;
                if t.dtype() != Dtype::F16 || t.shape() != shape {
                    bail!("{name}: expected F16 {shape:?}, got {:?} {:?}", t.dtype(), t.shape());
                }
                Ok(t.data().chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect())
            }
        }
    }

    fn keys(&self, name: &str) -> Result<Vec<i64>> {
        let t = self.tensor(name)?;
        Ok(match t.dtype() {
            Dtype::I32 => t.data().chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64).collect(),
            Dtype::I64 => t.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect(),
            d => bail!("{name}: unexpected dtype {d:?}"),
        })
    }

    fn view<T: crate::buf::Pod>(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<Buf<T>> {
        let t = self.tensor(name)?;
        if t.dtype() != dtype || t.shape() != shape {
            bail!("{name}: expected {dtype:?} {shape:?}, got {:?} {:?}", t.dtype(), t.shape());
        }
        Ok(unsafe { crate::buf::view::<T>(t.data()) })
    }

    fn linear(&self, name: &str, out: usize, inp: usize) -> Result<Linear> {
        match self {
            Weights::F32(..) => Ok(Linear::new(self.raw_f32(&format!("{name}.weight"), &[out, inp])?, out, inp, self.fmt_for(name))),
            Weights::Packed(_) => {
                if self.has(&format!("{name}.q")) {
                    let s = self.tensor(&format!("{name}.s"))?;
                    let nb = *s.shape().last().unwrap_or(&0);
                    Ok(Linear::from_i8(
                        self.view(&format!("{name}.q"), Dtype::I8, &[out, inp])?,
                        self.view(&format!("{name}.s"), Dtype::F16, &[out, nb])?,
                        out,
                        inp,
                    ))
                } else {
                    Ok(Linear::from_f16(self.view(&format!("{name}.weight"), Dtype::F16, &[out, inp])?, out, inp))
                }
            }
        }
    }

    fn linear_bias(&self, name: &str, out: usize, inp: usize) -> Result<Linear> {
        let mut l = self.linear(name, out, inp)?;
        l.b = Some(self.f32(&format!("{name}.bias"), &[out])?);
        Ok(l)
    }

    fn table(&self, name: &str, rows: usize, dim: usize, format: TableFormat) -> Result<Table> {
        match self {
            Weights::F32(..) => Ok(Table::new(self.raw_f32(&format!("{name}.weight"), &[rows, dim])?, rows, dim, format)),
            Weights::Packed(_) => {
                let data = if self.has(&format!("{name}.q")) {
                    TableData::I8 {
                        q: self.view(&format!("{name}.q"), Dtype::I8, &[rows, dim])?,
                        scale: self.view(&format!("{name}.s"), Dtype::F16, &[rows])?,
                    }
                } else if self.has(&format!("{name}.q4")) {
                    TableData::I4 {
                        q: self.view(&format!("{name}.q4"), Dtype::U8, &[rows, dim / 2])?,
                        scale: self.view(&format!("{name}.s"), Dtype::F16, &[rows])?,
                    }
                } else {
                    TableData::F16(self.view(&format!("{name}.weight"), Dtype::F16, &[rows, dim])?)
                };
                Ok(Table { rows, dim, data })
            }
        }
    }

    /// The input embedding table and the tied output projection.
    fn embed_and_head(&self) -> Result<(Table, Linear)> {
        match self {
            Weights::F32(_, spec) => {
                let e = self.raw_f32("embed.weight", &[VOCAB, DIM])?;
                Ok((Table::new(e.clone(), VOCAB, DIM, spec.embed), Linear::new(e, VOCAB, DIM, self.fmt_for("lm_head"))))
            }
            Weights::Packed(_) => {
                if self.has("embed.weight") && !self.has("lm_head.weight") && !self.has("lm_head.q") {
                    // One f16 tensor serves both.
                    let v: Buf<u16> = self.view("embed.weight", Dtype::F16, &[VOCAB, DIM])?;
                    Ok((Table { rows: VOCAB, dim: DIM, data: TableData::F16(v.clone()) }, Linear::from_f16(v, VOCAB, DIM)))
                } else {
                    Ok((self.table("embed", VOCAB, DIM, TableFormat::F16)?, self.linear("lm_head", VOCAB, DIM)?))
                }
            }
        }
    }
}

impl Model {
    /// Load from a Hugging Face model directory (config.json + model.safetensors), quantizing
    /// per `spec`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(dir: &Path, spec: QuantSpec) -> Result<Self> {
        let (map, _) = map_safetensors(&dir.join("model.safetensors"))?;
        Self::from_f32(&read_config(dir)?, map, spec)
    }

    /// The original f32 checkpoint from its bytes and config.json's text, quantized per `spec`.
    pub fn from_f32(config: &str, backing: Backing, spec: QuantSpec) -> Result<Self> {
        let st = backing.safetensors()?;
        Self::build(config, Weights::F32(st, spec), backing)
    }

    /// Load a file written by `convert`, viewing its weights in place. config.json is read
    /// from the same directory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_packed(path: &Path) -> Result<Self> {
        let (map, _) = map_safetensors(path)?;
        let dir = path.parent().unwrap_or(Path::new("."));
        Self::from_packed(&read_config(dir)?, map).with_context(|| path.display().to_string())
    }

    /// A packed model (written by `convert`) from its bytes and config.json's text, viewing
    /// the weights in place.
    pub fn from_packed(config: &str, backing: Backing) -> Result<Self> {
        let meta = SafeTensors::read_metadata(backing.bytes())?.1;
        let fmt = meta.metadata().as_ref().and_then(|m| m.get("klm.format").cloned());
        if fmt.as_deref() != Some(PACKED_FORMAT) {
            bail!("not a {PACKED_FORMAT} file (klm.format = {fmt:?})");
        }
        let st = backing.safetensors()?;
        Self::build(config, Weights::Packed(st), backing)
    }

    /// `--format` argument of the binaries: a spec like "i8b128,lm=f16,emb=f16,ng=i8", or the
    /// path of a packed `.safetensors` file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(dir: &Path, format: &str) -> Result<Self> {
        if format.ends_with(".safetensors") {
            Self::load_packed(Path::new(format))
        } else {
            Self::load(dir, format.parse()?)
        }
    }

    /// Whether every quantized weight is viewed from the memory map (no copies).
    pub fn fully_mapped(&self) -> bool {
        let mut ok = self.lm_head.is_mapped() && self.embed.is_mapped() && self.bigram.is_mapped()
            && self.trigram.is_mapped() && self.bigram_proj.is_mapped() && self.trigram_proj.is_mapped();
        for blk in &self.blocks {
            ok &= blk.ffn_gate.is_mapped() && blk.ffn_up.is_mapped() && blk.ffn_down.is_mapped();
            ok &= match &blk.mixer {
                Mixer::Attention(a) => [&a.q_proj, &a.k_proj, &a.v_proj, &a.gate_proj, &a.o_proj].iter().all(|l| l.is_mapped()),
                Mixer::Gdn(g) => [&g.q_proj, &g.k_proj, &g.v_proj, &g.f_proj0, &g.f_proj1, &g.b_proj, &g.w_proj, &g.g_proj0, &g.g_proj1, &g.o_proj]
                    .iter().all(|l| l.is_mapped()),
            };
        }
        ok
    }

    fn build(config: &str, w: Weights, backing: Backing) -> Result<Self> {
        let cfg: serde_json::Value = serde_json::from_str(config)?;
        let num = |k: &str, d: f64| cfg.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
        for (k, want) in [("hidden_size", DIM), ("num_hidden_layers", LAYERS), ("vocab_size", VOCAB),
                          ("intermediate_size", FFN), ("attention_every", 4)] {
            if num(k, -1.0) as usize != want {
                bail!("config.json {k} = {:?}, this build supports {want}", cfg.get(k));
            }
        }
        let (rope_freqs, rope_scale) = rope_frequencies(
            num("rope_theta", 10000.0),
            num("yarn_factor", 1.0),
            num("yarn_original_max_position_embeddings", 2048.0),
        );
        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("blocks.{i}");
            let m = format!("{p}.mixer");
            let mixer = if is_attention(i) {
                let vm = w.f32(&format!("{m}.value_mix"), &[2])?;
                Mixer::Attention(Attention {
                    q_proj: w.linear(&format!("{m}.q_proj"), DIM, DIM)?,
                    k_proj: w.linear(&format!("{m}.k_proj"), KV_DIM, DIM)?,
                    v_proj: w.linear(&format!("{m}.v_proj"), KV_DIM, DIM)?,
                    gate_proj: w.linear(&format!("{m}.gate_proj"), DIM, DIM)?,
                    o_proj: w.linear(&format!("{m}.o_proj"), DIM, DIM)?,
                    q_norm: w.f32(&format!("{m}.q_norm.weight"), &[HEAD_DIM])?,
                    k_norm: w.f32(&format!("{m}.k_norm.weight"), &[HEAD_DIM])?,
                    value_mix: [vm[0], vm[1]],
                })
            } else {
                Mixer::Gdn(Gdn {
                    q_proj: w.linear(&format!("{m}.q_proj"), GDN_INNER, DIM)?,
                    k_proj: w.linear(&format!("{m}.k_proj"), GDN_INNER, DIM)?,
                    v_proj: w.linear(&format!("{m}.v_proj"), GDN_INNER, DIM)?,
                    q_conv: w.f32(&format!("{m}.q_conv1d.weight"), &[GDN_INNER, 1, CONV])?,
                    k_conv: w.f32(&format!("{m}.k_conv1d.weight"), &[GDN_INNER, 1, CONV])?,
                    v_conv: w.f32(&format!("{m}.v_conv1d.weight"), &[GDN_INNER, 1, CONV])?,
                    f_proj0: w.linear(&format!("{m}.f_proj.0"), GDN_DIM, DIM)?,
                    f_proj1: w.linear(&format!("{m}.f_proj.1"), GDN_INNER, GDN_DIM)?,
                    b_proj: w.linear(&format!("{m}.b_proj"), GDN_INNER, DIM)?,
                    w_proj: w.linear(&format!("{m}.w_proj"), GDN_INNER, DIM)?,
                    a_log: w.f32(&format!("{m}.A_log"), &[GDN_HEADS])?,
                    dt_bias: w.f32(&format!("{m}.dt_bias"), &[GDN_INNER])?,
                    g_proj0: w.linear(&format!("{m}.g_proj.0"), GDN_DIM, DIM)?,
                    g_proj1: w.linear_bias(&format!("{m}.g_proj.1"), GDN_INNER, GDN_DIM)?,
                    o_norm: w.f32(&format!("{m}.o_norm.weight"), &[GDN_DIM])?,
                    o_proj: w.linear(&format!("{m}.o_proj"), DIM, GDN_INNER)?,
                })
            };
            blocks.push(Block {
                mixer_norm: w.f32(&format!("{p}.mixer_norm.weight"), &[DIM])?,
                mixer,
                ffn_norm: w.f32(&format!("{p}.ffn_norm.weight"), &[DIM])?,
                ffn_gate: w.linear(&format!("{p}.ffn.gate"), FFN, DIM)?,
                ffn_up: w.linear(&format!("{p}.ffn.up"), FFN, DIM)?,
                ffn_down: w.linear(&format!("{p}.ffn.down"), DIM, FFN)?,
            });
        }
        let n_q = 2 * LAYERS + 1;
        let q = w.f32("attn_res_query", &[n_q, DIM])?;
        let qn = w.f32("attn_res_norm", &[n_q, DIM])?;
        let (embed, lm_head) = w.embed_and_head()?;
        let bigram_keys = w.keys("memory.bigram_keys")?;
        let trigram_keys = w.keys("memory.trigram_keys")?;
        let n_bi = bigram_keys.len();
        let n_tri = trigram_keys.len();
        let ng = match &w {
            Weights::F32(_, spec) => spec.ngram,
            Weights::Packed(_) => TableFormat::F16, // ignored: packed tables carry their format
        };
        Ok(Model {
            lm_head,
            embed,
            bigram: w.table("memory.bigram", n_bi + 1, NGRAM_DIM, ng)?,
            trigram: w.table("memory.trigram", n_tri + 1, NGRAM_DIM, ng)?,
            bigram_keys,
            trigram_keys,
            bigram_proj: w.linear("memory.bigram_proj", DIM, NGRAM_DIM)?,
            trigram_proj: w.linear("memory.trigram_proj", DIM, NGRAM_DIM)?,
            blocks,
            queries: q.iter().zip(&qn).map(|(a, b)| a * b).collect(),
            norm: w.f32("norm.weight", &[DIM])?,
            rope_freqs,
            rope_scale,
            max_context: num("max_position_embeddings", 2048.0) as usize,
            _backing: backing,
        })
    }

    /// Bytes of quantizable weights as stored in memory: linear layers (incl. lm_head) and
    /// lookup tables. Excludes the small f32 tensors (~0.8 MB) and n-gram keys (0.8 MB).
    pub fn weight_bytes(&self) -> usize {
        // Embedding and lm_head are the same tensor; when both are f16 it is stored once.
        let shared = matches!(self.embed.data, crate::quant::TableData::F16(_)) && self.lm_head.is_f16();
        let mut b = self.lm_head.bytes() + if shared { 0 } else { self.embed.bytes() } + self.bigram.bytes() + self.trigram.bytes()
            + self.bigram_proj.bytes() + self.trigram_proj.bytes();
        for blk in &self.blocks {
            b += blk.ffn_gate.bytes() + blk.ffn_up.bytes() + blk.ffn_down.bytes();
            b += match &blk.mixer {
                Mixer::Attention(a) => [&a.q_proj, &a.k_proj, &a.v_proj, &a.gate_proj, &a.o_proj].iter().map(|l| l.bytes()).sum::<usize>(),
                Mixer::Gdn(g) => [&g.q_proj, &g.k_proj, &g.v_proj, &g.f_proj0, &g.f_proj1, &g.b_proj, &g.w_proj, &g.g_proj0, &g.g_proj1, &g.o_proj]
                    .iter().map(|l| l.bytes()).sum::<usize>(),
            };
        }
        b
    }

    /// Feed `new` tokens, returning logits (T, VOCAB) for every new position if `all_logits`,
    /// else only the last position's (1, VOCAB).
    pub fn forward(&self, state: &mut State, new: &[u32], all_logits: bool) -> Vec<f32> {
        self.forward_taps(state, new, all_logits, &[]).0
    }

    /// `forward`, also returning hidden states (T, DIM) for each layer in `taps`: tap `i < LAYERS`
    /// is block `i`'s input (the attention-residual mix before its norm), tap `LAYERS` the final
    /// normed state the `lm_head` reads. Used to try the model as a title embedder.
    pub fn forward_taps(&self, state: &mut State, new: &[u32], all_logits: bool, taps: &[usize]) -> (Vec<f32>, Vec<Vec<f32>>) {
        let mut tapped: Vec<Vec<f32>> = vec![Vec::new(); taps.len()];
        let t_len = new.len();
        assert!(t_len > 0);
        let offset = state.tokens.len();

        // Document segmentation: starts, doc ids, in-document positions.
        let mut starts = vec![false; t_len];
        let mut pos = vec![0usize; t_len];
        for t in 0..t_len {
            starts[t] = if t == 0 {
                offset == 0 || state.tokens[offset - 1] == EOS
            } else {
                new[t - 1] == EOS
            };
            let prev_doc = if offset + t == 0 { 0 } else { *state.docs.last().unwrap() };
            state.docs.push(prev_doc + starts[t] as u32);
            pos[t] = if starts[t] {
                0
            } else if t == 0 {
                state.last_pos + 1
            } else {
                pos[t - 1] + 1
            };
        }
        state.tokens.extend_from_slice(new);
        state.last_pos = pos[t_len - 1];

        // Sources for Block Attention Residuals: embedding, n-gram memory, each block's output.
        let mut sources = Sources::new(t_len);
        let mut x0 = vec![0.0f32; t_len * DIM];
        for (t, &tok) in new.iter().enumerate() {
            self.embed.row(tok as usize, &mut x0[t * DIM..(t + 1) * DIM]);
        }
        sources.add(x0);
        sources.add(self.ngram(&state.tokens, offset));

        let mut v_first: Option<Vec<f32>> = None;
        for (i, block) in self.blocks.iter().enumerate() {
            let mut h = sources.mix(&self.queries[2 * i * DIM..(2 * i + 1) * DIM], None);
            for (k, _) in taps.iter().enumerate().filter(|(_, l)| **l == i) {
                tapped[k] = h.clone();
            }
            rmsnorm_rows(&mut h, Some(&block.mixer_norm), RMS_EPS, DIM);
            let out = match (&block.mixer, &mut state.layers[i]) {
                (Mixer::Attention(a), LayerState::Attention { keys, values }) => {
                    a.forward(&h, t_len, offset, &state.docs, &mut v_first, keys, values, (&self.rope_freqs, self.rope_scale))
                }
                (Mixer::Gdn(g), LayerState::Gdn { s, windows }) => g.forward(&h, t_len, &starts, &pos, s, windows),
                _ => unreachable!(),
            };
            let mut f = sources.mix(&self.queries[(2 * i + 1) * DIM..(2 * i + 2) * DIM], Some(&out));
            rmsnorm_rows(&mut f, Some(&block.ffn_norm), RMS_EPS, DIM);
            let mut g = block.ffn_gate.forward(&f, t_len);
            let u = block.ffn_up.forward(&f, t_len);
            silu_in_place(&mut g);
            for (gv, uv) in g.iter_mut().zip(&u) {
                *gv *= uv;
            }
            let mut y = block.ffn_down.forward(&g, t_len);
            for (yv, ov) in y.iter_mut().zip(&out) {
                *yv += ov;
            }
            sources.add(y);
        }
        let mut x = sources.mix(&self.queries[2 * LAYERS * DIM..], None);
        rmsnorm_rows(&mut x, Some(&self.norm), RMS_EPS, DIM);
        for (k, _) in taps.iter().enumerate().filter(|(_, l)| **l == LAYERS) {
            tapped[k] = x.clone();
        }
        let logits = if all_logits {
            self.lm_head.forward(&x, t_len)
        } else {
            self.lm_head.forward(&x[(t_len - 1) * DIM..], 1)
        };
        (logits, tapped)
    }

    /// N-gram memory output for tokens[offset..], given the whole token history.
    fn ngram(&self, tokens: &[u32], offset: usize) -> Vec<f32> {
        let t_len = tokens.len() - offset;
        let v = VOCAB as i64;
        let mut bi = vec![0.0f32; t_len * NGRAM_DIM];
        let mut tri = vec![0.0f32; t_len * NGRAM_DIM];
        for t in 0..t_len {
            let g = offset + t;
            let tok = tokens[g] as i64;
            let mut p1 = if g >= 1 { tokens[g - 1] as i64 } else { 0 };
            let mut p2 = if g >= 2 { tokens[g - 2] as i64 } else { 0 };
            if p1 == EOS as i64 {
                p1 = 0;
                p2 = 0;
            }
            if p2 == EOS as i64 {
                p2 = 0;
            }
            let rb = lookup(&self.bigram_keys, p1 * v + tok);
            let rt = lookup(&self.trigram_keys, (p2 * v + p1) * v + tok);
            self.bigram.row(rb, &mut bi[t * NGRAM_DIM..(t + 1) * NGRAM_DIM]);
            self.trigram.row(rt, &mut tri[t * NGRAM_DIM..(t + 1) * NGRAM_DIM]);
        }
        let mut out = self.bigram_proj.forward(&bi, t_len);
        let o2 = self.trigram_proj.forward(&tri, t_len);
        for (a, b) in out.iter_mut().zip(&o2) {
            *a += b;
        }
        out
    }
}

/// Row of `query` in the sorted key bank: p + 1 on a hit, 0 (the "unknown" row) otherwise.
fn lookup(keys: &[i64], query: i64) -> usize {
    match keys.binary_search(&query) {
        Ok(p) => p + 1,
        Err(_) => 0,
    }
}

struct Sources {
    t_len: usize,
    values: Vec<Vec<f32>>,
    normed: Vec<Vec<f32>>,
}

impl Sources {
    fn new(t_len: usize) -> Self {
        Sources { t_len, values: Vec::with_capacity(LAYERS + 2), normed: Vec::with_capacity(LAYERS + 2) }
    }

    fn add(&mut self, v: Vec<f32>) {
        let mut n = v.clone();
        rmsnorm_rows(&mut n, None, RMS_EPS, DIM);
        self.values.push(v);
        self.normed.push(n);
    }

    /// Softmax mix of the sources weighted by query . RMSNorm(source), with `partial` as one
    /// more source when given.
    fn mix(&self, query: &[f32], partial: Option<&[f32]>) -> Vec<f32> {
        let n = self.values.len();
        let mut out = vec![0.0f32; self.t_len * DIM];
        let mut logits = vec![0.0f32; n + 1];
        let mut pn = vec![0.0f32; DIM];
        for t in 0..self.t_len {
            let r = t * DIM..(t + 1) * DIM;
            for i in 0..n {
                logits[i] = dot(&self.normed[i][r.clone()], query);
            }
            let m = if let Some(p) = partial {
                pn.copy_from_slice(&p[r.clone()]);
                rmsnorm_rows(&mut pn, None, RMS_EPS, DIM);
                logits[n] = dot(&pn, query);
                n + 1
            } else {
                n
            };
            softmax(&mut logits[..m]);
            let o = &mut out[r.clone()];
            for i in 0..n {
                let w = logits[i];
                for (ov, sv) in o.iter_mut().zip(&self.values[i][r.clone()]) {
                    *ov += w * sv;
                }
            }
            if let Some(p) = partial {
                let w = logits[n];
                for (ov, pv) in o.iter_mut().zip(&p[r.clone()]) {
                    *ov += w * pv;
                }
            }
        }
        out
    }
}

impl Attention {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &[f32],
        t_len: usize,
        offset: usize,
        docs: &[u32],
        v_first: &mut Option<Vec<f32>>,
        keys: &mut Vec<f32>,
        values: &mut Vec<f32>,
        (freqs, rscale): (&[f32], f32),
    ) -> Vec<f32> {
        let mut q = self.q_proj.forward(x, t_len);
        let mut k = self.k_proj.forward(x, t_len);
        let v = self.v_proj.forward(x, t_len);
        let gate = self.gate_proj.forward(x, t_len);
        let vf = v_first.get_or_insert_with(|| v.clone());
        let [m0, m1] = self.value_mix;
        let mixed: Vec<f32> = v.iter().zip(vf.iter()).map(|(a, b)| m0 * a + m1 * b).collect();
        rmsnorm_rows(&mut q, Some(&self.q_norm), RMS_EPS, HEAD_DIM);
        rmsnorm_rows(&mut k, Some(&self.k_norm), RMS_EPS, HEAD_DIM);
        for t in 0..t_len {
            let p = (offset + t) as f32;
            for h in q[t * DIM..(t + 1) * DIM].chunks_mut(HEAD_DIM) {
                rope(h, p, freqs, rscale);
            }
            for h in k[t * KV_DIM..(t + 1) * KV_DIM].chunks_mut(HEAD_DIM) {
                rope(h, p, freqs, rscale);
            }
        }
        keys.extend_from_slice(&k);
        values.extend_from_slice(&mixed);

        let total = offset + t_len;
        let scale = (HEAD_DIM as f32).powf(-0.5);
        let mut out = vec![0.0f32; t_len * DIM];
        let outp = SendPtr(out.as_mut_ptr());
        let (keys, values) = (&*keys, &*values);
        crate::pool::par_for(ATT_HEADS, &|h| {
            let outp = outp;
            let kvh = h / (ATT_HEADS / KV_HEADS);
            let mut scores = vec![0.0f32; total];
            for t in 0..t_len {
                let g = offset + t;
                let doc = docs[g];
                // Positions of this document are contiguous and end at g.
                let mut start = g;
                while start > 0 && docs[start - 1] == doc {
                    start -= 1;
                }
                let qh = &q[t * DIM + h * HEAD_DIM..t * DIM + (h + 1) * HEAD_DIM];
                let s = &mut scores[start..=g];
                for (j, sc) in s.iter_mut().enumerate() {
                    let kj = &keys[(start + j) * KV_DIM + kvh * HEAD_DIM..][..HEAD_DIM];
                    *sc = dot(qh, kj) * scale;
                }
                softmax(s);
                // SAFETY: head h owns output columns h*HEAD_DIM..(h+1)*HEAD_DIM.
                let oh = unsafe { std::slice::from_raw_parts_mut(outp.0.add(t * DIM + h * HEAD_DIM), HEAD_DIM) };
                for (j, &w) in s.iter().enumerate() {
                    let vj = &values[(start + j) * KV_DIM + kvh * HEAD_DIM..][..HEAD_DIM];
                    for (o, vv) in oh.iter_mut().zip(vj) {
                        *o += w * vv;
                    }
                }
            }
        });
        let mut gate = gate;
        sigmoid_in_place(&mut gate);
        for (o, g) in out.iter_mut().zip(&gate) {
            *o *= g;
        }
        self.o_proj.forward(&out, t_len)
    }
}

/// RoPE inverse frequencies (HEAD_DIM/2) and the cos/sin scale; yarn_factor > 1 is YaRN
/// (arXiv 2309.00071), as in KLM 1.6-Chat's `rope_frequencies`.
fn rope_frequencies(theta: f64, yarn_factor: f64, original_len: f64) -> (Vec<f32>, f32) {
    let hd = HEAD_DIM as f64;
    let freqs: Vec<f32> =
        (0..HEAD_DIM / 2).map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / HEAD_DIM as f32)).collect();
    if yarn_factor == 1.0 {
        return (freqs, 1.0);
    }
    let turns = |r: f64| hd * (original_len / (r * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln());
    let low = turns(32.0).floor().max(0.0);
    let high = turns(1.0).ceil().min(hd - 1.0);
    let freqs = freqs
        .iter()
        .enumerate()
        .map(|(i, &f)| {
            let ramp = ((i as f32 - low as f32) / (high - low).max(1e-3) as f32).clamp(0.0, 1.0);
            f / yarn_factor as f32 * ramp + f * (1.0 - ramp)
        })
        .collect();
    (freqs, (0.1 * yarn_factor.ln() + 1.0) as f32)
}

/// Half-rotation RoPE on one head at absolute position `p`.
fn rope(x: &mut [f32], p: f32, freqs: &[f32], scale: f32) {
    let half = x.len() / 2;
    for i in 0..half {
        let (sin, cos) = (p * freqs[i]).sin_cos();
        let (sin, cos) = (sin * scale, cos * scale);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = b * cos + a * sin;
    }
}

impl Gdn {
    fn forward(
        &self,
        x: &[f32],
        t_len: usize,
        starts: &[bool],
        pos: &[usize],
        s: &mut [f32],
        windows: &mut [Vec<f32>; 3],
    ) -> Vec<f32> {
        let mut q = short_conv(&self.q_conv, self.q_proj.forward(x, t_len), t_len, pos, &mut windows[0]);
        let mut k = short_conv(&self.k_conv, self.k_proj.forward(x, t_len), t_len, pos, &mut windows[1]);
        let v = short_conv(&self.v_conv, self.v_proj.forward(x, t_len), t_len, pos, &mut windows[2]);
        let qscale = (GDN_DIM as f32).powf(-0.5);
        for h in q.chunks_mut(GDN_DIM) {
            l2norm(h);
            h.iter_mut().for_each(|x| *x *= qscale);
        }
        for h in k.chunks_mut(GDN_DIM) {
            l2norm(h);
        }
        // log decay
        let mut gl = self.f_proj1.forward(&self.f_proj0.forward(x, t_len), t_len);
        // (The exps of each step run over the whole slice: four at a time on wasm.)
        let ceiling = (-DECAY_FLOOR).ln();
        gl.iter_mut().enumerate().for_each(|(idx, g)| *g += self.dt_bias[idx % GDN_INNER]);
        // softplus(s.max(-20)), PyTorch's with threshold 20
        let mut e: Vec<f32> = gl.iter().map(|s| s.max(-20.0)).collect();
        exp_in_place(&mut e);
        for (idx, (g, e)) in gl.iter_mut().zip(&mut e).enumerate() {
            let (s, x) = (*g, g.max(-20.0));
            let softplus = if x > 20.0 { x } else { e.ln_1p() };
            let log_act = if s < -20.0 { s } else { softplus.ln() };
            let log_mag = self.a_log[idx % GDN_INNER / GDN_DIM] + log_act;
            *g = log_mag;
            *e = log_mag.min(ceiling);
        }
        exp_in_place(&mut e);
        for (g, e) in gl.iter_mut().zip(&e) {
            *g = if *g >= ceiling { DECAY_FLOOR } else { -e };
        }
        // decay factors e^g, used by the recurrence below
        exp_in_place(&mut gl);
        let mut b = self.b_proj.forward(x, t_len);
        sigmoid_in_place(&mut b);
        let mut w = self.w_proj.forward(x, t_len);
        sigmoid_in_place(&mut w);

        let mut o = vec![0.0f32; t_len * GDN_INNER];
        // Heads are independent: one task per head, each walks all T steps of its own state.
        let op = SendPtr(o.as_mut_ptr());
        let sp = SendPtr(s.as_mut_ptr());
        crate::pool::par_for(GDN_HEADS, &|h| {
            let (op, sp) = (op, sp);
            // SAFETY: head h owns state rows h*K..(h+1)*K and output columns h*K..(h+1)*K.
            let sh = unsafe { std::slice::from_raw_parts_mut(sp.0.add(h * GDN_DIM * GDN_DIM), GDN_DIM * GDN_DIM) };
            let mut erase = [0.0f32; GDN_DIM];
            let mut bk = [0.0f32; GDN_DIM];
            let mut decay = [0.0f32; GDN_DIM];
            for t in 0..t_len {
                let r = t * GDN_INNER + h * GDN_DIM..t * GDN_INNER + (h + 1) * GDN_DIM;
                let (qt, kt, vt, gt, bt, wt) =
                    (&q[r.clone()], &k[r.clone()], &v[r.clone()], &gl[r.clone()], &b[r.clone()], &w[r.clone()]);
                for i in 0..GDN_DIM {
                    decay[i] = if starts[t] { 0.0 } else { gt[i] };
                    bk[i] = bt[i] * kt[i];
                }
                // S <- diag(e^g) S ; erase = (b*k)^T S
                erase.fill(0.0);
                for kk in 0..GDN_DIM {
                    let row = &mut sh[kk * GDN_DIM..(kk + 1) * GDN_DIM];
                    let d = decay[kk];
                    let c = bk[kk];
                    for (sv, e) in row.iter_mut().zip(erase.iter_mut()) {
                        *sv *= d;
                        *e += c * *sv;
                    }
                }
                // u = w*v - erase ; S += k u^T ; o = q^T S
                for vv in 0..GDN_DIM {
                    erase[vv] = wt[vv] * vt[vv] - erase[vv];
                }
                let oh = unsafe { std::slice::from_raw_parts_mut(op.0.add(r.start), GDN_DIM) };
                for kk in 0..GDN_DIM {
                    let row = &mut sh[kk * GDN_DIM..(kk + 1) * GDN_DIM];
                    let kc = kt[kk];
                    let qc = qt[kk];
                    for ((sv, u), ov) in row.iter_mut().zip(erase.iter()).zip(oh.iter_mut()) {
                        *sv += kc * u;
                        *ov += qc * *sv;
                    }
                }
            }
        });
        rmsnorm_rows(&mut o, Some(&self.o_norm), GDN_NORM_EPS, GDN_DIM);
        let mut gate = self.g_proj1.forward(&self.g_proj0.forward(x, t_len), t_len);
        sigmoid_in_place(&mut gate);
        for (ov, g) in o.iter_mut().zip(&gate) {
            *ov *= g;
        }
        self.o_proj.forward(&o, t_len)
    }
}

/// Causal depthwise conv (width CONV) + SiLU that never reaches past a document start.
/// `window` holds the previous CONV-1 raw inputs and is updated.
fn short_conv(weight: &[f32], x: Vec<f32>, t_len: usize, pos: &[usize], window: &mut Vec<f32>) -> Vec<f32> {
    let c = GDN_INNER;
    let mut ext = Vec::with_capacity((CONV - 1 + t_len) * c);
    ext.extend_from_slice(window);
    ext.extend_from_slice(&x);
    let mut out = vec![0.0f32; t_len * c];
    for t in 0..t_len {
        for j in 0..CONV {
            let lag = CONV - 1 - j;
            if pos[t] < lag {
                continue;
            }
            let src = &ext[(t + j) * c..(t + j + 1) * c];
            for (ch, (o, xv)) in out[t * c..(t + 1) * c].iter_mut().zip(src).enumerate() {
                *o += xv * weight[ch * CONV + j];
            }
        }
    }
    silu_in_place(&mut out);
    window.copy_from_slice(&ext[t_len * c..]);
    out
}

fn rmsnorm_rows(x: &mut [f32], w: Option<&[f32]>, eps: f32, dim: usize) {
    for row in x.chunks_mut(dim) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let r = 1.0 / (ms + eps).sqrt();
        match w {
            Some(w) => row.iter_mut().zip(w).for_each(|(v, wv)| *v *= r * wv),
            None => row.iter_mut().for_each(|v| *v *= r),
        }
    }
}

fn l2norm(x: &mut [f32]) {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
    x.iter_mut().for_each(|v| *v *= r);
}

pub fn softmax(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    x.iter_mut().for_each(|v| *v -= m);
    exp_in_place(x);
    let mut sum = 0.0;
    for v in x.iter() {
        sum += *v;
    }
    x.iter_mut().for_each(|v| *v /= sum);
}

/// 1 / (1 + e^-x) for every element.
fn sigmoid_in_place(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = -*v);
    exp_in_place(x);
    x.iter_mut().for_each(|v| *v = 1.0 / (1.0 + *v));
}

/// x * sigmoid(x) for every element.
fn silu_in_place(x: &mut [f32]) {
    let mut s = x.to_vec();
    sigmoid_in_place(&mut s);
    x.iter_mut().zip(&s).for_each(|(v, s)| *v *= s);
}
