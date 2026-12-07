//! Linear layers with f32, f16 or FP8-E4M3 weights, and portable SIMD-friendly kernels.
//!
//! Weights are (out, inp) row-major as in PyTorch; y = x W^T. Decode (one token) is a
//! matrix-vector product that streams the weights once, so its speed is set by bytes per weight.
//! Kernels are plain Rust written so LLVM vectorizes them on any target (NEON on ARMv8.0, which
//! covers the Raspberry Pi 5's Cortex-A76): half-precision formats are widened to f32 with integer
//! shifts and one exact multiply by a power of two, then accumulated in f32 with FMA.

use crate::buf::{Buf, bytes_of};
use rayon::prelude::*;
use safetensors::Dtype;
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// f32 weights through Apple Accelerate (AMX); macOS only.
    Blas,
    /// f32 weights, portable kernels.
    F32,
    /// IEEE half weights (round to nearest even), f32 accumulation.
    F16,
    /// FP8 E4M3 (OCP, max 448) weights with one f32 scale per block of this many consecutive
    /// weights in a row (0 = one scale per row).
    F8(usize),
    /// FP7 E3M3 weights, one unsigned E4M4 scale per 8 weights (relative to an f32 scale per
    /// row), packed into exactly 8 bits per weight: each byte holds a 7-bit weight plus one
    /// bit of its block's scale.
    F7,
    /// Accuracy experiment only: like F8(block), but each block scale rounded to a UE4M4
    /// multiple of an f32 row scale, as an 8-bit block scale would be (stored as f32 here,
    /// so `bytes()` overstates its size).
    F8S8(usize),
    /// int8 weights with one f32 scale per block of this many weights (16 or 32 for the fast
    /// kernel). Activations are quantized to int8 per block, per token, and the dot product
    /// runs on the packed bytes with `sdot` (int8x16 -> int32 multiply-accumulate).
    I8(usize),
}

impl FromStr for Format {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "blas" => Format::Blas,
            "f32" => Format::F32,
            "f16" => Format::F16,
            "f8" | "f8b16" => Format::F8(16),
            "f8b32" => Format::F8(32),
            "f8row" => Format::F8(0),
            "f7" => Format::F7,
            "f8b16s8" => Format::F8S8(16),
            "f8b32s8" => Format::F8S8(32),
            "i8" | "i8b32" => Format::I8(32),
            "i8b16" => Format::I8(16),
            "i8b64" => Format::I8(64),
            "i8b128" => Format::I8(128),
            "i8row" => Format::I8(0),
            _ => anyhow::bail!("unknown weight format {s:?} (blas, f32, f16, f8b16, f8b32, f8row, f7, i8b16, i8b32, i8b64, i8b128, i8row)"),
        })
    }
}

enum Store {
    F32(Buf<f32>),
    F16(Buf<u16>),
    /// `scale` has inp/block entries per row and is pre-multiplied by 2^8: kernels decode
    /// E4M3 to (true value) * 2^-8 by placing its bits in a half (or f32 at 2^-120).
    F8 { q: Vec<u8>, scale: Vec<f32>, block: usize },
    /// See `Format::F7`. `row_scale` is pre-multiplied by 2^12 (kernels decode E3M3 as
    /// value * 2^-12 halves).
    F7 { packed: Vec<u8>, row_scale: Vec<f32> },
    /// `scale` is f16 bits, one per `block` weights (block = inp for per-row).
    I8 { q: Buf<i8>, scale: Buf<u16>, block: usize },
}

pub struct Linear {
    w: Store,
    blas: bool,
    pub b: Option<Vec<f32>>,
    pub out: usize,
    pub inp: usize,
}

/// Rows per parallel task.
const ROWS: usize = 64;

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

impl Linear {
    pub fn new(w: Vec<f32>, out: usize, inp: usize, format: Format) -> Self {
        assert_eq!(w.len(), out * inp);
        let store = match format {
            Format::Blas | Format::F32 => Store::F32(w.into()),
            Format::F16 => Store::F16(w.par_iter().map(|&v| f32_to_f16(v)).collect::<Vec<_>>().into()),
            Format::F8(block) | Format::F8S8(block) => {
                let s8 = matches!(format, Format::F8S8(_));
                let block = if block == 0 { inp } else { block };
                assert_eq!(inp % block, 0, "block {block} must divide {inp}");
                let raw: Vec<f32> =
                    w.chunks(block).map(|r| r.iter().fold(0.0f32, |m, v| m.max(v.abs())) / E4M3_MAX).collect();
                let scale: Vec<f32> = if !s8 {
                    raw.iter().map(|&s| if s > 0.0 { s } else { 1.0 }).collect()
                } else {
                    let scale = raw;
                    // block scale = row_base * UE4M4 code, row_base = row max scale. Round the
                    // code up so the block max still fits in E4M3's range.
                    let nb = inp / block;
                    scale
                        .chunks(nb)
                        .flat_map(|rs| {
                            let base = rs.iter().fold(0.0f32, |m, &v| m.max(v));
                            let base = if base > 0.0 { base } else { 1.0 };
                            rs.iter().map(move |&v| {
                                if v == 0.0 {
                                    return base; // all-zero block: any nonzero scale works
                                }
                                let mut c = nearest_code(v / base, 0xff, ue4m4_to_f32);
                                while c < 0xff && ue4m4_to_f32(c) * base < v {
                                    c += 1;
                                }
                                ue4m4_to_f32(c) * base
                            })
                        })
                        .collect()
                };
                let q = w
                    .par_chunks(block)
                    .zip(&scale)
                    .flat_map_iter(|(r, &s)| r.iter().map(move |&v| f32_to_e4m3(v / s)))
                    .collect();
                Store::F8 { q, scale: scale.iter().map(|s| s * 256.0).collect(), block }
            }
            Format::I8(block) => {
                // 0 = one scale per row; a block wider than the row also means per row.
                let block = if block == 0 || block > inp { inp } else { block };
                assert_eq!(inp % block, 0, "block {block} must divide {inp}");
                assert!(block == 16 || block % 32 == 0, "int8 block must be 16 or a multiple of 32");
                let mut q = vec![0i8; w.len()];
                let mut scale = vec![0u16; w.len() / block];
                quantize_i8_f16(&w, block, &mut q, &mut scale);
                Store::I8 { q: q.into(), scale: scale.into(), block }
            }
            Format::F7 => {
                assert_eq!(inp % 16, 0, "F7 needs rows that are a multiple of 16");
                let (packed, row_scale): (Vec<Vec<u8>>, Vec<f32>) = w.par_chunks(inp).map(quantize_f7_row).unzip();
                Store::F7 { packed: packed.concat(), row_scale }
            }
        };
        if format == Format::Blas && !cfg!(target_os = "macos") {
            panic!("Format::Blas needs Apple Accelerate (macOS)");
        }
        Linear { w: store, blas: format == Format::Blas, b: None, out, inp }
    }

    /// f16 weights from existing storage (e.g. a memory-mapped file).
    pub fn from_f16(w: Buf<u16>, out: usize, inp: usize) -> Self {
        assert_eq!(w.len(), out * inp);
        Linear { w: Store::F16(w), blas: false, b: None, out, inp }
    }

    /// int8 weights + f16 block scales from existing storage; block size = inp / scales per row.
    pub fn from_i8(q: Buf<i8>, scale: Buf<u16>, out: usize, inp: usize) -> Self {
        assert_eq!(q.len(), out * inp);
        assert_eq!(scale.len() % out, 0);
        let block = inp / (scale.len() / out);
        assert_eq!(block * (scale.len() / out), inp);
        Linear { w: Store::I8 { q, scale, block }, blas: false, b: None, out, inp }
    }

    /// Tensors to serialize this layer under `name` (formats with at most f16 precision only).
    pub fn export(&self, name: &str) -> anyhow::Result<Vec<(String, Dtype, Vec<usize>, Vec<u8>)>> {
        let mut t = match &self.w {
            Store::F16(w) => vec![(format!("{name}.weight"), Dtype::F16, vec![self.out, self.inp], bytes_of(w))],
            Store::I8 { q, scale, block } => vec![
                (format!("{name}.q"), Dtype::I8, vec![self.out, self.inp], bytes_of(q)),
                (format!("{name}.s"), Dtype::F16, vec![self.out, self.inp / block], bytes_of(scale)),
            ],
            _ => anyhow::bail!("{name}: only f16 and int8 layers can be serialized"),
        };
        if let Some(b) = &self.b {
            let h: Vec<u16> = b.iter().map(|&v| f32_to_f16(v)).collect();
            t.push((format!("{name}.bias"), Dtype::F16, vec![b.len()], bytes_of(&h)));
        }
        Ok(t)
    }

    /// Whether the weights are borrowed from a memory map.
    pub fn is_mapped(&self) -> bool {
        match &self.w {
            Store::F32(w) => w.is_mapped(),
            Store::F16(w) => w.is_mapped(),
            Store::I8 { q, scale, .. } => q.is_mapped() && scale.is_mapped(),
            _ => false,
        }
    }

    pub fn is_f16(&self) -> bool {
        matches!(self.w, Store::F16(_))
    }

    pub fn bytes(&self) -> usize {
        match &self.w {
            Store::F32(w) => w.len() * 4,
            Store::F16(w) => w.len() * 2,
            Store::F8 { q, scale, .. } => q.len() + scale.len() * 4,
            Store::F7 { packed, row_scale } => packed.len() + row_scale.len() * 4,
            Store::I8 { q, scale, .. } => q.len() + scale.len() * 2,
        }
    }

    pub fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), t * self.inp);
        let mut y = if self.blas { self.forward_blas(x, t) } else { self.forward_native(x, t) };
        if let Some(b) = &self.b {
            for row in y.chunks_mut(self.out) {
                row.iter_mut().zip(b).for_each(|(v, bb)| *v += bb);
            }
        }
        y
    }

    #[cfg(target_os = "macos")]
    fn forward_blas(&self, x: &[f32], t: usize) -> Vec<f32> {
        let Store::F32(w) = &self.w else { unreachable!() };
        let (inp, out) = (self.inp as i32, self.out as i32);
        let mut y = vec![0.0f32; t * self.out];
        unsafe {
            if t == 1 {
                accel::cblas_sgemv(101, 111, out, inp, 1.0, w.as_ptr(), inp, x.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1);
            } else {
                accel::cblas_sgemm(101, 111, 112, t as i32, out, inp, 1.0, x.as_ptr(), inp, w.as_ptr(), inp, 0.0,
                                   y.as_mut_ptr(), out);
            }
        }
        y
    }

    #[cfg(not(target_os = "macos"))]
    fn forward_blas(&self, _x: &[f32], _t: usize) -> Vec<f32> {
        unreachable!()
    }

    fn forward_native(&self, x: &[f32], t: usize) -> Vec<f32> {
        let inp = self.inp;
        if let Store::I8 { q, scale, block } = &self.w {
            return self.forward_i8(q, scale, *block, x, t);
        }
        if t == 1 {
            let mut y = vec![0.0f32; self.out];
            let yp = SendPtr(y.as_mut_ptr());
            crate::pool::par_for(self.out.div_ceil(ROWS), &|ci| {
                let yp = yp;
                for row in ci * ROWS..((ci + 1) * ROWS).min(self.out) {
                    // SAFETY: each task writes a disjoint range of rows
                    unsafe { *yp.0.add(row) = self.row_dot(row, x) };
                }
            });
            return y;
        }
        // Several tokens: decode each weight row once into f32, dot it with every token.
        // Computed transposed (out, t) so parallel tasks own contiguous memory.
        let mut yt = vec![0.0f32; self.out * t];
        yt.par_chunks_mut(ROWS * t).enumerate().for_each(|(ci, yc)| {
            let mut buf = vec![0.0f32; inp];
            for (r, yr) in yc.chunks_mut(t).enumerate() {
                let row = ci * ROWS + r;
                let w: &[f32] = match &self.w {
                    Store::F32(w) => &w[row * inp..(row + 1) * inp],
                    Store::F16(w) => {
                        decode_f16(&w[row * inp..(row + 1) * inp], &mut buf);
                        &buf
                    }
                    Store::F8 { q, scale, block } => {
                        let nb = inp / block;
                        decode_e4m3(&q[row * inp..(row + 1) * inp], &scale[row * nb..(row + 1) * nb], *block, &mut buf);
                        &buf
                    }
                    Store::F7 { packed, row_scale } => {
                        decode_f7(&packed[row * inp..(row + 1) * inp], row_scale[row], &mut buf);
                        &buf
                    }
                    Store::I8 { .. } => unreachable!(),
                };
                for (ti, yv) in yr.iter_mut().enumerate() {
                    *yv = dot(w, &x[ti * inp..(ti + 1) * inp]);
                }
            }
        });
        let mut y = vec![0.0f32; t * self.out];
        for o in 0..self.out {
            for ti in 0..t {
                y[ti * self.out + o] = yt[o * t + ti];
            }
        }
        y
    }

    /// int8 path: quantize the activations once, then every weight row is dotted with them
    /// on packed int8 (no weight unpacking).
    fn forward_i8(&self, q: &[i8], scale: &[u16], block: usize, x: &[f32], t: usize) -> Vec<f32> {
        let (inp, out) = (self.inp, self.out);
        let nb = inp / block;
        // Activations are quantized in blocks of 32 (16 for 16-blocks), independent of how
        // coarse the weight scales are.
        let xblock = if block == 16 { 16 } else { 32 };
        let nxb = inp / xblock;
        let mut xq = vec![0i8; x.len()];
        let mut xs = vec![0.0f32; x.len() / xblock];
        quantize_i8(x, xblock, &mut xq, &mut xs);
        let mut y = vec![0.0f32; t * out];
        let yp = SendPtr(y.as_mut_ptr());
        crate::pool::par_for(out.div_ceil(ROWS), &|ci| {
            let yp = yp;
            let rows = ci * ROWS..((ci + 1) * ROWS).min(out);
            // wasm: a few tokens at a time against every row of this task, each weight vector
            // loaded once for those tokens (one thread: prefill is bound by instructions).
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if xblock == 32 && block % 32 == 0 {
                let ws: Vec<f32> = scale[rows.start * nb..rows.end * nb].iter().map(|&h| f16_to_f32(h)).collect();
                let mut ti = 0;
                while ti < t {
                    let n = (t - ti).min(wasm::TOKENS);
                    let (xqt, xst) = (&xq[ti * inp..(ti + n) * inp], &xs[ti * nxb..(ti + n) * nxb]);
                    for (r, row) in rows.clone().enumerate() {
                        let mut v = [0.0f32; wasm::TOKENS];
                        wasm::dot_i8_nested(&q[row * inp..(row + 1) * inp], &ws[r * nb..(r + 1) * nb], xqt, xst, block / 32, &mut v[..n]);
                        for (k, &v) in v[..n].iter().enumerate() {
                            // SAFETY: each task writes a disjoint set of output columns
                            unsafe { *yp.0.add((ti + k) * out + row) = v };
                        }
                    }
                    ti += n;
                }
                return;
            }
            let mut wsr = vec![0.0f32; nb];
            for row in rows {
                let wr = &q[row * inp..(row + 1) * inp];
                wsr.iter_mut().zip(&scale[row * nb..(row + 1) * nb]).for_each(|(o, &h)| *o = f16_to_f32(h));
                for ti in 0..t {
                    let v = dot_i8(wr, &wsr, &xq[ti * inp..(ti + 1) * inp], &xs[ti * nxb..(ti + 1) * nxb], block, xblock);
                    // SAFETY: each task writes a disjoint set of output columns
                    unsafe { *yp.0.add(ti * out + row) = v };
                }
            }
        });
        y
    }

    #[inline]
    fn row_dot(&self, row: usize, x: &[f32]) -> f32 {
        let inp = self.inp;
        match &self.w {
            Store::F32(w) => dot(&w[row * inp..(row + 1) * inp], x),
            Store::F16(w) => dot_f16(&w[row * inp..(row + 1) * inp], x),
            Store::F8 { q, scale, block } => {
                let nb = inp / block;
                dot_e4m3(&q[row * inp..(row + 1) * inp], &scale[row * nb..(row + 1) * nb], *block, x)
            }
            Store::F7 { packed, row_scale } => dot_f7(&packed[row * inp..(row + 1) * inp], x) * row_scale[row],
            Store::I8 { .. } => unreachable!("int8 goes through forward_i8"),
        }
    }
}

#[cfg(target_os = "macos")]
mod accel {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        pub fn cblas_sgemv(order: i32, trans: i32, m: i32, n: i32, alpha: f32, a: *const f32, lda: i32,
                           x: *const f32, incx: i32, beta: f32, y: *mut f32, incy: i32);
        #[allow(clippy::too_many_arguments)]
        pub fn cblas_sgemm(order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32,
                           lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32);
    }
}

const L: usize = 16; // accumulator lanes: 4 NEON registers

/// Dot product with 16 independent accumulators so it vectorizes (float adds aren't reassociated).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if a.len() == b.len() {
        return wasm::dot(a, b);
    }
    #[cfg(target_arch = "x86_64")]
    if *HAS_AVX2 && a.len() == b.len() {
        return unsafe { avx2::dot(a, b) };
    }
    let n = a.len() / L * L;
    let mut acc = [0.0f32; L];
    for (ca, cb) in a[..n].chunks_exact(L).zip(b[..n].chunks_exact(L)) {
        for i in 0..L {
            acc[i] = ca[i].mul_add(cb[i], acc[i]);
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for i in n..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// `x = x.exp()` for every element, with the same results as `f32::exp` (on wasm, four at a
/// time: an exact SIMD copy of the scalar `expf`).
pub fn exp_in_place(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    wasm::exp_in_place(x);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    x.iter_mut().for_each(|v| *v = v.exp());
}

// ---- f16 ----

/// 2^112: rebias a half's exponent field placed in an f32 (127 - 15 = 112).
const F16_REBIAS: f32 = f32::from_bits((127 + 112) << 23);

/// Exact half -> f32 for finite halves, normal or subnormal, using only integer ops and one
/// multiply (no f16 hardware or unstable `f16` type needed). Needs denormals not flushed to zero.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let h = h as u32;
    f32::from_bits(((h & 0x8000) << 16) | ((h & 0x7fff) << 13)) * F16_REBIAS
}

pub fn f32_to_f16(x: f32) -> u16 {
    let sign = ((x.to_bits() >> 16) & 0x8000) as u16;
    let a = x.abs();
    if a.is_nan() {
        return 0x7e00;
    }
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    if a < 6.103_515_6e-5 {
        // subnormal half: multiples of 2^-24
        return sign | (a * 16_777_216.0).round_ties_even() as u16;
    }
    let bits = a.to_bits();
    let e = (bits >> 23) as i32 - 127 + 15;
    let m = bits & 0x7f_ffff;
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1; // a carry into the exponent is still correct
    }
    sign | h as u16
}

#[inline]
fn dot_f16(w: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if w.len() % 16 == 0 && w.len() == x.len() {
        return unsafe { neon::dot_f16(w.as_ptr(), x.as_ptr(), w.len() / 16) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if w.len() == x.len() {
        return wasm::dot_f16(w, x);
    }
    #[cfg(target_arch = "x86_64")]
    if *HAS_AVX2 && w.len() == x.len() {
        return unsafe { avx2::dot_f16(w, x) };
    }
    let n = w.len() / L * L;
    let mut acc = [0.0f32; L];
    for (cw, cx) in w[..n].chunks_exact(L).zip(x[..n].chunks_exact(L)) {
        for i in 0..L {
            acc[i] = f16_to_f32(cw[i]).mul_add(cx[i], acc[i]);
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for i in n..w.len() {
        s += f16_to_f32(w[i]) * x[i];
    }
    s
}

fn decode_f16(w: &[u16], out: &mut [f32]) {
    out.iter_mut().zip(w).for_each(|(o, &h)| *o = f16_to_f32(h));
}

// ---- FP8 E4M3 (OCP): 1 sign, 4 exponent (bias 7), 3 mantissa; no infinities, 0x7f/0xff NaN ----

pub const E4M3_MAX: f32 = 448.0;
/// 2^120: rebias an E4M3 exponent field placed in an f32 (127 - 7 = 120).
const E4M3_REBIAS: f32 = f32::from_bits((127 + 120) << 23);

#[inline(always)]
pub fn e4m3_to_f32(b: u8) -> f32 {
    let b = b as u32;
    f32::from_bits(((b & 0x80) << 24) | ((b & 0x7f) << 20)) * E4M3_REBIAS
}

/// Round to the nearest E4M3 value (ties to even), saturating at ±448.
pub fn f32_to_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs().min(E4M3_MAX);
    // Binary search over the 127 non-negative finite codes, which are monotonic in value.
    let (mut lo, mut hi) = (0u8, 0x7e);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if e4m3_to_f32(mid) <= a { lo = mid } else { hi = mid }
    }
    let (vl, vh) = (e4m3_to_f32(lo), e4m3_to_f32(hi));
    let code = if a - vl < vh - a || (a - vl == vh - a && lo & 1 == 0) { lo } else { hi };
    let code = if a <= vl { lo } else { code };
    sign | code
}

/// Block-scaled E4M3 dot product: sum over blocks of scale[b] * (w_b . x_b).
#[inline]
fn dot_e4m3(w: &[u8], scale: &[f32], block: usize, x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if w.len() == x.len() && (block == 16 || block == 32) {
        return unsafe { neon::dot_e4m3(w.as_ptr(), scale.as_ptr(), x.as_ptr(), w.len() / block, block) };
    }
    let mut s = 0.0f32;
    for ((wb, xb), &sc) in w.chunks(block).zip(x.chunks(block)).zip(scale) {
        let mut acc = [0.0f32; L];
        let n = wb.len() / L * L;
        for (cw, cx) in wb[..n].chunks_exact(L).zip(xb[..n].chunks_exact(L)) {
            for i in 0..L {
                acc[i] = e4m3_to_f32(cw[i]).mul_add(cx[i], acc[i]);
            }
        }
        let mut bs = acc.iter().sum::<f32>();
        for i in n..wb.len() {
            bs += e4m3_to_f32(wb[i]) * xb[i];
        }
        // e4m3_to_f32 is exact; scale carries the 2^8 the NEON path needs, so undo it here.
        s += bs * sc * (1.0 / 256.0);
    }
    s
}

fn decode_e4m3(w: &[u8], scale: &[f32], block: usize, out: &mut [f32]) {
    for ((ob, wb), &sc) in out.chunks_mut(block).zip(w.chunks(block)).zip(scale) {
        let sc = sc * (1.0 / 256.0);
        ob.iter_mut().zip(wb).for_each(|(o, &b)| *o = e4m3_to_f32(b) * sc);
    }
}

// ---- int8 with per-block scales; sdot on packed bytes ----

/// Symmetric int8 per block: scale = absmax / 127, q = round(x / scale).
pub fn quantize_i8(x: &[f32], block: usize, q: &mut [i8], scale: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if block % 16 == 0 && x.len() % block == 0 && q.len() == x.len() && scale.len() * block == x.len() {
        return wasm::quantize_i8(x, block, q, scale);
    }
    for ((xb, qb), s) in x.chunks(block).zip(q.chunks_mut(block)).zip(scale.iter_mut()) {
        let m = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        *s = m / 127.0;
        let inv = if m > 0.0 { 127.0 / m } else { 0.0 };
        for (qv, &v) in qb.iter_mut().zip(xb) {
            *qv = (v * inv).round() as i8;
        }
    }
}

#[cfg(target_arch = "aarch64")]
static HAS_DOTPROD: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::arch::is_aarch64_feature_detected!("dotprod") && std::env::var_os("KLM_NO_SDOT").is_none()
});

/// x86_64 servers (e.g. fly.io's AMD EPYC): AVX2 + FMA + F16C, which every x86 server CPU
/// since about 2013 has. Checked at run time, so the binary still runs (slowly) without them.
#[cfg(target_arch = "x86_64")]
static HAS_AVX2: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
        && std::env::var_os("KLM_NO_AVX2").is_none()
});

/// Like `quantize_i8`, but the scale is rounded to f16 first and values quantized against the
/// rounded scale (so stored scale and values agree exactly).
pub fn quantize_i8_f16(x: &[f32], block: usize, q: &mut [i8], scale: &mut [u16]) {
    for ((xb, qb), s) in x.chunks(block).zip(q.chunks_mut(block)).zip(scale.iter_mut()) {
        let m = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        *s = f32_to_f16(m / 127.0);
        let sf = f16_to_f32(*s);
        let inv = if sf > 0.0 { 1.0 / sf } else { 0.0 };
        for (qv, &v) in qb.iter_mut().zip(xb) {
            *qv = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// sum over weight blocks b of ws[b] * sum over the activation blocks j inside b of
/// xs[j] * (int dot of block j). `wblock` is a multiple of `xblock`.
#[inline]
fn dot_i8(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32], wblock: usize, xblock: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if *HAS_DOTPROD && w.len() == x.len() {
        if wblock == xblock && (wblock == 16 || wblock == 32) {
            return unsafe { neon::dot_i8(w.as_ptr(), ws.as_ptr(), x.as_ptr(), xs.as_ptr(), w.len() / wblock, wblock) };
        }
        if xblock == 32 && wblock % 32 == 0 {
            return unsafe {
                neon::dot_i8_nested(w.as_ptr(), ws.as_ptr(), x.as_ptr(), xs.as_ptr(), w.len() / wblock, wblock / 32)
            };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if xblock == 32 && wblock % 32 == 0 {
        let mut r = [0.0f32];
        wasm::dot_i8_nested(w, ws, x, xs, wblock / 32, &mut r);
        return r[0];
    }
    #[cfg(target_arch = "x86_64")]
    if *HAS_AVX2 && xblock == 32 && wblock % 32 == 0 && w.len() == x.len() && w.len() % wblock == 0 {
        return unsafe { avx2::dot_i8_nested(w, ws, x, xs, wblock / 32) };
    }
    dot_i8_generic(w, ws, x, xs, wblock, xblock)
}

fn dot_i8_generic(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32], wblock: usize, xblock: usize) -> f32 {
    let per = wblock / xblock;
    let mut s = 0.0f32;
    for (bi, &a) in ws.iter().enumerate() {
        let mut inner = 0.0f32;
        for j in 0..per {
            let xbi = bi * per + j;
            let r = xbi * xblock..(xbi + 1) * xblock;
            let d: i32 = w[r.clone()].iter().zip(&x[r]).map(|(&p, &q)| p as i32 * q as i32).sum();
            inner += d as f32 * xs[xbi];
        }
        s += a * inner;
    }
    s
}

// ---- FP7 E3M3 weights with UE4M4 block-of-8 scales, 8 bits per weight ----
//
// Byte i of a block of 8: bit 7 = bit i of the block's UE4M4 scale; bits 6..0 = E3M3 code
// (bit 6 sign, 5..3 exponent with bias 3, 2..0 mantissa; no inf/nan, max 30).
// UE4M4: 4 exponent bits with bias 15 + 4 mantissa bits, unsigned; its bits << 6 are an f16.

pub const E3M3_MAX: f32 = 30.0;

/// E3M3 code (7 bits) as the half whose value is the true value * 2^-12.
#[inline(always)]
fn e3m3_half_bits(c: u8) -> u16 {
    let c = c as u16;
    ((c & 0x40) << 9) | ((c & 0x3f) << 7)
}

pub fn e3m3_to_f32(c: u8) -> f32 {
    f16_to_f32(e3m3_half_bits(c)) * 4096.0
}

pub fn ue4m4_to_f32(s: u8) -> f32 {
    f16_to_f32((s as u16) << 6)
}

/// Nearest code among the monotonic non-negative codes 0..=max_code (ties to even code).
fn nearest_code(a: f32, max_code: u8, decode: impl Fn(u8) -> f32) -> u8 {
    let (mut lo, mut hi) = (0u8, max_code);
    if a <= 0.0 {
        return 0;
    }
    if a >= decode(max_code) {
        return max_code;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if decode(mid) <= a { lo = mid } else { hi = mid }
    }
    let (vl, vh) = (decode(lo), decode(hi));
    if a - vl < vh - a || (a - vl == vh - a && lo & 1 == 0) { lo } else { hi }
}

pub fn f32_to_e3m3(x: f32) -> u8 {
    let code = nearest_code(x.abs(), 0x3f, e3m3_to_f32);
    if x.is_sign_negative() && code != 0 { code | 0x40 } else { code }
}

/// Quantize one row: returns packed bytes and the row scale (pre-multiplied by 2^12).
fn quantize_f7_row(row: &[f32]) -> (Vec<u8>, f32) {
    let rmax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let base = if rmax > 0.0 { rmax / E3M3_MAX } else { 1.0 };
    let mut out = Vec::with_capacity(row.len());
    for blk in row.chunks(8) {
        let bmax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let c0 = nearest_code(bmax / (base * E3M3_MAX), 0xff, ue4m4_to_f32);
        // Try neighbouring scale codes; keep the one with least squared error.
        let mut best = (f32::INFINITY, 0u8, [0u8; 8]);
        for c in [c0.saturating_sub(1), c0, c0.saturating_add(1)] {
            let sc = ue4m4_to_f32(c) * base;
            if sc <= 0.0 {
                continue;
            }
            let mut q = [0u8; 8];
            let mut err = 0.0;
            for (i, &v) in blk.iter().enumerate() {
                q[i] = f32_to_e3m3(v / sc);
                let deq = e3m3_signed(q[i]) * sc;
                err += (v - deq) * (v - deq);
            }
            if err < best.0 {
                best = (err, c, q);
            }
        }
        let (_, c, q) = best;
        for i in 0..8 {
            out.push(q[i] | (((c >> i) & 1) << 7));
        }
    }
    (out, base * 4096.0)
}

#[inline(always)]
fn e3m3_signed(c: u8) -> f32 {
    f16_to_f32(e3m3_half_bits(c & 0x7f)) * 4096.0
}

#[inline]
fn f7_block_scale(blk: &[u8]) -> f32 {
    let mut s = 0u8;
    for (i, &b) in blk.iter().enumerate() {
        s |= (b >> 7) << i;
    }
    ue4m4_to_f32(s)
}

/// Sum over blocks of scale_b * (w_b . x_b), with w as value * 2^-12 (caller applies row scale).
#[inline]
fn dot_f7(w: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if w.len() == x.len() && w.len() % 16 == 0 {
        return unsafe { neon::dot_f7(w.as_ptr(), x.as_ptr(), w.len() / 16) };
    }
    let mut s = 0.0f32;
    for (wb, xb) in w.chunks(8).zip(x.chunks(8)) {
        let mut bs = 0.0f32;
        for (&b, &xv) in wb.iter().zip(xb) {
            bs += f16_to_f32(e3m3_half_bits(b & 0x7f)) * xv;
        }
        s += bs * f7_block_scale(wb);
    }
    s
}

fn decode_f7(w: &[u8], row_scale: f32, out: &mut [f32]) {
    for (ob, wb) in out.chunks_mut(8).zip(w.chunks(8)) {
        let sc = f7_block_scale(wb) * row_scale;
        ob.iter_mut().zip(wb).for_each(|(o, &b)| *o = f16_to_f32(e3m3_half_bits(b & 0x7f)) * sc);
    }
}

/// Hand-written AArch64 kernels. Only base ARMv8.0 AdvSIMD instructions (FCVTL half->single
/// is base), so they run on the Raspberry Pi 5's Cortex-A76 as well as Apple M-series.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::asm;

    /// sum(w[i] as f32 * x[i]) for 16*n16 halves.
    #[inline]
    pub unsafe fn dot_f16(w: *const u16, x: *const f32, n16: usize) -> f32 {
        let r: f32;
        unsafe {
            asm!(
                "movi v20.16b, #0", "movi v21.16b, #0", "movi v22.16b, #0", "movi v23.16b, #0",
                "2:",
                "ldp q0, q1, [{w}], #32",
                "ldp q4, q5, [{x}], #32",
                "ldp q6, q7, [{x}], #32",
                "fcvtl v2.4s, v0.4h",
                "fcvtl2 v3.4s, v0.8h",
                "fcvtl v16.4s, v1.4h",
                "fcvtl2 v17.4s, v1.8h",
                "fmla v20.4s, v2.4s, v4.4s",
                "fmla v21.4s, v3.4s, v5.4s",
                "fmla v22.4s, v16.4s, v6.4s",
                "fmla v23.4s, v17.4s, v7.4s",
                "subs {n}, {n}, #1",
                "b.ne 2b",
                "fadd v20.4s, v20.4s, v21.4s",
                "fadd v22.4s, v22.4s, v23.4s",
                "fadd v20.4s, v20.4s, v22.4s",
                "faddp v20.4s, v20.4s, v20.4s",
                "faddp {r:s}, v20.2s",
                w = inout(reg) w => _, x = inout(reg) x => _, n = inout(reg) n16 => _, r = lateout(vreg) r,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
                out("v7") _, out("v16") _, out("v17") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                options(nostack, readonly),
            );
        }
        r
    }

    /// Block-scaled E4M3: for each block of 16 or 32 bytes, acc += scale * (w . x).
    /// E4M3 -> half: (b << 8) as i16 >> 1 puts sign in bit 15 and exp+mantissa in bits 13..7
    /// (bit 14, copied sign, is cleared), i.e. a half worth value * 2^-8, exact incl. subnormals.
    #[inline]
    pub unsafe fn dot_e4m3(w: *const u8, scale: *const f32, x: *const f32, n_blocks: usize, block: usize) -> f32 {
        let r: f32;
        macro_rules! body16 {
            () => {
                concat!(
                    "ldr q0, [{w}], #16\n",
                    "shll v1.8h, v0.8b, #8\n",
                    "shll2 v2.8h, v0.16b, #8\n",
                    "sshr v1.8h, v1.8h, #1\n",
                    "sshr v2.8h, v2.8h, #1\n",
                    "bic v1.8h, #0x40, lsl #8\n",
                    "bic v2.8h, #0x40, lsl #8\n",
                    "fcvtl v3.4s, v1.4h\n",
                    "fcvtl2 v4.4s, v1.8h\n",
                    "fcvtl v5.4s, v2.4h\n",
                    "fcvtl2 v6.4s, v2.8h\n",
                    "ldp q16, q17, [{x}], #32\n",
                    "ldp q18, q19, [{x}], #32\n",
                    "fmla v24.4s, v3.4s, v16.4s\n",
                    "fmla v25.4s, v4.4s, v17.4s\n",
                    "fmla v24.4s, v5.4s, v18.4s\n",
                    "fmla v25.4s, v6.4s, v19.4s\n",
                )
            };
        }
        unsafe {
            if block == 16 {
                asm!(
                    "movi v20.16b, #0", "movi v21.16b, #0",
                    "2:",
                    "movi v24.16b, #0", "movi v25.16b, #0",
                    body16!(),
                    "ld1r {{v26.4s}}, [{s}], #4",
                    "fadd v24.4s, v24.4s, v25.4s",
                    "fmla v20.4s, v24.4s, v26.4s",
                    "subs {n}, {n}, #1",
                    "b.ne 2b",
                    "fadd v20.4s, v20.4s, v21.4s",
                    "faddp v20.4s, v20.4s, v20.4s",
                    "faddp {r:s}, v20.2s",
                    w = inout(reg) w => _, x = inout(reg) x => _, s = inout(reg) scale => _,
                    n = inout(reg) n_blocks => _, r = lateout(vreg) r,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                    out("v24") _, out("v25") _, out("v26") _,
                    options(nostack, readonly),
                );
            } else {
                debug_assert_eq!(block, 32);
                asm!(
                    "movi v20.16b, #0", "movi v21.16b, #0",
                    "2:",
                    "movi v24.16b, #0", "movi v25.16b, #0",
                    body16!(),
                    body16!(),
                    "ld1r {{v26.4s}}, [{s}], #4",
                    "fadd v24.4s, v24.4s, v25.4s",
                    "fmla v20.4s, v24.4s, v26.4s",
                    "subs {n}, {n}, #1",
                    "b.ne 2b",
                    "fadd v20.4s, v20.4s, v21.4s",
                    "faddp v20.4s, v20.4s, v20.4s",
                    "faddp {r:s}, v20.2s",
                    w = inout(reg) w => _, x = inout(reg) x => _, s = inout(reg) scale => _,
                    n = inout(reg) n_blocks => _, r = lateout(vreg) r,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                    out("v24") _, out("v25") _, out("v26") _,
                    options(nostack, readonly),
                );
            }
        }
        r
    }

    /// Block-scaled int8 dot with SDOT (ARMv8.2 dotprod): per block, one or two `sdot`
    /// (16 int8 products each, summed into 4 int32 lanes), `scvtf`, and one fmla with the
    /// product of the weight and activation block scales.
    #[target_feature(enable = "dotprod")]
    pub unsafe fn dot_i8(w: *const i8, ws: *const f32, x: *const i8, xs: *const f32, n_blocks: usize, block: usize) -> f32 {
        let r: f32;
        unsafe {
            if block == 32 {
                asm!(
                    "movi v20.16b, #0", "movi v21.16b, #0",
                    "2:",
                    "ldp q0, q1, [{w}], #32",
                    "ldp q2, q3, [{x}], #32",
                    "movi v4.16b, #0",
                    "sdot v4.4s, v0.16b, v2.16b",
                    "sdot v4.4s, v1.16b, v3.16b",
                    "ld1r {{v5.4s}}, [{ws}], #4",
                    "ld1r {{v6.4s}}, [{xs}], #4",
                    "scvtf v4.4s, v4.4s",
                    "fmul v5.4s, v5.4s, v6.4s",
                    "fmla v20.4s, v4.4s, v5.4s",
                    "subs {n}, {n}, #1",
                    "b.ne 2b",
                    "fadd v20.4s, v20.4s, v21.4s",
                    "faddp v20.4s, v20.4s, v20.4s",
                    "faddp {r:s}, v20.2s",
                    w = inout(reg) w => _, x = inout(reg) x => _, ws = inout(reg) ws => _, xs = inout(reg) xs => _,
                    n = inout(reg) n_blocks => _, r = lateout(vreg) r,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
                    out("v20") _, out("v21") _,
                    options(nostack, readonly),
                );
            } else {
                debug_assert_eq!(block, 16);
                asm!(
                    "movi v20.16b, #0", "movi v21.16b, #0",
                    "2:",
                    "ldr q0, [{w}], #16",
                    "ldr q2, [{x}], #16",
                    "movi v4.16b, #0",
                    "sdot v4.4s, v0.16b, v2.16b",
                    "ld1r {{v5.4s}}, [{ws}], #4",
                    "ld1r {{v6.4s}}, [{xs}], #4",
                    "scvtf v4.4s, v4.4s",
                    "fmul v5.4s, v5.4s, v6.4s",
                    "fmla v20.4s, v4.4s, v5.4s",
                    "subs {n}, {n}, #1",
                    "b.ne 2b",
                    "fadd v20.4s, v20.4s, v21.4s",
                    "faddp v20.4s, v20.4s, v20.4s",
                    "faddp {r:s}, v20.2s",
                    w = inout(reg) w => _, x = inout(reg) x => _, ws = inout(reg) ws => _, xs = inout(reg) xs => _,
                    n = inout(reg) n_blocks => _, r = lateout(vreg) r,
                    out("v0") _, out("v2") _, out("v4") _, out("v5") _, out("v6") _, out("v20") _, out("v21") _,
                    options(nostack, readonly),
                );
            }
        }
        r
    }

    /// Weight blocks of 32*`per` int8 with one scale, activation blocks of 32 with their own
    /// scales: for each weight block, inner = sum_j xs[j] * sdot(block j); acc += ws * inner.
    #[target_feature(enable = "dotprod")]
    pub unsafe fn dot_i8_nested(w: *const i8, ws: *const f32, x: *const i8, xs: *const f32, n_wblocks: usize, per: usize) -> f32 {
        let r: f32;
        unsafe {
            asm!(
                "movi v20.16b, #0",
                "2:",
                "movi v22.16b, #0",
                "mov {j}, {per}",
                "3:",
                "ldp q0, q1, [{w}], #32",
                "ldp q2, q3, [{x}], #32",
                "movi v4.16b, #0",
                "sdot v4.4s, v0.16b, v2.16b",
                "sdot v4.4s, v1.16b, v3.16b",
                "ld1r {{v6.4s}}, [{xs}], #4",
                "scvtf v4.4s, v4.4s",
                "fmla v22.4s, v4.4s, v6.4s",
                "subs {j}, {j}, #1",
                "b.ne 3b",
                "ld1r {{v5.4s}}, [{ws}], #4",
                "fmla v20.4s, v22.4s, v5.4s",
                "subs {n}, {n}, #1",
                "b.ne 2b",
                "faddp v20.4s, v20.4s, v20.4s",
                "faddp {r:s}, v20.2s",
                w = inout(reg) w => _, x = inout(reg) x => _, ws = inout(reg) ws => _, xs = inout(reg) xs => _,
                n = inout(reg) n_wblocks => _, per = in(reg) per, j = out(reg) _, r = lateout(vreg) r,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
                out("v20") _, out("v22") _,
                options(nostack, readonly),
            );
        }
        r
    }

    static F7_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    /// FP7 E3M3 + UE4M4 block-of-8 scales, 16 bytes (two blocks) per iteration.
    #[inline]
    pub unsafe fn dot_f7(w: *const u8, x: *const f32, n16: usize) -> f32 {
        let r: f32;
        unsafe {
            asm!(
                "ldr q27, [{bits}]",
                "movi v20.16b, #0", "movi v21.16b, #0",
                "2:",
                "ldr q0, [{w}], #16",
                // scales: gather bit 7 of each byte into one byte per block of 8
                "cmlt v26.16b, v0.16b, #0",
                "and v26.16b, v26.16b, v27.16b",
                "addp v26.16b, v26.16b, v26.16b",
                "addp v26.16b, v26.16b, v26.16b",
                "addp v26.16b, v26.16b, v26.16b",
                "shll v26.8h, v26.8b, #8",
                "ushr v26.8h, v26.8h, #2",
                "fcvtl v26.4s, v26.4h",
                // weights: byte << 9 drops the scale bit, sshr #2 puts sign at 15 and
                // exp+mantissa at 12..7, bic clears the copied sign bits 14..13
                "shll v1.8h, v0.8b, #8",
                "shll2 v2.8h, v0.16b, #8",
                "shl v1.8h, v1.8h, #1",
                "shl v2.8h, v2.8h, #1",
                "sshr v1.8h, v1.8h, #2",
                "sshr v2.8h, v2.8h, #2",
                "bic v1.8h, #0x60, lsl #8",
                "bic v2.8h, #0x60, lsl #8",
                "fcvtl v3.4s, v1.4h",
                "fcvtl2 v4.4s, v1.8h",
                "fcvtl v5.4s, v2.4h",
                "fcvtl2 v6.4s, v2.8h",
                "ldp q16, q17, [{x}], #32",
                "ldp q18, q19, [{x}], #32",
                "fmul v24.4s, v3.4s, v16.4s",
                "fmla v24.4s, v4.4s, v17.4s",
                "fmul v25.4s, v5.4s, v18.4s",
                "fmla v25.4s, v6.4s, v19.4s",
                "fmla v20.4s, v24.4s, v26.s[0]",
                "fmla v21.4s, v25.4s, v26.s[1]",
                "subs {n}, {n}, #1",
                "b.ne 2b",
                "fadd v20.4s, v20.4s, v21.4s",
                "faddp v20.4s, v20.4s, v20.4s",
                "faddp {r:s}, v20.2s",
                w = inout(reg) w => _, x = inout(reg) x => _, n = inout(reg) n16 => _,
                bits = in(reg) F7_BITS.as_ptr(), r = lateout(vreg) r,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                options(nostack, readonly),
            );
        }
        r
    }
}

/// WebAssembly SIMD128 kernels (the browser build). Standard simd128 only: every current
/// browser runs it. It has no fused multiply-add, so these multiply then add (on wasm,
/// `f32::mul_add` is a call to libm's software `fmaf`).
/// AVX2 kernels: the same computations as the generic code, 8 f32 lanes at a time.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len() / 32 * 32;
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i < n {
            for (k, acc) in acc.iter_mut().enumerate() {
                let o = i + 8 * k;
                *acc = unsafe { _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(o)), _mm256_loadu_ps(pb.add(o)), *acc) };
            }
            i += 32;
        }
        let mut s = hsum(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])));
        for i in n..a.len() {
            s += a[i] * b[i];
        }
        s
    }

    /// f16 weights widened with F16C (exact, subnormals included).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16(w: &[u16], x: &[f32]) -> f32 {
        let n = w.len() / 16 * 16;
        let (pw, px) = (w.as_ptr(), x.as_ptr());
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut i = 0;
        while i < n {
            unsafe {
                let h0 = _mm256_cvtph_ps(_mm_loadu_si128(pw.add(i) as *const __m128i));
                let h1 = _mm256_cvtph_ps(_mm_loadu_si128(pw.add(i + 8) as *const __m128i));
                a0 = _mm256_fmadd_ps(h0, _mm256_loadu_ps(px.add(i)), a0);
                a1 = _mm256_fmadd_ps(h1, _mm256_loadu_ps(px.add(i + 8)), a1);
            }
            i += 16;
        }
        let mut s = hsum(_mm256_add_ps(a0, a1));
        for i in n..w.len() {
            s += super::f16_to_f32(w[i]) * x[i];
        }
        s
    }

    /// int8 dot of 32 bytes into 8 i32 lanes. `maddubs` multiplies unsigned by signed bytes,
    /// so it gets |w| and x * sign(w); pairs of products fit in i16 because both sides are
    /// within ±127 (the quantizers never produce -128).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn dot32(w: __m256i, x: __m256i) -> __m256i {
        let p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
        _mm256_madd_epi16(p, _mm256_set1_epi16(1))
    }

    /// Weight blocks of 32*`per` int8 with one scale each, activation blocks of 32 with
    /// their own scales: sum_b ws[b] * sum_j xs[j] * (int dot of activation block j).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_i8_nested(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32], per: usize) -> f32 {
        let (pw, px) = (w.as_ptr() as *const __m256i, x.as_ptr() as *const __m256i);
        let mut acc = _mm256_setzero_ps();
        for (b, &wsb) in ws.iter().enumerate().take(w.len() / (32 * per)) {
            let mut inner = _mm256_setzero_ps();
            for j in 0..per {
                let k = b * per + j;
                let d = unsafe { dot32(_mm256_loadu_si256(pw.add(k)), _mm256_loadu_si256(px.add(k))) };
                inner = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xs[k]), inner);
            }
            acc = _mm256_fmadd_ps(inner, _mm256_set1_ps(wsb), acc);
        }
        hsum(acc)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use std::arch::wasm32::*;

    #[inline(always)]
    fn load<T>(c: &[T]) -> v128 {
        debug_assert!(size_of_val(c) >= 16);
        // SAFETY: the caller passes a chunk of at least 16 bytes; wasm loads need no alignment
        unsafe { v128_load(c.as_ptr() as *const v128) }
    }

    #[inline(always)]
    fn hsum(v: v128) -> f32 {
        f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v) + f32x4_extract_lane::<2>(v)
            + f32x4_extract_lane::<3>(v)
    }

    /// a . b with 16 lanes of accumulators (as the portable `dot`), multiply then add.
    #[inline]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = [f32x4_splat(0.0); 4];
        let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
        let (ra, rb) = (ca.remainder(), cb.remainder());
        for (ca, cb) in ca.zip(cb) {
            for (k, acc) in acc.iter_mut().enumerate() {
                *acc = f32x4_add(*acc, f32x4_mul(load(&ca[4 * k..]), load(&cb[4 * k..])));
            }
        }
        let mut s = hsum(f32x4_add(f32x4_add(acc[0], acc[1]), f32x4_add(acc[2], acc[3])));
        for (&p, &q) in ra.iter().zip(rb) {
            s += p * q;
        }
        s
    }

    /// Four halves (u32 lanes holding a u16 each) to f32, as `super::f16_to_f32`.
    #[inline(always)]
    fn f16x4_to_f32(h: v128) -> v128 {
        let bits = v128_or(i32x4_shl(v128_and(h, u32x4_splat(0x8000)), 16), i32x4_shl(v128_and(h, u32x4_splat(0x7fff)), 13));
        f32x4_mul(bits, f32x4_splat(super::F16_REBIAS))
    }

    /// sum(f16 w[i] * x[i]), 16 per step into 4 accumulators, multiply then add.
    #[inline]
    pub fn dot_f16(w: &[u16], x: &[f32]) -> f32 {
        let mut acc = [f32x4_splat(0.0); 4];
        let (cw, cx) = (w.chunks_exact(16), x.chunks_exact(16));
        let (rw, rx) = (cw.remainder(), cx.remainder());
        for (cw, cx) in cw.zip(cx) {
            let (h0, h1) = (load(cw), load(&cw[8..]));
            let h = [u32x4_extend_low_u16x8(h0), u32x4_extend_high_u16x8(h0), u32x4_extend_low_u16x8(h1), u32x4_extend_high_u16x8(h1)];
            for (k, acc) in acc.iter_mut().enumerate() {
                *acc = f32x4_add(*acc, f32x4_mul(f16x4_to_f32(h[k]), load(&cx[4 * k..])));
            }
        }
        let mut s = hsum(f32x4_add(f32x4_add(acc[0], acc[1]), f32x4_add(acc[2], acc[3])));
        for (&p, &q) in rw.iter().zip(rx) {
            s += super::f16_to_f32(p) * q;
        }
        s
    }

    /// `f32::round` (half away from zero; a libm call on wasm), exactly: trunc, then one step
    /// away from zero where the dropped fraction is at least 1/2.
    #[inline(always)]
    fn round(v: v128) -> v128 {
        let t = f32x4_trunc(v);
        let up = f32x4_ge(f32x4_abs(f32x4_sub(v, t)), f32x4_splat(0.5));
        let one = v128_or(v128_and(v, u32x4_splat(0x8000_0000)), f32x4_splat(1.0)); // copysign(1, v)
        f32x4_add(t, v128_and(up, one))
    }

    /// `super::quantize_i8` for blocks of a multiple of 16, with the same results: the same
    /// absmax (`pmax` ignores NaN like `f32::max`), scale, products and rounding; the
    /// saturating narrowings match `as i8`.
    pub fn quantize_i8(x: &[f32], block: usize, q: &mut [i8], scale: &mut [f32]) {
        for ((xb, qb), s) in x.chunks_exact(block).zip(q.chunks_exact_mut(block)).zip(scale.iter_mut()) {
            let (xb, qb) = (xb.as_chunks::<16>().0, qb.as_chunks_mut::<16>().0);
            let mut mv = f32x4_splat(0.0);
            for c in xb {
                for k in 0..4 {
                    mv = f32x4_pmax(mv, f32x4_abs(load(&c[4 * k..])));
                }
            }
            let m = f32x4_extract_lane::<0>(mv).max(f32x4_extract_lane::<1>(mv)).max(f32x4_extract_lane::<2>(mv))
                .max(f32x4_extract_lane::<3>(mv));
            *s = m / 127.0;
            let inv = f32x4_splat(if m > 0.0 { 127.0 / m } else { 0.0 });
            for (c, qc) in xb.iter().zip(qb) {
                let r: [v128; 4] = std::array::from_fn(|k| i32x4_trunc_sat_f32x4(round(f32x4_mul(load(&c[4 * k..]), inv))));
                let v = i8x16_narrow_i16x8(i16x8_narrow_i32x4(r[0], r[1]), i16x8_narrow_i32x4(r[2], r[3]));
                // SAFETY: qc is 16 bytes; wasm stores need no alignment
                unsafe { v128_store(qc.as_mut_ptr() as *mut v128, v) };
            }
        }
    }

    /// `f32::exp` on four lanes, bit for bit as the wasm build's scalar `expf` (the `libm`
    /// crate's port of FreeBSD/musl `e_expf.c`: reduction by k*ln2 in two parts, a degree-2
    /// rational approximation, then a scale by 2^k). Lanes outside the plain range
    /// (|x| >= 87.34 or <= 2^-14, NaN) make the caller fall back to the scalar function.
    /// Checked against `f32::exp` on wasm for all 2^32 inputs: no bit differs (wasm has no
    /// FMA, so both round every operation alike).
    #[inline(always)]
    fn exp4(x: v128) -> Option<v128> {
        const LN2_HI: f32 = 6.9314575195e-01;
        const LN2_LO: f32 = 1.4286067653e-06;
        const INV_LN2: f32 = 1.4426950216e+00;
        const P1: f32 = 1.6666625440e-1;
        const P2: f32 = -2.7667332906e-3;
        let hx = v128_and(x, u32x4_splat(0x7fff_ffff));
        let special = v128_or(u32x4_ge(hx, u32x4_splat(0x42ae_ac50)), u32x4_le(hx, u32x4_splat(0x3900_0000)));
        if v128_any_true(special) {
            return None;
        }
        let sign = v128_and(x, u32x4_splat(0x8000_0000));
        // |x| > 1.5 ln2: k = (int)(x/ln2 ± 0.5); |x| > 0.5 ln2: k = ±1; else k = 0
        let kbig = i32x4_trunc_sat_f32x4(f32x4_add(f32x4_mul(f32x4_splat(INV_LN2), x), v128_or(sign, f32x4_splat(0.5))));
        let kmid = v128_or(v128_and(i32x4_shr(x, 31), i32x4_splat(-2)), i32x4_splat(1)); // 1 - 2*sign
        let k = v128_bitselect(kbig, v128_and(kmid, u32x4_gt(hx, u32x4_splat(0x3eb1_7218))), u32x4_gt(hx, u32x4_splat(0x3f85_1592)));
        let kf = f32x4_convert_i32x4(k);
        let hi = f32x4_sub(x, f32x4_mul(kf, f32x4_splat(LN2_HI)));
        let lo = f32x4_mul(kf, f32x4_splat(LN2_LO));
        let r = f32x4_sub(hi, lo);
        let rr = f32x4_mul(r, r);
        let c = f32x4_sub(r, f32x4_mul(rr, f32x4_add(f32x4_splat(P1), f32x4_mul(rr, f32x4_splat(P2)))));
        let q = f32x4_div(f32x4_mul(r, c), f32x4_sub(f32x4_splat(2.0), c));
        let y = f32x4_add(f32x4_splat(1.0), f32x4_add(f32x4_sub(q, lo), hi));
        // scalbnf(y, k) for -126 <= k <= 126: one multiply by 2^k
        Some(f32x4_mul(y, i32x4_shl(i32x4_add(k, i32x4_splat(127)), 23)))
    }

    pub fn exp_in_place(x: &mut [f32]) {
        let (chunks, rest) = x.as_chunks_mut::<4>();
        for c in chunks {
            // SAFETY: c is 16 bytes; wasm loads/stores need no alignment
            let v = unsafe { v128_load(c.as_ptr() as *const v128) };
            match exp4(v) {
                Some(e) => unsafe { v128_store(c.as_mut_ptr() as *mut v128, e) },
                None => c.iter_mut().for_each(|v| *v = v.exp()),
            }
        }
        rest.iter_mut().for_each(|v| *v = v.exp());
    }

    /// Most tokens `dot_i8_nested` takes at once.
    pub const TOKENS: usize = 4;

    /// Integer dot of 32 int8 pairs (weights `w0`, `w1`; activations at `x`) into 4 int32
    /// lanes: i8 x i8 -> i16 products (`extmul`), the low and high half added in i16, then
    /// pairs added into i32. Lane j sums products 2j, 2j+1, 8+2j, 9+2j of each 16, as
    /// `i32x4.dot_i16x8_s` on sign-extended halves would (exact integers either way). The i16
    /// add can't overflow: activations from `quantize_i8` are within ±127, so two products
    /// are at most 2 * 128 * 127 = 32512 in magnitude.
    #[inline(always)]
    unsafe fn dot32(w0: v128, w1: v128, x: *const i8) -> v128 {
        // SAFETY: the caller passes 32 readable bytes; wasm loads need no alignment
        let (x0, x1) = unsafe { (v128_load(x as *const v128), v128_load(x.add(16) as *const v128)) };
        let a = i16x8_add(i16x8_extmul_low_i8x16(w0, x0), i16x8_extmul_high_i8x16(w0, x0));
        let b = i16x8_add(i16x8_extmul_low_i8x16(w1, x1), i16x8_extmul_high_i8x16(w1, x1));
        i32x4_add(i32x4_extadd_pairwise_i16x8(a), i32x4_extadd_pairwise_i16x8(b))
    }

    #[inline(always)]
    fn nested<const N: usize>(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32], per: usize, out: &mut [f32]) {
        let len = w.len();
        let nxb = len / 32;
        assert!(len % 32 == 0 && ws.len() * per == nxb && x.len() == N * len && xs.len() == N * nxb && out.len() == N);
        let (wp, xp, xsp) = (w.as_ptr(), x.as_ptr(), xs.as_ptr());
        // One named accumulator pair per token (not arrays: LLVM kept an array of four v128
        // in linear memory, loads and stores in the inner loop).
        let z = f32x4_splat(0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        for (bi, &s) in ws.iter().enumerate() {
            let (mut i0, mut i1, mut i2, mut i3) = (z, z, z, z);
            for j in bi * per..(bi + 1) * per {
                // SAFETY: j < nxb, so 32*j+32 <= len for the weights and for each token's
                // activations (k*len + 32*j + 32 <= N*len), and k*nxb + j < N*nxb (asserted)
                unsafe {
                    let (w0, w1) = (v128_load(wp.add(32 * j) as *const v128), v128_load(wp.add(32 * j + 16) as *const v128));
                    let step = |inner: v128, k: usize| {
                        let d = dot32(w0, w1, xp.add(k * len + 32 * j));
                        f32x4_add(inner, f32x4_mul(f32x4_convert_i32x4(d), f32x4_splat(*xsp.add(k * nxb + j))))
                    };
                    i0 = step(i0, 0);
                    if N > 1 {
                        i1 = step(i1, 1);
                    }
                    if N > 2 {
                        i2 = step(i2, 2);
                    }
                    if N > 3 {
                        i3 = step(i3, 3);
                    }
                }
            }
            let sv = f32x4_splat(s);
            a0 = f32x4_add(a0, f32x4_mul(i0, sv));
            a1 = f32x4_add(a1, f32x4_mul(i1, sv));
            a2 = f32x4_add(a2, f32x4_mul(i2, sv));
            a3 = f32x4_add(a3, f32x4_mul(i3, sv));
        }
        for (o, acc) in out.iter_mut().zip([a0, a1, a2, a3]) {
            *o = hsum(acc);
        }
    }

    /// Weight blocks of 32*`per` int8 with one scale `ws`, activation blocks of 32 with their
    /// own scales `xs`: per weight block, inner = sum_j xs[j] * (int dot of block j);
    /// acc += ws * inner (as `neon::dot_i8_nested`). `x`/`xs` hold `out.len()` (1..=TOKENS)
    /// tokens one after another; each 32 weights are loaded once for all of them.
    #[inline]
    pub fn dot_i8_nested(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32], per: usize, out: &mut [f32]) {
        match out.len() {
            1 => nested::<1>(w, ws, x, xs, per, out),
            2 => nested::<2>(w, ws, x, xs, per, out),
            3 => nested::<3>(w, ws, x, xs, per, out),
            4 => nested::<4>(w, ws, x, xs, per, out),
            n => unreachable!("{n} tokens"),
        }
    }
}

#[cfg(test)]
mod tests;
