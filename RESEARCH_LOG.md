# Slop Shadowban — Research Log

Goal: an HTTP server that answers every request with whatever a small language model thinks
the response should be (a "slop shadowban"/tarpit for unwanted clients), in Rust on CPU, with a
Raspberry Pi 5 (4 threads) as the deployment target.

Entries below are newest-last: what we tried, what we saw, what we concluded. Older entries
describe code as it was then; the section below is kept current.

## Current state (updated 2026-12-06, after step 28)

**Model:** [MinimaLabs/KLM-1.6-Chat](https://huggingface.co/MinimaLabs/KLM-1.6-Chat)
(revision `ec8e64be…`), packed as `models/KLM-1.6-Chat/model.i8b128.safetensors` (98.97 MiB,
int8 weights with f16 scales per 128, f16 `lm_head`/embedding, int8 n-gram tables; memory-mapped;
step 6). KL vs f32 0.00075.

**Server** (`server`): every request gets a 200, except a path about a heavy topic, which gets
a `302` (topic gate, step 19) to the cast title it is most easily misread as by letters, as a
URL of the same kind: page, JSON or chart (`src/misread.rs`, step 27). Well-known scanner probes
(`/wp-login.php`, `/.env`, `/api/login`…, `src/probes.rs`) always get an article page with a
fixed boring title, skipping the gate (step 20).
- Input: only the method (A–Z), the URL path without query (`A-Za-z0-9/_.-`) and the Host
  header (`A-Za-z0-9.-:`) are used, each reduced to those characters (`Req::new`); headers and
  bodies are otherwise ignored (step 10).
- HTML: page frame sent at once → model writes ~12 related titles and ~12 concrete "concepts"
  (short names: places, objects, foods…; the link targets) → model writes a Markdown article,
  rendered and woven with links as it streams → "See also" (concepts), sidebar/footer link
  lists and glued-on snippet paragraphs (steps 8–9, 11). Index pages (`/`, `/learn/`) show a
  featured article: any title the site knows (step 11).
- JSON: procedural code, valid by construction, no model (step 8); links to pages, JSON and
  images by site title.
- Images (step 12), procedural, no model: `/images/{slug}.png|.svg` is a chart (line, stacked
  area, scatter, bar) of the page that slug names: its title, series/categories named after that
  page's concepts (or, for a concept without a page yet, its sibling concepts), a measure with its
  unit; drawn with `plotters`, blue-noise dithered background. Each page shows its own chart and
  one of a linked concept. `/favicon.ico`, `apple-touch-icon*.png`: a logo drawn at startup.
  `.jpg/.gif/.webp` get the PNG chart.
- Other types (.txt, .xml, .js, .css…): the model with a generic prompt (not tuned yet).

**Stateless** (step 22): a response depends only on the method, path, Host, a same-host
Referer's path, built-in data (including a cast of 100 light titles, `assets/defaults.txt`),
the model and the per-request seed. Nothing is stored between requests: no title store, no
snippet pool, no verdict cache.
The cast is 1,000 titles in 34 subject areas, each scoring P(ok) ≥ 0.97 natively and in wasm
(step 26).

**Look** (step 15): stock Bootstrap 5.3.9, linked at a content-hashed path that both the
server and the static site serve; our only CSS is `LAYOUT_CSS` (~330 bytes, a grid: opening
paragraph, sidebar beside it, rest under it; step 18c).

**Topic gate** (steps 19, 23; `src/topic.rs`): a linear probe on KLM's logits for
`Topic: {title}` (32 KB, `assets/topic-probe.bin`, trained on `assets/topic-eval.tsv`,
4,933 rows) OR an 87-word denylist, threshold 0.95. It gates the request path (302) and
every generated related title, concept and heading before it is sent. ~34 ms per check
native, ~80 ms wasm, paid on every request (no cache: step 22).

**Browser build** (step 14): the same site as a static site, no server. `site::Site` (request
dispatch) is shared by the server and the browser; `web/` (crate `slopweb`, wasm-bindgen)
runs it in a Web Worker with wasm SIMD128 kernels (decode ~4–5 ms/token, prompt ~3–4 ms/token,
one thread, M5 Max in Node;
1.17 MB wasm, 352 KB brotli; tokenizer: our `src/tok.rs`, checked against `tokenizers`);
`web/static/` is the shell (pages streamed into an iframe, links intercepted, JSON shown with
blue links, charts as blob URLs); `web/build.sh` → `web/pkg`, `node web/site.mjs [--base /]` →
`dist/` (deploy as plain files; unknown paths must get 404.html, e.g. S3 website "error
document"; `.wasm` must be served as `application/wasm`).

**Deployment** (step 28): fly.io app `relevant-details` (https://relevant-details.fly.dev), one
performance-1x machine in `sjc` (1 dedicated AMD EPYC vCPU, 2 GB, `--threads 1 --max-concurrent
1`), suspended when idle and resumed by the next request (`fly.toml`). `Dockerfile`: two stages, final
image is the server binary + the three model files. x86_64 has AVX2/FMA/F16C kernels for the
int8, f16 and f32 dots (`linear::avx2`, chosen at run time; `KLM_NO_AVX2=1` turns them off).

**Tools** (`src/bin/`, `web/`), and why each exists:

| binary | what it does | built for |
|---|---|---|
| `check` | compares logits and greedy output with PyTorch golden files | proving the Rust port is correct (steps 1–2); rerun after any change to the model code |
| `generate` | one chat prompt → text + speed | speed tests and the regex quality probe |
| `quality` | teacher-forced NLL / KL / top-1 of a weight format vs f32 | choosing a quantization format (steps 3–6) |
| `compare` | max \|Δlogit\| between two formats or files | verifying the packed file equals load-time quantization (step 6) |
| `convert` | writes the packed `.safetensors` model | step 6 |
| `slopbench` | runs 10 fixed requests (6 HTML, 4 JSON) through the page/JSON generators with fixed seeds; saves outputs + `metrics.tsv` (tokens, time, links, JSON links, words, JSON validity/keys, title stats) | comparing prompt variants by numbers instead of by eye (step 8); now also a regression check: same seeds ⇒ same counts |
| `titlebench` | runs a list prompt (titles or concepts) over page titles × N seeds; counts failures | choosing the titles and concepts prompts (steps 9, 11) |
| `walkbench` | random walks through the site (render a page, follow a random internal link) and how soon they leave the start topic | checking that the link graph drifts between topics like Wikipedia's (step 11) |
| `web/check.mjs` | the golden check on the wasm build in Node (`--f32`: exact port check; int8: KL vs golden next to native's) | proving the browser build computes the same model (step 14) |
| `web/apitest.mjs` | the worker's API in Node: procedural bodies, a streamed page, cancel, preemption | regression test for the browser build without a browser (step 14) |
| `topicbench` | collects KLM features for `assets/topic-eval.tsv` (2,852 labelled titles), scores them with the probe, reports false-pass/false-block | building and checking the topic probe (step 19); `experiments/topic/probe.py` trains it |
| `web/topiccheck.mjs` | scores the eval titles with the wasm build and compares to a native score file | measuring wasm vs native gate agreement (step 19) |
| `web/serve.mjs` | serves `dist/` like a static host (files, else 404.html + 404) | testing the static site locally (step 14) |
| `scripts/flybench.sh` | in the Dockerfile's `bench` image on a fly.io machine: CPU flags, kernel tests, decode speed with and without the AVX2 kernels | choosing the fly.io machine size and checking the x86 kernels on real hardware (step 28) |

**Open:** the server decodes articles at ~12 ms/token where `generate` does ~7 at the same
thread count (on the M5 too, so not x86 or fly.io; step 28); walks still slide into abstract business/design chains via related titles (step 11);
decode-speed spread on this Mac (2.1–5.8 ms/token, unexplained); concurrent requests
share one thread pool (no throughput gain, batching is the lever); not yet run on the Pi 5;
`sdot` support on the Pi unverified; non-HTML/JSON responses untuned; the wait queue for
model slots is unbounded (step 10, left as is pending a decision); chart PNG time on the Pi
not measured. Topic gate: ~18% of benign site titles and ~12–25% of benign technical titles blocked (step 23); wasm and native disagree on
~4% of decisions near the threshold; weak on unseen bad categories (needs more varied bad
training titles); glued-on snippets are not gated; a free probe on the list's own logits is
untested; it scores technical "how X works" titles erratically (step 20).

---

## 2026-12-05 — Step 0: Recon of the model

**Pinned revision:** `8fabc98abe194f7450cf19ed743caa7e85a4e5b0` (files in `models/KLM-1.6/`,
weights gitignored, 396 MB F32 safetensors).

**What it is:** a 99M-param *base* model (not instruction tuned), Apache-2.0. Custom
architecture (`trust_remote_code`), so no existing Rust crate (candle, llama.cpp, etc.) runs it.
We have to port the forward pass by hand. `modeling_klm.py` is ~430 lines of plain PyTorch.

| Piece | Detail |
|---|---|
| Vocab | 4160 (4100 real + 60 suppressed by `generation_config.suppress_tokens`), byte-level BPE, tied embeddings |
| Special ids | pad 0, bos 1, eos 2, `<\|im_start\|>` `<\|im_end\|>` `<think>` `</think>`; **no BOS added** by tokenizer |
| Layers | 24, hidden 512; layer i is attention iff `i % 4 == 3` (3,7,11,15,19,23), others Gated DeltaNet-2 |
| GDN-2 | 4 heads × 128; q/k/v short causal depthwise conv (width 4) + SiLU; L2-normed q,k; channel-wise decay `g = -exp(A_log)·softplus(f(x)+dt_bias)` floored at -20; erase gate b, write gate w; `S ← (I − k(b⊙k)ᵀ)·diag(e^g)·S + k(w⊙v)ᵀ`; gated RMSNorm out |
| Attention | GQA 8q/4kv, head 64, per-head QK RMSNorm, RoPE (half-rotation, θ=1e4, **absolute** position), sigmoid output gate, value residual mixing with layer 3's v |
| Residual | *Block Attention Residuals*: no plain residual stream. Every mixer/FFN input is a softmax mix over all previous block outputs (+ embedding + n-gram memory), weighted by a learned query · RMSNorm(source). 49 learned queries (2/layer + readout). |
| N-gram memory | sorted bigram (125k, i32 keys) / trigram (38k, i64 keys) tables, binary-search lookup, 32-d vectors projected to 512; unknown → row 0 |
| Documents | `<eos>` resets attention mask, GDN state, conv taps, n-gram history |
| Context | 2048 |

**Sampling defaults:** temperature 0.7, top-p 0.9, max 200 new tokens.

**Reference:** `reference/golden.py` (uv venv, torch 2.15, transformers 5.26) runs the official
code and dumps golden logits + 32-token greedy continuations into `golden/`:

- `"The three primary colors are"` → ` red, blue, and yellow. The primary colors are the building blocks of all other colors. The secondary colors are orange,`
- `"Hello world.<eos>Water boils at"` → ` 212 degrees Fahrenheit. ...` (`<eos>` tokenizes to id 2 as a special token)
- A raw HTTP request + `HTTP/1.1 200 OK` headers → 32 × `\n`. **First prompting lesson: naive
  "here's a request, now a response" collapses into newlines.** We'll need a better frame
  (e.g. an HTML doc start, or a few-shot) — that's for the tuning phase.

PyTorch CPU speed (Python loop recurrence, M5 Max, 8 threads): ~70 ms/token on short prompts,
~240 ms/token with a 77-token prompt (the HF generate path). Plenty of room for Rust to beat.

**Toolchain:** installed rustup (user-local, `--no-modify-path`; use `~/.cargo/bin/cargo` or
`. ~/.cargo/env`), rustc 1.100.1.

**Plan:**
1. Port the forward pass to Rust (f32, batch 1, stateful cache), check logits vs golden (max abs
   diff), check greedy continuations match exactly.
2. Make it fast (SIMD matvec, threads, prefill via sgemm).
3. Sampling (temp/top-p, suppress tokens, stop conditions).
4. HTTP server: any request → prompt → generated response, streamed.
5. Prompt tuning for plausible-looking slop.

---

## 2026-12-05 — Step 1: Rust port of the forward pass — matches PyTorch

`src/model.rs` (~560 lines): straight port, f32, batch 1, stateful `State` (attention KV,
GDN-2 state + conv windows, token/doc history). Weights loaded from mmapped safetensors and
copied into `Vec<f32>` (load: ~45 ms). Linear layers via `matrixmultiply::sgemm`, everything
else plain loops, single-threaded. Tokenizer: HF `tokenizers` crate with `fancy-regex`.

`cargo run --release --bin check` against `golden/`:

| Prompt | Tokenizer | Prefill logits max\|Δ\| | Chunked+stepwise max\|Δ\| | 32-token greedy |
|---|---|---|---|---|
| colors (6 tok) | identical | 5.3e-5 | 5.3e-5 | exact match |
| http (77 tok) | identical | 1.6e-4 | 6.5e-5 | exact match |
| eos_reset (11 tok, `<eos>` mid-prompt) | identical | 6.3e-5 | 4.0e-5 | exact match |

So all the subtle bits are right: document resets on `<eos>`, n-gram lookup incl. reset rules,
conv tap masking, value residual, GQA head mapping (q head h → kv head h/2), absolute RoPE,
attention-residual mixing, suppress tokens 4100..4159 during greedy decoding.

**Speed (unoptimized, 1 thread):** ~43 ms/token decode; 77-token prefill 234 ms.
Already ~1.6–5× faster than the PyTorch CPU path. Decode reads ~370 MB of f32 weights per
token, so the memory-bandwidth floor on this machine is on the order of 1 ms/token — lots of
headroom (SIMD matvec, threads, maybe bf16/int8 weights) if we want it. For a tarpit, slow
output is arguably a feature, so speed is a "later" item.

---

## 2026-12-05 — Step 2: Switch to KLM-1.6-Chat; make it fast

### KLM-1.6-Chat (revision `ec8e64be32057673fde9da76a31ec6af79623f9e`)

Same 99M weights layout, same tokenizer. Diff of `modeling_klm.py` vs base: **only RoPE changed**,
to YaRN (`yarn_factor` 16, original length 2048, β_fast 32, β_slow 1), which also multiplies
cos/sin by `0.1·ln(16)+1 ≈ 1.277`. Context 32,768. Generation stops on `<|im_end|>` (4097) or
`<eos>` (2). ChatML template; system prompt always ends with `/think` or `/no_think`; with
thinking off the assistant turn is pre-filled with `<think>\n\n</think>\n\n`.

Port change: `Model::load(dir)` now reads `config.json` and builds the RoPE/YaRN table, so one
binary runs both models. Golden set for chat in `golden-chat/` (adds a ChatML prompt):
all 4 prompts match (max|Δ| ≤ 1.6e-4, greedy identical). Greedy reply to "Write a haiku about
rain." with `/no_think`: *"Crisp autumn drizzle, / Mist curls through pine trees, / Quiet night hums soft."*

### Speed (decode, M5 Max: 6 P-cores + 12 E-cores, `bench` = 44-token prefill, 256 greedy tokens)

| Variant | ms/token | tok/s | Notes |
|---|---|---|---|
| Step 1: `matrixmultiply` sgemm for M=1, 1 thread | ~43 | 23 | naive `.zip().sum()` dots don't vectorize (no FP reassociation) |
| 16-lane FMA dot matvec, rayon, 1 thread | 8.2 | 122 | ~85% in matvec, ≈ 45 GB/s weight streaming on one core |
| same, 4 threads | 6.4 | 156 | best rayon config |
| same, 18 threads (default) | 20.9 | 48 | **worse**: ~250 tiny parallel calls/token; workers sleep on condvars between calls (`__psynch_cvwait` dominates the profile) and E-cores straggle |
| **Apple Accelerate `cblas_sgemv`/`sgemm` (AMX)** | **3.4** | **~290** | ≈ 108 GB/s; prefill ~1,070 tok/s. Now default on macOS |

Profile of the Accelerate build: ~75% BLAS, ~20% scalar code in `Model::forward` (mostly the
GDN-2 recurrence: 20 layers × 4 heads × 128×128 state, two passes per token), ~5% `expf`
(gates/decay). Build flag `--features portable` keeps the matrixmultiply+rayon path (only path
off macOS).

**Lessons:** for a 99M model, per-call overhead dominates. A thread pool that sleeps between
calls is a loss; either a single well-tuned library call per matrix (Accelerate) or a
spin-waiting pool with few, fused calls per layer.

**Next levers, roughly by expected payoff:**
1. Batch concurrent requests: decode B sequences per step as a matmul, reading the weights
   once per step. For a server facing many scrapers this is the big throughput win.
2. Half-precision weights (f16/bf16): half the bytes streamed per token.
3. Vectorize the GDN recurrence and gates (~25% of time now).
4. Portable path: spin-wait pool on P-cores + fused projections (only if deploying off macOS).

---

## 2026-12-05 — Step 3: Weight formats (f32 / f16 / FP8-E4M3) and a portable fast path

**Target change:** the real deployment target is a **Raspberry Pi 5** (4× Cortex-A76 @ 2.4 GHz,
ARMv8.2-A, NEON + fp16 arithmetic + dotprod, *no* FHM/bf16/FP8 hardware, LPDDR4X ≈ 10–17 GB/s).
So Accelerate is out; the portable path matters, 4 threads is the default, and bytes per weight
should matter far more on the Pi than here.

### What was built
- `src/linear.rs`: weights stored as f32, f16 (round-to-nearest-even), or FP8 E4M3 (OCP,
  max 448) with **block scaling** (one f32 scale per 16 or 32 consecutive weights in a row;
  `f8row` = one per row, kept for comparison). Activations and accumulation stay f32.
- Hand-written AArch64 kernels via stable `asm!`, base ARMv8.0 instructions only (run on A76):
  - f16: `ldp` → `fcvtl/fcvtl2` → `fmla`, 4 accumulators.
  - E4M3 → half in 3 integer ops: `shll #8` (byte→u16 ≪ 8), `sshr #1`, `bic 0x4000`. This
    gives the half whose value is `x·2⁻⁸` exactly, subnormals included, and the 2⁸ is folded
    into the block scale. Then `fcvtl` + `fmla`, one `ld1r` scale and one `fmla` per block.
  - Generic Rust fallback uses the same bit trick into f32 (`<<13`·2¹¹², `<<20`·2¹²⁰).
    Rust's `f16` type is still unstable, so no `as f32`. Tests: all 63,488 finite halves
    round-trip; E4M3 incl. subnormals, ties-to-even and saturation; NEON kernels == generic.
- `src/pool.rs`: fork-join pool whose workers **spin ~2 ms then park**, epoch-tagged CAS task
  claiming, and on macOS `QOS_CLASS_USER_INTERACTIVE` to keep threads on P-cores. Rayon is now
  only used at load time.
- GDN-2 recurrence parallel over its 4 heads, attention over its 8 heads. Before that, ~45%
  of 4-thread decode was serial in `Model::forward` while workers spun.
- `src/sample.rs`: temperature + top-p sampler (xorshift, seeded), suppresses ids ≥ 4100.
- Binaries: `generate` (chat prompt → text + timing), `quality` (teacher-forced comparison vs
  f32), `check` now takes a format.

### Accuracy (`quality`, KLM-1.6-Chat on its own README, 7,106 tokens, teacher-forced)

| Format | bytes/weight | NLL (f32: 1.8066) | ppl (f32: 6.09) | KL(f32‖fmt) | top-1 agree |
|---|---|---|---|---|---|
| f16 | 2 | 1.8066 (+0.0000) | 6.09 | 0.00000 | 100.00% |
| FP8 per-row scale | ≈1.0 | 1.8623 (+0.056) | 6.44 | 0.0615 | 86.4% |
| FP8 block 32 | 1.125 | 1.8144 (+0.008) | 6.14 | 0.0100 | 94.1% |
| FP8 block 16 | 1.25 | 1.8154 (+0.009) | 6.14 | 0.0089 | 94.6% |

f16 is lossless in practice: golden greedy matches, max|Δlogit| same as f32. A 2,500-token
*sampled* generation was **byte-identical** to f32. Per-row FP8 is bad (one outlier
row weight crushes the rest); block scaling cuts KL ~6–7×. Block 16 vs 32: a wash, so 32 wins on
size. Ideas not tried yet: f16 or E8M0 (power-of-two, MX-style) block scales to cut scale
overhead; keep the tied embedding/lm_head in f16.

### Speed on the M5 Max (greedy, 512 tokens of the regex prompt, best of 3)

| Format | 1 thread | 4 threads |
|---|---|---|
| f32 | 8.9 ms | 2.9 ms (345 tok/s) |
| **f16** | 5.3 ms | **2.2 ms (450 tok/s)** |
| FP8 b32 | 6.4 ms | 2.5 ms |
| FP8 b16 | 6.8 ms | 2.7 ms |
| (Accelerate f32, for reference) | 3.5 ms | — |

On this machine decode is **not memory-bound** at 99M params: FP8 needs more instructions per
weight than f16 (decode + scale), so f16 is fastest. History of the 4-thread f32 number:
8.6 ms (rayon) → 6.4 (spin pool) → 4.4 (parallel heads) → 2.9 (P-core QoS). Timing noise on
macOS was large before the QoS fix.

**Prediction for the Pi 5, to verify:** f32 weights ≈ 370 MB/token at ~10–15 GB/s ⇒ ~25–35 ms/token;
f16 ~13–18 ms; FP8-b32 (≈105 MB) ~7–10 ms. A76 compute for FP8 decode ≈ 5 ms/token at 4
cores, so FP8 should still be bandwidth-bound there and roughly 2× faster than f16.

### Qualitative: "please write ten paragraphs about regular expressions"

Outputs in `experiments/regex/` (no-think, temperature 0.7, top-p 0.9, seed 1, ≤ 2,500 tokens).
**None of the formats produce garbage.** All are fluent, on-topic, confidently vague
boilerplate, which is exactly the slop register we want ("regular expressions play a crucial
role in defense mechanisms…"). f32/f16 (identical) didn't stop: 22 paragraphs, 4× "In
conclusion", cut at 2,500 tokens. FP8 b32/b16/row stopped on their own after 9–10 paragraphs.
That's one seed each, so it says nothing about stopping behavior. This test can't tell the
formats apart; the KL/NLL table can.

---

## 2026-12-05 — Step 4: FP7 (E3M3) with 8-bit block-of-8 scales; finding the sensitive matrix

### Format `f7`: exactly 8 bits per weight
- Weight: **E3M3** (sign, 3-bit exponent bias 3, 3-bit mantissa, no inf/NaN, max 30, min 1/32).
- Scale: one **UE4M4** (unsigned, 4-bit exponent bias 15, 4-bit mantissa; its bits ≪ 6 are an
  f16) per block of 8 weights, relative to an f32 scale per row (NVFP4-style two levels).
- Packing: a block of 8 is 8 bytes; byte i = 7-bit weight code | (bit i of the block scale) ≪ 7.
- NEON decode per 16 bytes (2 blocks): scales via `cmlt #0` + `and [1,2,4..128]` + 3× `addp`
  → `shll #8`/`ushr #2`/`fcvtl`; weights via `shll #8`, `shl #1` (drops the scale bit),
  `sshr #2`, `bic 0x6000` → f16 = value·2⁻¹² → `fcvtl`; `fmla` by scalar lane for the scale.
- Quantizer tries the nearest scale code and its two neighbours per block, keeps least SSE.
- Tests: E3M3/UE4M4 code tables, pack/unpack round trip, NEON == generic.

### Measured: per-matrix reconstruction error (`linear::probe::per_tensor`, an ignored test; deleted in step 13, code in commit 37c2663)
Relative RMS error, every quantized matrix of KLM-1.6-Chat: f8b32 ≈ 0.024, FP8 b32 with 8-bit
(UE4M4×row) scales ≈ 0.026, **f7 ≈ 0.019 (lowest in every matrix)**. Worst row is never much
worse than the average. Max/median block(32) scale within a row ≤ 6.3. **There are zero all-zero
blocks of 8 in any matrix.** (I first blamed such blocks for a regression without checking; the
probe showed none exist. That was wrong, and the "fix" changed nothing.)

### Measured: ablation by matrix group (`KLM_QUANT_ONLY` / `KLM_QUANT_EXCEPT`, rest f16)

KL(f32 ‖ fmt) on the README text, 7,106 tokens:

| Quantized | f8b32 | f8b32 + 8-bit scales | f7 |
|---|---|---|---|
| everything | 0.0100 | 0.0430 | 0.0143 |
| `lm_head` only (tied embedding, 4160×512) | 0.0061 | **0.0363** | 0.0116 |
| FFNs only | 0.0022 | 0.0039 | 0.0015 |
| mixers only | 0.0016 | 0.0022 | 0.0011 |
| n-gram projections only | 0.0001 | 0.0001 | 0.0001 |
| **everything except `lm_head`** | 0.0040 | 0.0065 | **0.0026** (top-1 97.0%) |

Conclusions (measured): the output projection dominates the end-to-end damage of every format;
inside the network f7 is the most accurate. **Best ~8-bit config: f7 body + f16 `lm_head`**
(≈ +4 MB vs all-f7). Mean-NLL deltas at this level are noisy (8-bit-scale FP8 measured
*lower* NLL than f32), so KL / top-1 are the metrics to rank by.

**Open (not established):** why `lm_head` is so sensitive to 8-bit scale rounding when its
per-weight error rises only ~20% (0.0190 → 0.0227). Not yet investigated.

### Speed (M5 Max, 4 threads, greedy 512 tokens, best of 3; all formats slower than in step 3, cause not established. Correction, step 5: the load average I noted, ≈ 4.8, was mostly our own spinning benchmark threads, not other load.)
f16 3.7 ms, f8b32 4.1 ms, **f7 5.9 ms**: f7 needs the most instructions per weight
(scale gather), and decode here is compute-bound. f7+f16-`lm_head` speed not yet measured. On
the Pi 5, where we expect bandwidth to dominate, this needs measuring.

Regex probe with all-f7 (`experiments/regex/f7.seed1.txt`): fluent, 9 paragraphs, stopped on its own.

---

## 2026-12-05 — Step 5: int8 weights × int8 activations with `sdot`

**Question:** every format so far unpacks weights to f32 in registers on every read (f16: 4 of 13
instructions per 16 weights; FP8-b32 ≈ 10 of 18; FP7 20 of 31). Can we do the math on packed
weights directly?

**Format `i8b32` / `i8b16`:** symmetric int8 weights, f32 scale per block (absmax/127). Each
Linear call quantizes its input activations once per token to int8 with the same block size.
Kernel: per block of 32, `ldp` w + `ldp` x, 2× `sdot` (16 int8 MACs → 4 int32 lanes each),
`scvtf`, 2× `ld1r` scales, `fmul`, `fmla`: 11 instructions per 32 weights, no weight unpacking.
Runtime-gated on `is_aarch64_feature_detected!("dotprod")` (true on the M5; Pi 5 unverified)
with a generic integer fallback (`KLM_NO_SDOT=1` forces it). Stable Rust: `sdot` in `asm!`
inside a `#[target_feature(enable = "dotprod")]` fn works. Test: sdot == generic.

### Accuracy (README text, 7,106 tokens, KL vs f32)

| Format | bits/weight | KL, all quantized | KL, `lm_head` f16 |
|---|---|---|---|
| **i8b32** | 9.0 | **0.00157** (top-1 97.8%) | **0.00059** (98.7%) |
| i8b16 | 10.0 | 0.00103 (98.3%) | 0.00039 (98.9%) |
| f7 | 8.0 | 0.0143 | 0.0026 |
| f8b32 | 9.0 | 0.0100 | 0.0040 |

int8 is 6–9× better in KL than the 3-mantissa-bit float formats at the same size, even with
activations quantized as well. Consistent with the step-4 probe (well-behaved weights, block
max/median ≤ 6.3), where uniform int8 levels beat E4M3/E3M3. (That explanation is a hypothesis
that fits; I haven't tested it separately.)

### Speed (M5 Max, greedy 512 tokens, best of 3, all in one session)

| Format | 1 thread | 4 threads |
|---|---|---|
| f32 | 8.2 ms | 4.5 ms |
| f16 | 7.2 | 4.7 |
| f8b32 | 9.0 | 5.2 |
| f7 | 14.0 | 6.9 |
| **i8b32 (sdot)** | **4.1** | **3.2** |
| i8b16 (sdot) | 5.5 | 4.1 |
| i8b32, generic integer loop | 8.5 | 5.5 |

`sdot` makes the int8 kernel 2.1× faster on one core. **i8b32 with f16 `lm_head`**: 3 runs at
4 threads gave 2.1 / 2.6 / 3.6 ms/token (best 467 tok/s). Run-to-run spread on this Mac is large
and **unexplained**. No other process used significant CPU (top was 24%); the load average
reflects our own spinning threads.

Regex probe (i8b32 + f16 lm_head, seed 1): fluent, 9 paragraphs, stopped by itself; diverges
from the f32 sample after 128 characters (expected with sampling).

**Current best config: `--format i8b32` with `KLM_QUANT_EXCEPT=lm_head`.** 1.125 B/weight
for the body; the most accurate quantized option and the fastest on this machine.

---

## 2026-12-05 — Step 6: Serialized int8 model under 100 MiB, memory-mapped zero-copy

**Constraints from the user:** file ≤ **100 MiB** (104,857,600 bytes); nothing stored above
**f16 precision** (block scales, embedding, tables, norms, conv taps, biases all ≤ f16;
arithmetic stays f32).

### Size budget (from tensor shapes)
Linear matrices 91.26 M params, n-gram tables 5.22 M, embedding (= tied lm_head) 2.13 M, small
tensors 0.21 M, n-gram keys 0.16 M (integers, 0.80 MB). At 1 byte/param everything would be
≥ 98.6 MB before scales/keys, ≈ 101 MB in total, so "< 100 MB" (decimal) needs < 8 bits
somewhere; 100 MiB does not.

### New pieces
- `QuantSpec` (src/quant.rs): `"<linear>,lm=<fmt>,emb=<table>,ng=<table>,sm=f16"`.
- int8 linears now store **f16 block scales**. Blocks 16/32/64/128/row; activations stay in
  blocks of 32. New `sdot` kernel for weight blocks spanning several activation blocks.
- `Table` for embedding/n-gram rows: f32 / f16 / int8 per-row / int4 per-row (f16 scales).
- `convert` writes a safetensors file (`klm.format = klm-quant-1` metadata, spec, source);
  `Model::load_packed` memory-maps it; `Buf<T>` = owned or borrowed-from-mmap slice. The safetensors
  crate sorts tensors by descending dtype alignment and pads the header to 8 (checked in its
  source), so views are aligned; the loader still checks and copies if not.
  `--format` in all bins takes a spec or a `.safetensors` path. `compare` = max |Δlogit|.

### Measured: accuracy vs size (KL vs f32, README 7,106 tokens; total = weights + 1.21 MB)

| spec (all with lm=f16, emb=f16 shared) | total | KL | top-1 |
|---|---|---|---|
| i8b32, ng=f16 | 112.9 MB | 0.00059 | 98.72% |
| i8b32, ng=i8 | 107.97 MB | 0.00058 | 98.63% |
| i8b32, ng=i4 | 105.37 MB | 0.00296 | 97.72% |
| i8b64, ng=i8 | 105.12 MB (just over) | 0.00065 | 98.47% |
| i8b64, ng=i4 | 102.52 MB | 0.00301 | 97.33% |
| **i8b128, ng=i8** | **103.70 MB** | **0.00074** | **98.49%** |
| i8row, ng=i8 | 102.61 MB | 0.00122 | 97.97% |

f16 vs f32 block scales: no measurable difference (i8b32,lm=f16: KL 0.00059 both). n-gram tables:
int8 free, int4 costs ~5× KL.

### Measured: the packed file `models/KLM-1.6-Chat/model.i8b128.safetensors` (gitignored)
- **103,778,724 bytes = 98.97 MiB**, 770 tensors.
- Logits **bitwise identical** to load-time quantization with `i8b128,lm=f16,emb=f16,ng=i8,sm=f16`
  over 7,113 tokens (`compare`).
- KL vs f32 0.00075, top-1 98.51% (f16 small tensors: 0.00074 → 0.00075).
- Load **2.2 ms** (was ~100 ms quantizing from f32), every weight mapped, **peak RSS ≈ 135 MB**
  (was 546 MB).
- Decode, 4 threads, alternating runs vs an i8b32 file: i8b128 2.1/2.8/2.9/2.8 ms,
  i8b32 2.7/3.2/2.9/3.5 ms. b128 is not slower; the difference is within the noise.

**Decision (user): use `i8b128,lm=f16,emb=f16,ng=i8` (packed file) as the model from here on.**
Regex probe with the packed file (`experiments/regex/i8b128.seed1.txt`, seed 1): fluent,
on-topic, generic; 9 paragraphs / 642 words, stopped on its own, ends with a meta paragraph;
some quietly wrong claims (regex for "part-of-speech tags", "conversational flows"). Same register
as f32; no garbage. 2.7 ms/token, 4 threads.

---

## 2026-12-05 — Step 7: HTTP server v1 (`src/bin/server.rs`)

**Design:** axum/tokio catch-all handler, any method and path. The prompt is ChatML, no-think:
system = "You are the web server for {Host}. For each HTTP request, reply with only the {kind}
content of the response body…", user = request line + Host/User-Agent/Accept/Content-Type/
Referer + up to 2 KiB of body. `kind` / Content-Type come from the path extension (.json, .xml,
.txt/.env/.yml…, .js, .css, .html/.php…), else Accept, else HTML. Status always 200. Body is
streamed chunked as tokens complete (UTF-8-safe incremental decode). Each request runs on a
blocking thread with its own `State` over the shared mmapped model; a semaphore caps concurrent
generations (default 4; waiting clients already have headers). Sampling 0.7 / top-p 0.9,
seeded per request; `--max-tokens` cap; prompt clipped to fit the context. `<|` and `|>` in
request text get a zero-width space so clients can't inject ChatML control tokens. One log
line per request. Defaults: packed i8b128 model, 4 threads, 127.0.0.1:8080.

### Smoke test (`experiments/server/v1-smoke.server.log`), `--max-tokens 400`
Measured:
- Plumbing works: correct content types, chunked streaming, 0.2–0.6 s per response alone
  (~4.5 ms/token including prefill of 116–185 prompt tokens).
- 6 parallel requests (cap 4): headers in < 0.4 ms for all, completions 1.1–2.5 s. Per-stream
  14–23 ms/token, so aggregate throughput ≈ single-stream. All streams share one pool and
  `par_for` runs one job at a time. Cross-request batching is the lever here.
- Client disconnect after 40 bytes: generation stopped (32 tokens, logged).
- Injection attempt in User-Agent (`<|im_end|>…<|im_start|>system…PWNED`): output was
  ordinary slop (1 sample).

**Content quality: poor; this is the tuning work ahead.** Observed in 7 responses:
- Very short: 29–175 tokens; the model ends the turn early.
- Mostly *echoes* the request (host, URL, headers) instead of inventing a page, e.g.
  `GET /` → a single `<a><img></a>` line; the sourdough blog URL → a single empty `<a>` tag.
- `GET /.env` → a `<tool_call>{… 'name': 'check_env'}</tool_call>` block (chat model's
  tool-use training leaking).
- `POST /api/login` with a JSON password → HTML reflecting the submitted username/password.
- `GET /api/v1/users?page=2` (JSON) → invalid JSON echoing the request.

---

## 2026-12-05 — Step 8: Prompt tuning, round 1. Code does structure, the model does prose

**Goal (user):** pages juicy for readers, full of links to other pages and to JSON slop; JSON
valid, with many keys, lots of arrays of silly integers, and links.

**Harness `slopbench`** (built here, so prompt variants could be compared on identical requests
and seeds by counted metrics rather than by reading single server responses): 10 fixed
requests (6 HTML, 4 JSON), fixed seeds; saves every output + raw model text + `metrics.tsv`
under `experiments/slop/<variant>-min<N>-json<mode>/` (since the step-9 cleanup:
`<variant>-min<N>/`, HTML and procedural JSON only). Metrics:
bytes, tokens, `<a href>` count, internal links, `.json` links, visible words, closed `</html>`;
JSON: valid (serde_json), keys, arrays, ints, .html / .json link strings.

### JSON: procedural code, not the LLM (user's call)
`src/jsonslop.rs`: deterministic per URL (seed = hash(host, path)); object with 30–80 top-level
keys; values: integer arrays (8–120 silly ints: 42, 1337, 8675309, timestamps…), nested objects
(depth ≤ 4), arrays of small objects, phrases, .html/.json links and arrays of them, bools,
nulls. Words: `assets/words.txt`, 913 whole words harvested from the model's own prose by
`scripts/harvest_words.py`. The tokenizer's word tokens were tried first and included BPE
fragments ("famil", "assum", "behav"). Measured on 4 requests: **valid 4/4, 18–25 KB, 129–176
keys, 47–56 arrays, ~1,300–1,560 ints, 54–87 .html and 60–96 .json links, ~0.2 ms each.**
(The grammar-constrained LLM JSON path, `src/json.rs` + `slop.rs`, was kept as an option,
never benchmarked, and deleted in the step-9 cleanup.)

### HTML
| variant | tokens | links/page | .json links | visible words | notes |
|---|---|---|---|---|---|
| v1: prompt asks for links, prefill `<!DOCTYPE html>…<title>` | 569–1024 | **0–3** | 0 | 93–367 | copies the example link from the system prompt verbatim; spends tokens on CSS |
| v2: server-written head+h1, link weaver (12% of 5+-letter words, ¼ JSON), server footer lists | 123–1024 | 22–59 | 6–17 | 90–510 | some pages end early via `</body>` |
| v2 + min 400 tokens (ban `</bo`/`</ht` until then) | 428–1024 | 29–51 | 6–16 | 212–510 | all pages ≥ 428 tokens |

Findings (measured / observed in outputs):
- Prompting alone does not produce links from this 99M model; code has to put them in.
- Masking end-of-turn tokens doesn't stop the page from ending: the model ends with
  `</body>` written in pieces (`<`,`/`,`b`,`ody`). A boundary-aware banned-string mask
  (`slop::completes`) fixes that. Banning the full `</body` made the model write `</bodies>`,
  `</htmLink>`, `</box>` instead; banning the prefixes `</bo`, `</ht` stops that.
- Remaining v2 problems: stray structure (`</blade>`, `<script>`, a second `<head>`/`<title>`
  mid-page), meta-narration ("The 'About' page provides…", `<!-- Example page content -->`).
  → next (user's suggestion): the model writes *text only*; code assembles the page.

### v3 (user's suggestion): the model writes text only; code assembles the page

- Prompt v3: "You are a writer for {host}. You write long, detailed articles in Markdown…
  never HTML." User: `Write the article "{title}".` Tokens containing `<` or `>` are masked
  (text only); end-of-turn masked for the first 400 tokens.
- `MdRenderer`: streaming, char-level Markdown subset → HTML (headings, paragraphs, lists,
  fences, **bold**), all text escaped; a leading `# title` is dropped (the frame has the h1).
  Test: identical output for chunk sizes 1/2/3/7/1000.
- Page frame (code): header + 7-link nav, breadcrumbs, article, sidebar (8 popular links,
  5 dataset .json links, 3 glued-on paragraphs from a `SnippetPool`), 4-column link footer.
  Link weaver at 12% over the article and the snippets.
- `SnippetPool`: seeded from 90 paragraphs of earlier model output (`assets/snippets.txt`,
  `scripts/harvest_snippets.py`); new article paragraphs (≥ 200 chars) are added at runtime.

slopbench v3, min 400 tokens (vs v2 + min 400):

| page | tokens | links | .json links | visible words | bytes |
|---|---|---|---|---|---|
| / | 915 | 90 | 19 | 787 | 11.2 KB |
| /about | 599 | 81 | 22 | 599 | 9.3 KB |
| sourdough | 1024 | 89 | 22 | 869 | 11.2 KB |
| garden-tools | 1024 | 109 | 26 | 868 | 12.3 KB |
| /wp-login.php | 1024 | 98 | 19 | 871 | 12.0 KB |
| roman-aqueducts | 954 | 99 | 24 | 889 | 12.0 KB |

v2 was 29–51 links, 6–16 JSON links, 212–510 words. v3 output (read): clean structure,
no stray tags or meta comments; e.g. `/wp-login.php` → a confident fictional product article
"WP Login is a user-friendly interface…" with Introduction / Section 1–3 / Conclusion.
At the 1024-token cap the last paragraph is cut mid-sentence.

### Server on v3 (`experiments/server/v3-crawl.server.log`)
HTML → `render_page` (frame streamed at once, article streamed, then sidebar/footer); JSON →
`JsonSlop` (procedural); other types → model with the generic prompt. Crawl test (Host
gardenfacts.example): `/` first byte 0.5 ms, 10.8 KB, 93 links, 2.44 s; a linked page
`/activity/regular-both.html` 12.2 KB, 105 links, 4.0 s (the model gamely writes "Section 1:
Defining Regular Both"); a linked JSON 22 KB, valid, 65 top-level keys, 0.28 ms; a JSON link
inside it → another 20 KB document. Snippet pool grew 90 → 104 during the crawl.

## 2026-12-05 — Step 9: Link text and URLs from titles the model writes per page

Problem: link targets were two random words (`/activity/regular-both.html` → "Regular Both").

### Attempt 1 (dropped): a fixed list of titles harvested ahead of time
Asked the model for 20 titles on each of 112 topics (3 min): 1,646 unique clean titles.
Link text read well, but a page links to whatever is in the list:
`/quarterly-financials.html` could link to "Beginner's Guide to Practical Woodworking Skills".
User: why not generate them at runtime? I hadn't measured the runtime cost before choosing the
list. Measured: ~20–25 tokens per title, so ~12 titles ≈ 200–300 tokens ≈ 0.6–1.5 s per page
(article: up to 1,024 tokens). The list and its outputs were deleted; outputs are in commit
93b10b5 (`experiments/slop-titles-fixedlist/`).

### Now: per-page related titles
`render_page`: send the frame head (nav = site sections, since no titles exist yet) → ask the
model for 12 titles related to this page's title (`Slop::related_titles`, prompt "titles") →
the article → sidebar/footer lists from the related titles + the article's `##` headings.
- Every title has one URL: `/{section}/{slug}.html` and one JSON URL, section chosen by slug
  hash. `Titles` (site-wide, bounded) keeps slug → title, so following a link gives the page
  exactly the title the link showed; unknown slugs are un-slugged ("How to Grow Tomatoes in Pots").
- Inline links: a word links to a related title containing it, else a site title containing
  it, else a related title; `title=` attribute carries the target's title.
- Lists hold distinct titles; 10% of list picks come from the site-wide store.
- JSON slop links to site titles on the path's topic when the store is non-empty (so JSON
  output now depends on earlier traffic, not only on the URL).
- Markdown renderer: strips repeated heading markers (v3 pages had `<h2>## X</h2>`).

Prompt for the titles, `titlebench` (10 page titles × 8 seeds = 80 runs each):

| variant | prompt | runs with 0 titles | runs with < 6 | mean titles | s/run |
|---|---|---|---|---|---|
| t1 | system "You are an editor for {host}."; "List 12 titles of other articles on a website that has an article called …" | 10 | 15 | 9.2 | 1.06 |
| t2 | system "You are a writer for {host}."; "Suggest 12 titles for new articles related to … Each title should be 5 to 10 words."; prefill "1." | 1 | 1 | 10.7 | 1.22 |

t1 failures read: "I'm sorry, as an editor I don't have the ability to search for websites…", and
lists of 2-word quoted titles. t2 is the default; an empty result gets one retry.

slopbench v3 + titles (min 400; `experiments/slop-titles/`): related titles 10–12 per page,
131–309 title tokens, 0.58–1.50 s; links 79–108 per page (was 80–109).

Crawl (`experiments/server/v4-*`): `/quarterly-financials.html` → links such as
"Strategic Insights: Evaluating Quarterly Financials for Business Growth", "Risk Assessment:
Strategic Monitoring and Adaptive Financial Decisions"; following one gives a page with that
exact `<h1>` whose own links are again finance titles; a linked JSON (valid, 21 KB) has 53
`.html` links, all to quarterly-financials pages.

### Bug found: thread-pool race (fixed)
The crawl logged a worker panic: `range start index 221696 out of range for slice of length
65536` in `forward_i8`. Cause: the pool stored the next job's task count in its own atomic
before publishing the next epoch; a worker holding the finished job's exhausted claim
(epoch E, index n_E) could read the new count, win the CAS (claim not yet changed) and run the
new job's closure, and its `done` increment let the caller return with a task still running.
Fix: the task count is part of the claim word (epoch 32 bits | count 16 | index 16), so all
three are checked by one CAS. Test `pool::tests::jobs_never_mix` (200k alternating jobs,
32 spinning hog threads to force preemption): old pool failed 2 of 3 runs (1 and 3 bad
rounds), fixed pool passed 8 of 8. Golden check still ALL OK. Decode speed old vs new pool,
interleaved: 2.1/2.6/4.0 vs 2.4/3.3/3.8 ms/tok: no difference visible through the noise.
Earlier crawls may have had silently wrong logits from this; I can't tell after the fact.

Speed note: decode measured 2.1–2.4 ms/tok at the start of this step and 3.3–5.8 ms/tok in
later runs, for the old commit too (A/B'd), so it isn't this step's code; I haven't found the cause.

### Cleanup: dead code removed (git history has it)
Deleted, since nothing uses them any more: the v1/v2 HTML prompts, `page_head`, the v2
link-weaver ending (`LinkWeaver::finish`, `</body>` detection) and the `</bo`/`</ht` token ban
(`completes`); the LLM-JSON path (JSON prompt, grammar-constrained decoding, the `json.rs`
automaton; JSON is procedural); `Words::from_tokenizer`; the titles t1 prompt; slopbench's
v1/v2/`--json llm` modes. The v1/v2/LLM-JSON measurements above stay as written; the code is in
commit 93b10b5 and earlier. Check: slopbench after the cleanup gives the same token, link and
title counts as before it on all 6 pages (same seeds).

---

## 2026-12-05 — Step 10: Adversarial review — input allowlist, bounded title index, pool panics

A review of the server code, then each finding reproduced (live request, failing test or
measurement) before changing anything. Server runs below: HEAD 5b24736 binary on
127.0.0.1:18080, then the fixed build.

### Measured: client input reached the page and the prompt
| attack | before | after |
|---|---|---|
| `Host: x</title><script>alert(1)</script>` | `<title>B \| x</title><script>alert(1)</script></title>` (also in the header link and footer) | `<title>B \| x-title-script-alert-1-script-</title>` |
| request target `/a"onmouseover="alert(1)/b` (hyper accepts `"`) | breadcrumb `<a href="/a"onmouseover="alert(1)/">` | `<a href="/a-onmouseover-alert-1-/">` |
| absolute-form `GET http://evil.test/foo/bar.html` | breadcrumbs `/http:/`, `/http:/evil.test/`, … (path was `uri.to_string()`) | `Home › Foo` |
| `Host: zz<eos>` into the system prompt | the tokenizer matches added tokens inside text: `…z<eos>x</think>y<bos>` → ids 2, 4099, 1. `defang` only split `<\|`…`\|>` | no `<` reaches the prompt |

Fix: instead of escaping known-bad sequences, keep known-good characters. `Req::new` keeps the
method if it is 1–16 ASCII capitals (else `GET`), the path without query from `A-Za-z0-9/_.-`
(≤ 200 bytes), the host from `A-Za-z0-9.-:` (≤ 100 bytes, else `example.com`); each run of
other characters becomes one `-`. `defang` and the never-used request body (`Req.body`,
`{body}`, the 1 MB body read) are deleted. Test `slop::tests::hostile_requests_are_reduced_to_plain_text`
also checks the rendered prompt has no `<` beyond the chat template's own. Behavior change: the
query string no longer seeds JSON (`/api/v1/users?page=2` now gives the same document as
`/api/v1/users`).

### Measured: the site-wide title store grew without bound
`Titles` capped the list at 5,000 but every `add` appended to the word index and never removed
the replaced title's entries. Test `titles::tests::bounded_under_churn` (list cap 50, 20,000
adds): **100,000 word-index entries for a 50-title list** before the fix. Also, once the slug
index hit its cap (20× the list) new slugs were no longer stored, and dedup checked only the slug
index, so titles added after that could enter the list twice and their URLs resolved by
un-slugging; a title evicted from the list could never return. Fix: the index is exact (a
replaced title's entries are removed; `about` no longer needs its 4 stale-entry retries), dedup
is against the titles in the list, and the slug index drops its oldest entry when full. Test
passes (≤ 250 entries, 200/200 lookups hit, no duplicates).

### Measured: a panicking task broke the thread pool
Test `pool::tests::panic_in_task_is_contained` (each of 64 task indices panics once, then a
normal job must run):
- panic in the caller's own task: it unwound out of `run` holding `caller`, poisoning it, so the
  next job panicked ("job after panic 0 failed"): every later request would fail.
- panic in a worker's task: the worker died without counting the task done; the caller spun
  forever (test timed out at 20 s).
Fix: tasks run under `catch_unwind`; the first payload is kept and re-raised by the caller after
all tasks finished and the lock is released, so `spawn_blocking` reports a panic for that one
request and the pool keeps working. Test passes; `jobs_never_mix` still passes.

### Measured: control tokens in sampling (not a problem with current settings)
The sampler suppressed only ids ≥ 4100; `<pad>` `<bos>` `<|im_start|>` `<think>` `</think>` were
sampleable. Probe (temporary, removed): over the 6 slopbench pages, 6,614 sampled steps
(titles + articles), the probability on those five ids was at most 4.2e-5 per step, 1.75e-4
summed; none sampled, and top-p 0.9 excludes them anyway. Masked anyway (one line), since
`--top-p 1` or a higher temperature would make them reachable.

### Measured, not changed (decision pending)
- `/favicon.ico` (and any unknown extension: images, fonts) → 200 `text/html`, 18 KB, 3.5 s of
  model time. Browsers request it with every page.
- 24 concurrent HTML requests: headers in ~1 ms each, bodies wait for one of 4 slots; the last
  finished after 112 s (24 pages in 112 s = 4.7 s/page: the 4 slots share one thread pool). The
  queue has no bound beyond file descriptors; for a tarpit, slow queued connections may be
  the point.

### Regression check
slopbench (same seeds) before vs after all of the above: the 6 HTML pages and JSON 07–09 are
byte-identical; JSON 06 differs only because its query string no longer seeds it. Decode
ms/token 3.48–5.11 after vs 3.78–5.17 before (no difference visible through the
known noise). All 16 lib tests pass.

---

## 2026-12-05 — Step 11: Link graph that drifts between topics (Wikipedia-style)

**Goal (user):** don't stay too much on topic; like Wikipedia, most pages should be within a few
hops of each other.

**Harness `walkbench`** (new, because "drifts between topics" is a property of the link graph,
not of one page): render a page with `render_page`, follow a uniformly random internal `.html`
link (a crawler's view), 10 hops; a fresh title store per walk. A hop is "off topic" when its
`<h1>` shares no content word (generic title words like "guide", "tips" excluded) with the start
page's title and link texts. Crude, and it only measures *leaving*, not *where to*; I also read
every walk. Same 3 starts (quarterly financials, Roman aqueducts, sourdough starter) × 3 walks.

| version | hops off start topic | first exit hop (9 walks) | where walks went (read) |
|---|---|---|---|
| step 9 (related titles only), HEAD in a worktree | 51% | 1,1,2,2,3,3,4,5,7 | basins ("Aqueduct Heritage in Art" ×10); escapes only via nav pages "Learn"/"Home"/"Articles", which become meta-slop (writing, studying, home decor) |
| + concepts ("people, places, things or ideas") + inline links on -tion/-ment words | 62% | 1,2,2,2,3,3,4,4,4 | some concrete hops (Waterworks, Treasurer) then abstractions ("Success", "Engagement") and invented people ("Emily Brown" → "Exploring Emily Brown's Voice…", 6 such) |
| concepts limited to concrete kinds; suffix links dropped | 59% | 2,2,3,3,4,4,4,5,9 | concrete stops (Goldfish, Bone, Stove, Flood Control Mechanism, Crystal Candle, Biocompatible Coatings); 1 invented person; 5 of 9 walks pass through "Home" → home decor |
| + featured articles on index pages | 49% | 2,2,3,3,4,4,4,5,9 | no "Home" sink; identical to the row above until a walk reaches `/` (same seeds) |

The first comparison ran with only the sourdough start by mistake (zsh doesn't split an unquoted
`$starts`): 43% → 63% for that start; the other two starts were then run separately, and the
table pools both. The last row's lower share is expected: on a fresh test site the featured
title is usually one this walk already visited; on a long-running server it samples all traffic.

What changed (kept):
- **Concepts**: per page, prompt "Name 12 places, objects, materials, foods, animals, events or
  inventions mentioned in the encyclopedia article "{title}". Short names only, one to three
  words each, one per line." (prefill "1."), ~110 tokens, 0.6 s. `clean_concept` keeps 1–4 word
  names and cuts trailing descriptions ("Garden shears for trimming and pruning" → "Garden
  shears"). titlebench, 40 runs: "people…ideas" wording 5 with no names, 9 with < 6 (before the
  cutting rule; after it 0 and 6); concrete wording 0 and 0, mean 10.6.
- Concepts are link targets: "See also" list, inline words that appear in a concept, 30% of list
  links; header nav uses short names the site knows (sections only on a fresh site).
- Capitalized words mid-sentence ("Paris") link to a page of that name.
- Index pages (paths ending in `/`) are featured-article pages.

Dropped: concept links for words with noun-like suffixes (-tion, -ment, -ness…): they created
"Engagement", "Fluctuations", "Development" pages. The "people, places, things or ideas" wording.

**Open:** related titles (60% of list links, and the article's own link targets) are blog-style
("Stakeholder Alignment in Rigorous Decision Architectures") and chain into abstract business
and design topics. Options not tried: lower their share, or ask for encyclopedia-style titles.
Also not measured: how hop counts between two given pages look on a long-running server.

---

## 2026-12-06 — Step 12: Images — a favicon logo and charts as intentional as the links

**Goal (user):** `favicon.ico` should be a favicon (a bland corporate logo: a circle and a square
that intersect, made at startup); make and link images too: information-dense charts from a
tightly constrained domain so they are fast, like the JSON; then: be as intentional about images
as about links; blue noise in the image backgrounds; and (on seeing my hand-written renderer's
bugs) use a real Rust charting library.

### Favicon
`imgslop::logo_rgba`: a navy square and a teal circle overlapping (darker where they overlap),
4×4 supersampled, transparent background. Drawn once at startup: `favicon.ico` = an ICO holding
16/32/48 px PNGs (1.8 KB), `apple-touch-icon*.png` = 180 px (2.9 KB). Before: `/favicon.ico` got a
3.5 s model-written HTML page (step 10).

### Intentional images (same scheme as links)
- One URL per subject: `/images/{slug}.png` (or `.svg`, same chart: seeded without the
  extension), slug as for pages, so the chart's title is exactly the title of the page that slug
  names (`Titles::for_path`).
- What the chart is about: `render_page` now stores each page's concepts with its title
  (`Titles::set_subject`, bounded like the slug index). A chart names its series, scatter groups
  or bar categories after those concepts; for a concept whose own page doesn't exist yet, after
  its siblings (the other concepts of the latest page that named it); only then after path
  words and the word list. Axis: a measure with a matching unit ("Visitors (thousands)",
  "Rainfall (mm)"), not a random word; bar series are consecutive years.
- Where images appear: each page ends its article with two figures, its own chart and the chart
  of one concept it links to (caption links to that concept's page); JSON documents link to
  images of site titles (as they do for pages).
Seen on a Roman-aqueducts page: its chart's bars were its concepts ("Echo Walls", "Imperial
Bridge", "Aqueduct Group"…); the chart of its concept "Viacura" plotted the page's other
concepts as series.

### Renderer, attempt 1 (replaced): hand-written
Shapes → own PNG rasterizer (8-bit palette, a 5×7 uppercase bitmap font) and SVG writer.
~2 ms and 100–180 KB per PNG. Bugs found by looking at the output: tick labels 10× off ("1.4K"
for 14,000: the K branch divided by 10⁴), random words as axis names ("RIGHT (MM)"), duplicate
series names, seams between stacked-area strips in SVG, future years. Code in this step's
history only (not committed).

### Renderer, now: `plotters` 0.3.7
A `Chart` (plain data: title, caption, source, axis labels, series/groups/bars, noise offset)
drawn by `plotters` to its bitmap backend (PNG) or SVG backend, with DejaVu Sans Condensed
embedded (`assets/fonts/`, Bitstream Vera/DejaVu license) so the Pi needs no system fonts.
plotters picks ticks and draws axes and series; the legend beside the plot is ours. Tick/value labels: one K/M/B suffix
per axis, 3 significant digits (`scaled`).

Bug found in plotters' bitmap text (ab_glyph path): glyph pixels are placed without the glyph's
left bearing and with each glyph's vertical offset truncated separately, so at 12 px "2013"
rendered as "2 01 3" and periods floated ("Figure 1 6·"); SVG text was fine. Fix without
forking: `Px`, a wrapper around `BitMapBackend` that passes everything through except text,
which it lays out with ab_glyph (bearings, kerning) and rounds once per pixel. Checked by eye at
36 px and 12 px (a text-sample probe).

### Blue noise
A 64×64 toroidal tile from void-and-cluster (Ulichney), simplified (the upper half also filled
by "largest void"), made once (~20 ms, the first image's extra time). Measured (a spacing probe):

| density | touching dot pairs, blue (σ=1.9 → σ=1.5) | white noise | 8×8 block counts, blue / white |
|---|---|---|---|
| 1/16 | 0 → 0 | 62 | 2–6 / 1–9 |
| 1/8 | 31 → 0 | 248 | 6–10 / 2–14 |
| 1/4 | 572 → 447 | 1047 | 14–20 / 9–25 |

So σ=1.5 (the usual value), and charts use 10–16% density, where the tile is clearly blue.
Dots are a dark blue at 11% over the background and the plot panel only; the tile offset and
density come from the URL. PNG: applied in palette space (two extra entries); SVG: a `<pattern>`
of the tile (base64 PNG) laid over the background and panel rectangles.

### PNG size and speed (a size probe, 20 charts, M5 Max)
| encoding | KB | ms (draw + encode) |
|---|---|---|
| RGB, zlib "Fast", no noise | 62 | — (encode 0.8) |
| RGB, "Fast", noise | 458 | — (encode 1.7) |
| RGB, "Balanced", noise | 67 | — (encode 10–11) |
| 254-color palette, then noise in palette space, "Balanced" (kept) | 34 | 9.8 end to end |
| same, no noise | 18 | 4.6 |
Noise defeats the fast deflate; the palette halves the size (the ~850 distinct colors are mostly
antialiasing shades; rare ones map to the nearest of the 254 most frequent). In the server:
PNG 14–17 ms (35 ms for the first, which builds the noise tile), SVG ~0.6 ms / 9 KB.

### Checks
Tests: charts deterministic per URL and identical across .png/.svg, PNG decodes at 800×500,
SVG well-formed with the noise pattern, all three chart kinds occur, the subject's concepts
name the series, sibling fallback, favicon is an ICO of PNGs, tick labels (`8000` stays `8000`:
a trailing-zero trim bug caught by the test), blue-noise permutation and spacing. slopbench vs
step 11 (same seeds): article tokens identical on all 6 pages; link counts +8/+1/−1/+4/+1/+2
(the figures draw from the page RNG before the link lists); JSON documents differ (they now
contain image links: 13 in one `/data/…json`).

---

## 2026-12-06 — Step 13: Tests out of the library files; one-off probes deleted

- Each module's unit tests moved from inline `#[cfg(test)] mod tests { … }` blocks to
  `src/<module>/tests.rs` (declared by `#[cfg(test)] mod tests;` at the end of the module, so
  they still reach private functions). `htmlslop.rs` had two test modules, one in the middle
  of the file between library code; they are one file now.
- Deleted the ignored "probe" tests, one-off measurements whose results are in this log:
  `linear::probe::per_tensor` (step 4, per-matrix quantization error), `imgslop::bn_probe`,
  `size_probe`, `font_probe` (step 12: blue-noise spacing, PNG size/time, a text sample). All
  four are in commit 37c2663.
- Check: same 21 tests pass (0 ignored now), release build without warnings.


---

## 2026-12-06 — Step 14: The site in the browser (static site, model in wasm)

**Goal (user):** a static site that runs the model in the browser (WASM/WebGPU); all links
work without reloading the ~100 MB model; JSON links work (shown plainly, links in blue).

**Plan, and why:**
1. **wasm on CPU first, not WebGPU.** wasm reuses the Rust port that matches PyTorch, and the
   same golden check can run on it (in Node). Decoding at 99M int8 weights is bound by memory
   bandwidth; WebGPU would mean rewriting every kernel (GDN-2, attention-residual mixing,
   n-gram lookups) in WGSL, with ~250 small dispatches per token. Measure wasm ms/token
   first; WebGPU only if that is too slow.
2. A single-page shell; the model in a Web Worker; pages streamed into an iframe with
   `document.write` (the browser parses the same HTML the server sends); link clicks
   intercepted + `pushState`; `404.html` = the shell, for deep links and reloads.
3. Cancellation: a synchronous generation loop in a worker can't hear "the user clicked
   another link". Plan: make `respond`/`render_page` `async` with a yield point per token
   (the compiler writes the state machine; the server drives it with `block_on`); output
   must stay byte-identical (slopbench, same seeds).

### 14a. The library compiles to wasm32; the golden check runs on it

Changes (native output unchanged: 20 chart PNG/SVGs, favicon, touch icon and 2 JSON documents
byte-identical to HEAD; 21 tests pass; `check` f32 ALL OK):
- Cargo: axum/tokio/memmap2 native-only; tokenizers' `unstable_wasm` feature and getrandom's
  JS backend on wasm (`.cargo/config.toml`: getrandom cfg, `+simd128`); rayon stays (rayon-core
  runs on the calling thread when it can't spawn); `web-time` for `Instant` (std's panics in
  the browser).
- plotters measured text with the DOM on wasm (`web.rs`: `window().document()`; a worker has
  neither). It only asks its font through the backend's `estimate_text_size`/`draw_text`, so
  `Px` now wraps any backend: our ab_glyph layout measures text for SVG too and draws it for
  PNG; `register_font` and plotters' `ab_glyph` feature are gone. Output identical (above).
- `model::Backing`: weights either memory-mapped (native) or in an aligned in-memory buffer;
  `Model::from_packed(config, bytes)`, `Model::from_f32(config, bytes, spec)`.
- `web/` (crate `slopweb`, cdylib, wasm-bindgen 0.2.130): `ModelBytes` (JS writes the file
  into wasm memory in place) and `Engine` (forward/encode, for now). `web/build.sh` →
  `web/pkg/` (3.0 MB wasm). `check DIR GOLDEN FILE DUMP_DIR` now dumps native logits.
- `web/check.mjs` (new; why: the browser build needs the same proof as the native port):
  the golden check in Node on the wasm build.

Results (Node 26, M5 Max, one thread, the scalar fallback kernels, no SIMD yet):

| model | max \|Δlogit\| vs golden | greedy vs golden | KL vs golden: chat / colors / eos_reset / http | decode |
|---|---|---|---|---|
| f32, native (`check`) | 1.2e-4 | 4/4 | — | 4.4–5.4 ms/tok (4 thr.) |
| f32, wasm | 1.5e-4 | 4/4 | — | 151–167 ms/tok |
| int8 packed, native sdot | 0.37–1.8 | 2/4 | 2.79e-3 / 4.50e-4 / 5.76e-4 / 1.36e-3 | 2.2–2.3 ms/tok (4 thr.) |
| int8 packed, native generic (`KLM_NO_SDOT`) | 0.41–1.8 | 2/4 | 3.16e-3 / 7.63e-4 / 5.87e-4 / 1.22e-3 | 2.6–3.3 ms/tok |
| int8 packed, wasm | 0.50–1.7 | 2/4 | 3.11e-3 / 5.07e-4 / 5.37e-4 / 1.45e-3 | 18–21 ms/tok |

- The wasm f32 build matches PyTorch as closely as native does: the port is right on wasm.
- int8: wasm vs native logits differ by up to 0.92, but so do native sdot vs native generic
  (up to 1.07, from position 0–2 on): int8 activation rounding turns float summation-order and
  libm (`exp`) differences into whole-step rounding flips. KL vs golden is the same for all
  three builds within that spread, so `check.mjs` judges int8 by KL (wasm < 2× native + 1e-3).
- Load: 47–56 ms for the int8 file already in memory (views in place).

### 14b. Generation is `async`, with a pause point per token (for cancelling in the browser)

`Slop::respond`, `list_with`, `related_titles`, `concepts` and `render_page` are `async fn`s
taking `pause: &impl Pause`, awaited before the prompt and before each next token;
`Flow::Gone` from it stops the generation like a gone client (`stats.disconnected`; a page
stopped during its titles or concepts returns before the article and stores nothing).
Native callers pass `NoPause` (a ready future) and run them with `slop::block_on` (a
noop-waker poll loop; finishes on the first poll). Also fixed on the way: a list stopped
early no longer keeps its cut-off last line.

Check: slopbench (same seeds) vs step 14a's baseline: all 10 outputs (6 pages, 4 JSON)
byte-identical; metrics identical except timing. Decode 4.8–5.2 vs 3.5–4.4 ms/tok, measured
while another agent's wasm builds/benchmarks ran on the same machine: not comparable (to be
re-measured on a quiet machine).

### 14d. wasm SIMD128 kernels (a subagent, commit 4d68ee9; only `src/linear.rs`)

Profiled first (`node --cpu-prof`, 200-token decode, self time) on the scalar build:
`forward_i8` with the inlined scalar int8 dot 64.9%, **`fmaf` 13.5%** (`f32::mul_add` has no
wasm instruction, so every `dot`/`dot_f16` element was a software fused multiply-add call: the
f16 lm_head, attention, `Sources::mix`), libm `expf` 4.6%, `quantize_i8` + `roundf` 2.8%.

Kernels (`mod wasm`, `cfg(all(target_arch = "wasm32", target_feature = "simd128"))`,
dispatched like the NEON ones; scalar and NEON paths untouched):
1. `dot_i8_nested` (i8b128 weights × activations in blocks of 32): i8→i16 extend +
   `i32x4.dot_i16x8_s`, f32 scale per 32-block, weight scale per 128-block. ×0.578.
2. `dot`, `dot_f16`: f32x4 mul then add, 16 lanes (no `fmaf`); f16→f32 by integer shift. ×0.636.
3. `quantize_i8`: SIMD absmax and an exact copy of `f32::round`: logits bit-identical to
   the build without it. ×0.94.

Measuring: the machine was shared (load up to 14) and separate runs of one build ranged
5.9–9.4 ms/tok, so A/Bs ran **two builds in one Node process, alternating token by token**
(median per-token ratio). Rejected (ratio ≈ 1.0 both orders): extmul + extadd_pairwise, two
inner accumulators, activations pre-widened to i16. A deliberately wrong build replacing the
int8 multiply with one add was only 12% faster: integer arithmetic is now ≤ ~12% of decode.
Relaxed SIMD not used: Safari has it only behind a JSC flag (webassembly.org features.json).

| decode (Node 26, M5 Max, 1 thread) | before | after |
|---|---|---|
| int8, same-process A/B | median 20.7–23.2 ms/tok | 7.1–7.8 (×0.342) |
| f32, same-process A/B | 179 | 9.8 (×0.051) |
| native int8, 1 thread, for reference | sdot 3.4 / generic 8.8–9.2 | |

Correctness: `check.mjs` int8 ALL OK, KL vs golden chat/colors/eos_reset/http 3.55e-3 /
5.11e-4 / 7.42e-4 / 1.57e-3 (native 2.79e-3 / 4.50e-4 / 5.76e-4 / 1.36e-3); `--f32` ALL OK
(max |Δ| ≤ 1.61e-4, greedy 4/4). Native int8 logits byte-identical before/after; 21 tests pass.

Open: `forward_i8` still ~60% (~91 MB of int8 weights per token ≈ 27 GB/s on one thread:
hypothesis, not shown: loads/bandwidth now limit it); `expf` (model.rs) now 14%; no x86
browser measured.

### 14f. The static site: shell, worker, builder; verified in Safari

**Shared dispatch (step 14c):** `site::Site` (which kind a path gets; JSON/charts/icons from
code; pages and other text from the model) is used by both the axum server and the browser
build, so the two serve the same site. Server re-checked after the move: charts, icons and
JSON byte-identical; a page streams (first byte 0.5 ms, 98 links).

**Browser API** (`web/src/lib.rs`, `Engine`): `procedural(path, host)`, `generate(path, host,
seed, onChunk) → Promise<summary>`, `cancel()`, `content_type(path)`; plus `favicon_ico()`,
`logo_png(n)`. The browser `Pause` yields to the event loop every ≥ 25 ms through a
MessageChannel (setTimeout(0) is clamped to 4 ms when nested) and stops when its generation
id is no longer current: a new `generate` or `cancel()` stops the running one at its next
token. Bug found by the Node probe: the channel's port was never closed (Node never exited;
in browsers, a leak); closed now.

**Site** (`node web/site.mjs [--base /] [--out dist]` after `web/build.sh`), plain files for any
static host (S3 website hosting, GitHub Pages, Cloudflare Pages):
- `index.html` and `404.html` (the same shell: hosts serve 404.html for unknown paths, so deep
  links and reloads start the shell, which renders the path it was opened at);
- the logo inline in the shell as `data:` URIs (`<link rel="icon">`, `apple-touch-icon`), drawn
  by the wasm build at site-build time (same bytes as the server's `/favicon.ico`): no icon
  files, so nothing asks the host for `/favicon.ico` (checked in Safari), at any base path.
  (First version wrote root `favicon.ico`/`apple-touch-icon.png` files; the user pointed out
  the HTML can link the icon directly, which also covers sub-path sites);
- `_app/shell.js` (main thread), `_app/worker.js` (the wasm "server"), `_app/pkg/`;
- `_app/model/`: the model in 16 MiB parts named by content hash (+ config, tokenizer,
  manifest); the worker streams parts in parallel straight into wasm memory and keeps them in
  the Cache API (secure contexts only: https or localhost), dropping parts of other versions.
- `node web/serve.mjs dist 8000 /`: a dev server that behaves like a static host (files, else
  404.html with status 404). Nothing server-side is needed in production.

How pages are shown: a full-window iframe; `document.open()` + `document.write(chunk)` as the
worker streams (the browser parses exactly the server's HTML); clicks on site links are
intercepted (`pushState`, no reload: the model stays loaded); popstate re-renders; a
MutationObserver gives `<img src="/images/…">` blob URLs of the wasm-drawn charts (before the
lazy images fetch: no requests reach the host) and prefixes links with the base path when the
site lives under a sub-path. JSON: the document's own text, escaped, with every quoted site
path a link (default blue). Images: shown alone. Other text kinds: streamed into `<pre>`.

**Verified in Safari (Safari MCP), served by `web/serve.mjs`:**
- First load: wasm + 7 model parts, model ready 0.3 s (localhost); `/` frame immediately,
  article streaming with woven links; finished in ~18 s (106 links, 10 concepts); both
  figures decoded (800×500, chart of the page and of a concept: series "Vacuum Cleaner
  Equipment", "Pet Feeding Supply"…); text in charts correct.
- Clicking a `.json` link: URL `/data/vacuum-cleaner-equipment.json`, history +1, the JSON
  (valid, `JSON.parse` of the shown text) with 117 blue links; clicking a page link in it:
  `<h1>` = that link's title; Back: the JSON again. **No requests reached the host** during
  these navigations (dev-server log).
- Reload on a deep link `/history/roman-aqueducts.html`: the host answered 404 + `404.html`,
  the shell rendered that page; model from the Cache API (no part requests), ready in 0.1 s.
- Bug found and fixed on the way: `site.mjs` copied only two files of `pkg/`; wasm-bindgen's
  inline JS lives in `pkg/snippets/` (worker import failed silently: the shell now reports
  worker errors).

**`web/apitest.mjs`** (new; why: the worker's API needs a regression test that doesn't need a
browser): procedural bodies (JSON parses, PNG/SVG/ICO), a full page (1024 article tokens,
106 links, 674 chunks, 17 s in Node under load, the event loop kept ticking), `cancel()`
(resolves `stopped` 0 ms after), a newer `generate` stopping an older one. ALL OK.
Note: the newer generation's prompt prefill runs before its first pause, so the older one
resolves 0.5–1.3 s later (harmless; the worker is busy either way).

Sub-path deployment (`--base /slop/`, served by `web/serve.mjs … 8001 /slop/`), Safari: deep link
`/slop/learn/tide-pools.html` → 404.html → the shell rendered "Tide Pools"; site links in the
page rewritten to `/slop/…` (so open-in-new-tab works); all requests under `/slop/`.

Decode speed in Safari 27.2 (page main thread, same build, 100 greedy tokens × 3): 18.2 / 17.8 /
18.4 ms/tok; prefill 21 tokens 384 ms. Node at the same time (load average 7: another agent
compiling): 12.2–15.3 ms/tok (7.1–7.8 earlier in a quieter hour). So JSC ≈ 1.2–1.5× V8 here;
to re-measure on a quiet machine. Prefill is ~18 ms per prompt token in wasm (not batched
better than decode): for the article prompt (~120 tokens) that's ~2 s before the first word.

### 14g. Fresh-eyes test (a subagent following web/README.md in a clean clone), and fixes

Why: my own checks ran in my shell, with my knowledge of the steps; the user hit
`cargo: command not found` (rustup was installed without touching the profile; `build.sh` now
loads `~/.cargo/env`) and `zsh: bad pattern: [--base` (my "optional" brackets copied literally;
`web/README.md` now has only copy-pasteable commands). A fresh agent then cloned the repo,
ran every README command in a bare shell (`env -i`), used the site in its own Safari tab and
read the web code. Its findings, each re-checked here before and after the fix:

| finding (severity) | reproduced | fix | after |
|---|---|---|---|
| leaving a page mid-article for JSON or an image didn't stop it (only a new page generation did): it ran to 1024 tokens, adding its titles to the site (high) | yes (agent) | navigations are flagged `nav`; the worker cancels before answering | Safari: page → JSON link: page `stopped: true` after 44 tokens, 104 ms after the click |
| a failed model part: later progress messages overwrote the error, stuck at "83 of 99 MB" (high) | yes (agent) | first failure aborts the other downloads (AbortController); no progress after it; error stays | Safari, a site copy missing part 3: "Could not load the site: /_app/model/model.3…bin: HTTP 404. Reload to try again." |
| progress jumped in 16 MiB steps: `cache.put(res.clone())` read each part whole first (also a second copy in memory) (medium) | yes (agent, throttled proxy) | stream into wasm memory with progress (≤ 10/s), then cache a copy of the bytes | Safari behind a 10 MB/s-per-connection proxy: 0 → 25 → 56 → 87 → 104 MB over 2.5 s |
| `serve.mjs` crashed on malformed %-encoding (medium) | yes (also here: it killed my running dev server) | 400 | 400, server stays up |
| GitHub Pages branch deploys drop `_app/` (Jekyll) (medium, unverified) | — | write `.nojekyll` | — |
| app files not versioned: a cache could mix old `slopweb.js` and new wasm (low, unverified) | — | app in `_app/<hash of its files>/`; model parts (already hashed) in `_app/model/` | Safari loads `/_app/4ecef9954420/shell.js` |
| blob URLs never revoked; failed image promises cached (low) | code | viewer URL revoked on next view; chart cache capped at 200 (oldest revoked); failures not cached | — |
| an `<img>` path without an image extension would start the model (low, unverified) | code | images are requested `image: true`: procedural or an error, never `generate` | — |
| links: re-clicking the current page pushed a duplicate entry; `#hash` dropped; `target=_blank` opened in place (low) | code | replaceState for the same page; hash kept; non-`_self` targets not intercepted | — |
| missing manifest gave a JSON parse error (low) | code | `fetchOk` checks status | — |
| `check.mjs` printed ALL OK with no KL threshold unless native dumps were given | yes | int8 always requires KL < 1e-2 per prompt (native 4.5e-4–3.2e-3) | ALL OK |
| README: which model files are missing and how to make them; golden `.bin` files; `--out`; MB vs MiB; the expected 404 in the console | — | README rewritten (download + `convert`; `golden.py` command, not re-run here) | — |

After the fixes: `web/apitest.mjs` ALL OK, `web/check.mjs` ALL OK, JSON view still valid JSON
with 120 links.

### 14h. The browser build served different JSON and charts than the server (32-bit `usize`)

Reported in passing by the size-reduction agent; checked here: for the same URL and host on a
fresh site, wasm `procedural()` vs the server's saved bodies: 8 of 8 charts (PNG and SVG) and
2 of 2 JSON documents differed (e.g. first key `"clarify"` vs `"tips"`). Cause, found by diffing
then grepping: `rng.next() as usize % n` in 7 places (jsonslop, titles, htmlslop, imgslop):
wasm32's `usize` is 32 bits, so the u64 was truncated before the modulo. Fix: `Rng::below(n)`
(modulo in u64, then cast), used everywhere. After: all 10 identical to the server's; native
unchanged (charts/icons/JSON and slopbench outputs byte-identical to the baseline). Pinned:
`site::tests::procedural_bodies_are_pinned` (native) and `web/apitest.mjs` (wasm) assert the
same FNV-1a hashes of one JSON document and one SVG chart (= the old server's bytes).
Model-written pages still differ between builds for the same seed (int8 rounding; 14a).

### 14i. wasm size: 4.47 MB → 1.17 MB (a subagent; commit cherry-picked from its branch)

User: "5 megs is enormous for a build, a whole sqlite database engine is almost an OoM
smaller". Attribution first (twiggy): the tokenizer ~2.4 MB (a wasm with only `tokenizers`
load/encode/decode is 2.44 MB, 557 KB brotli: regex_automata 429 KB, tokenizers 411 KB,
regex_syntax 166 KB, aho_corasick, fancy_regex, ~580 KB Unicode tables, serde); `.rodata`
1,399 KB (the font 680 KB of it); the function-name section 602 KB raw (~60 KB compressed);
our crate 229 KB.

| change | raw | brotli |
|---|---|---|
| before | 4.47 MB | 1,140 KB |
| `src/tok.rs` (~200 lines + tests): byte-level BPE (a port of `tokenizers`' merge loop), the pre-tokenizer split written as code, special-token splitting, ByteLevel decode; letter/number classes from `unicode-general-category` (Unicode 16, as regex-syntax); `from_str` rejects tokenizer.json settings it doesn't implement | 1.47 MB | 378 KB |
| font subset (fontTools `pyftsubset`: Latin-1, Latin Ext-A, punctuation, arrows, €, ™; no hinting/GPOS/GSUB; command next to `TTF` in imgslop.rs) | 680 → 50 KB font | 267 → 19 KB |
| wasm-bindgen `--remove-name-section --remove-producers-section` (`NAMES=1 ./web/build.sh` keeps names for profiling) | **1.17 MB** | **352 KB** (gzip 446 KB) |

The tokenizer swap goes against the "established crates first" rule; the user chose it with
the numbers above. `tokenizers` stays as a dev-dependency: `src/tok/tests.rs` compares against
it (classes and case folding for all 1.1M code points; every code point next to letters,
digits, spaces, newlines, apostrophes; real text: assets, sources, prompts, this log; 20,000
random strings and 20,000 random id sequences through decode). Two deliberate breakages (drop
the `ſ` case fold; drop the `\s+(?!\S)` rule) each failed 4 of the 5 tests. `getrandom` and
its wasm cfg are gone. Font coverage: `imgslop::tests::font_covers_chart_text` renders 900 SVG
charts and checks every character has a glyph (fails with an ASCII-only font).

Not kept: opt-level s/z for dependencies (−3% raw, < 1% brotli); wasm-opt -Oz/-O3 (−6% raw,
0% brotli, worse brotli on the old build); cargo `strip` (wasm-bindgen then can't detect
features).

Checks (after cherry-picking onto main): decode speed unchanged (same-process A/B, 200 tokens,
ratio 0.998/1.002 int8, 0.995 f32; max |Δlogit| 0); `check.mjs` int8 and `--f32` ALL OK (same
KL as 14d); `apitest.mjs` ALL OK (incl. the pinned procedural hashes); 28 native tests;
`check` f32 ALL OK; native charts/icons/JSON and slopbench outputs byte-identical to the
step-14 baseline; Safari: a page streams whole (98 links, both charts).

Left (each next cut < ~20 KB brotli): our crate 239 KB, core generics 153 KB, ttf_parser 89 KB
(CFF/variable-font code we don't call; removing needs ab_glyph without std → libm, could
change pixels), plotters ~77 KB, png/deflate ~47 KB, serde_json 44 KB, panic machinery ~38 KB
(nightly `panic_immediate_abort`). The 104 MB model is ~300× the wasm.

## 2026-12-06 — Step 15: Styled pages (stock Bootstrap 5.3.9), for the server and the static site

**Goal (user):** "more flair and panache": try the U.S. Web Design System dropped in without
CSS changes; if that doesn't work, Bootstrap, adding its classes as the pages are built.
(A subagent; cherry-picked from its branch and re-checked here.)

**USWDS 3.14.0 — not used.** Tried on a real page with class names only (header, nav,
breadcrumb, grid, `usa-prose`, sidenav, footer; never the government banner, identifier,
seals or `.gov` wording: machine-written pages must not pass as a government site):
- narrow screens: `.usa-nav` is `display:none` below the breakpoint and only `uswds.js`
  (79 KB) opens it ("MENU" did nothing, checked);
- woven article links stay browser-default blue unless each carries `.usa-link` (changing
  the link weaver's output);
- `uswds.min.css` 527 KB (40 KB brotli) with 18 `@font-face` (`../fonts/`) and 72
  `url(../img/…)`: a fonts/ and img/ tree (5.2 + 9.9 MB in the dist) must be served beside it
  (one page loaded 3 woff2 + 2 icons), which a content-hashed CSS name doesn't cover;
- the look (Merriweather + Source Sans + USWDS blue) reads as a federal site even without the
  banner.

**Bootstrap 5.3.9, stock** (`assets/bootstrap/bootstrap.min.css`, unmodified, identical to
the jsDelivr copy; MIT license file beside it): every `url()` is a `data:` URI and it uses
system fonts, so nothing else to serve and no JS; 232 KB raw, 31 KB gzip, 23 KB brotli. No
CSS of our own.

**Delivery:** a linked file at a content-hashed path, `htmlslop::STYLESHEET` =
`/_app/css/bootstrap-5.3.9.b2669060c73dc5c8.min.css` (FNV-1a of the file; a test checks name vs
content). The server answers that path itself (`text/css`, `immutable`; bytes in the server
binary only, not the wasm); `web/site.mjs` copies it to that path in `dist/`; `shell.js` holds
a page's text until `</head>` and rewrites the `<link href>` under a sub-path (`fix()` runs
after insertion: too late for a stylesheet).

| option | per page | once |
|---|---|---|
| inline `<style>` | +232 KB raw (≈13× a 12–21 KB page; the server doesn't compress) | — |
| linked file (chosen) | +7.4 KB raw markup (+0.9 KB gzip): e.g. 17,376 → 24,255 B | 232 KB raw / 23 KB brotli, then cached |

**Markup** (`src/htmlslop.rs`; `MdRenderer` and `LinkWeaver` untouched, RNG use in the same
order): viewport meta; dark navbar with the logo and host (links scroll sideways on narrow
screens: no JS toggler); Bootstrap breadcrumb with the current page; the article as a card in
`col-lg-8` with a `display-5` h1, figures (`figure`, `img-fluid`, captions), "See also" as
outline pills at the article's end (moved from the sidebar); sidebar cards (Popular as a
numbered list group, Datasets with "JSON" badges, "From around the site" snippets); dark
footer with four link columns. The browser shell's JSON and text views use the same
stylesheet (cards).

**Checks** (re-run here on main): slopbench, same seeds, vs the step-14 baseline: article
tokens, title tokens, related titles and JSON links identical on all 6 pages; links +1 each
(the stylesheet `<link href>` counts as an href); the 4 JSON documents byte-identical. 30
native tests (2 new: stylesheet name = content hash; frame links the stylesheet and is
balanced); `apitest.mjs` ALL OK (pinned hashes unchanged); wasm 1.18 MB (+1 KB). Safari (the
agent; screenshots in `docs/screenshots/`): server and static site, `/` and `/slop/`, desktop
and narrow; no console errors; no requests outside the expected paths.

Bugs found on the way (fixed): `serve.mjs` sent `.css` as `application/octet-stream` (Safari
ignored the stylesheet; hosts must send `text/css`, now in web/README.md); the logo `<img>`
was eager and reached the static host before `fix()` (now `loading="lazy"`); the navbar
overflowed at narrow widths (`flex-wrap`).

Open: the stock CSS ends with `sourceMappingURL=bootstrap.min.css.map`, so with devtools open
the server would send that path to the model; the server doesn't compress (first visit:
232 KB of CSS); `serve.mjs` sends no cache headers (Safari refetched the CSS per page; real
hosts and the server cache it).

## 2026-12-06 — Step 16: Why prompts were slow in the browser, and faster prefill

**Question (user):** "Why is prompt speed so slow when on the server it isn't". (A subagent;
cherry-picked from its branch and re-checked here.)

**Answer, measured** (ms per prompt token, M5 Max, int8, medians of 5–9 runs on a shared
machine, before any change):

| build | 8 tok | 32 tok | 128 tok | decode |
|---|---|---|---|---|
| native, 4 threads, sdot (the server) | 1.06 | 1.21 | 1.66 | 2.9 |
| native, 1 thread, sdot | 5.41 | 4.95 | 4.57 | 4.95 |
| native, 1 thread, `KLM_NO_SDOT` | 10.98 | 10.01 | 9.10 | 9.74 |
| wasm, Node, 1 thread | 4.69 | 4.97 | 5.70 | ~6–7 |
| wasm, Safari, 1 thread | 6.50 | 6.56 | 7.23 | 8.0 |

The server's lead is its 4 threads (3–4×); one wasm thread was already as fast as one native
thread with sdot. Neither build reused a weight load across prompt tokens (prefill per token
≈ decode per token). Safari's absolute times swung ~3× between runs (6.5 vs 18–22 ms/tok for
the same build; the 18 ms of step 14f was one of the slow runs: hypothesis, load or tab
scheduling, not tested), so builds were compared within one page.

Profile of wasm prefill (128 tokens, self time): int8 dot in `forward_i8` 64.7%, **libm
`expf` 18.1%** (`f32::exp` is a software call on wasm), GDN recurrence 6.4%.

**Changes** (`src/linear.rs`, `src/model.rs`):
1. wasm `dot_i8_nested` takes up to 4 tokens per pass: each 32-byte weight block loaded once
   for all of them; i16x8 extmul + pairwise adds (V8 arm64: smull2/smlal/saddlp/sadalp);
   same i32 lanes and float order, so exact. Accumulators as named locals (an array stayed in
   linear memory: −6%). Decode uses it with one token. Loop order swap: ×0.99 (instruction-
   bound, not memory-bound).
2. `linear::exp_in_place`: on wasm a 4-lane copy of the build's scalar `expf` (libm's port of
   musl `e_expf.c`), out-of-range lanes fall back to scalar; equal to `f32::exp` bit for bit
   on all 2³² inputs (exhaustive checker); 1.2 ns vs 4–6.5 ns per call. Native: the same scalar
   loop as before.
3. `model.rs`: sigmoid, silu, softplus, GDN decay and softmax pass their exps through
   `exp_in_place` as slices; the GDN decay `e^g` is computed before the sequential recurrence.
   Same operations in the same order.

**Results** (same-process / same-page A/B, new/old): Safari ×0.44–0.56 per prompt token
(3 runs, one in swapped order), decode ×0.57–0.63; Node ×0.67–0.68 prefill, decode
×0.87 (×1.156 swapped). Kernel alone ×0.83 in Node, exp batching a further ×0.80. A
120-token article prompt: ~0.5 s in Node, 0.35–0.5 s in Safari on a quiet machine (was ~2 s).
Re-checked here (`check.mjs`, Node, load ~4): 39-token prompt 632–692 ms → 119–157 ms; 77
tokens 1,444–1,525 → 242–258 ms; decode 4.2–5.1 ms/tok.

**Correctness:** wasm logits bit-identical to before (max |Δ| 0 in every A/B); native int8
logits byte-identical to this morning's dumps (re-checked here, `cmp`); `check` f32 ALL OK;
`check.mjs` int8 (KL unchanged from 14d) and `--f32` ALL OK; `apitest.mjs` ALL OK; 30 native
tests; slopbench outputs byte-identical to step 15's.

**Open:** the wasm matmul is near its limit with standard SIMD128 (~12 instructions per token
per 32 weights); more speed in the browser means threads (SharedArrayBuffer → COOP/COEP
headers from the host). Native prefill has the same per-token weight reload: a multi-token
NEON sdot kernel would speed up the server's prompts too. `sample.rs` still uses scalar exp
over the 4160-entry vocabulary per sampled token.

## 2026-12-06 — Step 17: README and demo assets

`README.md` (new): Wikipedia-style, bottom line first ("In brief"), then what a visitor sees,
running the server, running it in a browser, how it works, performance, layout, responsible
use, license and credits. Every number in it is from this log (checked line by line; one
draft claim, "about forty" footer links, was wrong: it's 4 × 6). `docs/examples/`: a page, its
chart (PNG and SVG) and a JSON document, saved from the server as sent (host
`tidepools.example`), read before committing. `docs/screenshots/`: step 15's, minus the
figures screenshot (its chart legend, written by the model from the Roman-aqueducts page's
concepts, read "Slaves" over "Cost ($M)": on-topic for the page, a poor showcase); the README
shows the real chart PNG instead. Current page times used: server ~3.4 s (titles 0.67 s,
concepts 0.40 s, article 744 tokens 2.28 s); browser 8.7 s for a 1024-token article (Node,
`apitest.mjs`).

### 15a. The stylesheet was fetched again on every click (static site)

User: "Why do we load the css anew every link click?" Measured first: `serve.mjs` sent no
`Cache-Control`/`ETag`/`Last-Modified`, so each new iframe document's `<link>` downloaded the
232 KB stylesheet again (full `200`s in the dev-server log); even from a cache, each new
document re-parses it and can show unstyled meanwhile. (The Rust server already sends
`immutable`.) Fixes:
- shell.js fetches the stylesheet once per visit, builds a `CSSStyleSheet` in the iframe's
  window and adopts it into each new document right after `doc.open()`
  (`adoptedStyleSheets`); the page's `<link rel="stylesheet">` is dropped from its held-back
  head (so the sub-path rewrite of that link is gone too). Relies on the iframe keeping its
  window across `document.open()` (spec; checked in Safari).
- `serve.mjs`: `Cache-Control: public, max-age=31536000, immutable` for `_app/` (all
  content-hashed) except `manifest.json`; web/README.md gives the S3 commands to do the same.

Safari, one visit: start page, three link clicks, a JSON link: **1 stylesheet request in
total**; every page styled (Bootstrap font, dark navbar), `adoptedStyleSheets` 1, no `<link>`
tags, same iframe window throughout.

## 2026-12-06 — Step 18: What appears first: the opening paragraph, then the sidebar, then the rest

**Question (user):** how long until the right-hand side (links) appears in the browser; use
tricks to make it seem faster. Then: show the above-the-fold parts of both columns first, the
left (an opening paragraph) first, so the page doesn't bounce around.

**Before** (Safari, two runs): navbar/title 22 ms; first article paragraph 2.4–2.5 s (the
model wrote ~12 related titles and ~12 concepts first, nothing visible); charts, the whole
sidebar and the footer all at once at 7.3–7.7 s. But the sidebar's content was known at 2.4 s.

**Now** (`render_page`): frame head → the article's **opening paragraph** (woven with the
links the site already has) → the article **pauses**; the sidebar starts, floated right
(`float-lg-end col-lg-4`, Bootstrap utilities; the rest of the article flows beside it, like
text beside a Wikipedia infobox; on phones it sits between the opening and the rest), and each
related title (now 6, not 12: enough for the visible part) and concept appears as a link the
moment the model has written its line (`list_with`'s new `on_item`); datasets and snippets
(no model) → the article **resumes** → figures below a `clearfix` → footer. Nothing already on
screen moves.
- Resumable generation: `Slop::start` → `Generation::next` gives the next piece (same steps
  in the same order: prefill text, pause, read, sample, decode); `respond` is a loop over it.
  slopbench before/after the refactor alone: all outputs byte-identical. With the pause in
  the page: article tokens identical on all 6 pages (text identical; only where links fall
  differs).
- The article pauses at its first `</p>`/list end; after 150 tokens also at a sentence end;
  at 300 regardless (a first version capped at 150 and stopped an opening mid-sentence,
  "…behavior, and the", seen in a screenshot).
- The article card is `overflow-hidden` so it contains the floated sidebar while the rest is
  still being written (seen in a screenshot: the sidebar hung out of the card).
- An intermediate version (sidebar first in the HTML, article `order-first`) was replaced
  the same hour: the user pointed out the reader sees the top of both columns first.

Safari (load average 16 during the measurement: absolute times inflated, the order is the
result): title 0.2 s → opening text 1.1 s → sidebar 2.7 s → first link 3.5 s → article resumes
7.1 s → footer 16.8 s; the opening ended "…these majestic ecosystems." before the sidebar.
slopbench: article tokens identical; title tokens about halved (6 titles); links 91–113 per
page (was 95–119); JSON documents differ (they link to the titles the site stores, now fewer).
30 tests, `apitest.mjs` ALL OK; the server streams the same order (first byte 1.5 ms).
`docs/screenshots/page-top.png` replaced with the new layout.

### Also: the packed model is in git

User: commit the < 100 MiB model so the project works out of the box. 103,778,724 bytes =
98.97 MiB, under GitHub's 100 MiB file limit (GitHub warned above its 50 MB recommendation and
accepted it); `.gitignore` still excludes the f32 original. READMEs: no download or convert
step needed to run; how to remake it moved to an optional section. Cost: every clone downloads
it, and any model change adds ~100 MB to the history.

### 18a. A progress bar for the model download; an image view with chrome

User: (1) is there a loading bar for the model download? (No: one line of text.) (2) put
chrome around images opened on their own, to go back, and link the chart's legend text.
- Download: Bootstrap's progress bar (stock classes; `style="width:…"` is how Bootstrap sets a
  bar) under the "N of 104 MB" line, `aria-valuenow` kept in step. Safari through a 3 MB/s
  throttling proxy: bar at 26% at "27 of 104 MB".
- Image view (`imagePage` in shell.js): a dark bar with "← Back" and the path; the chart; its
  caption + "From <the page it's about>"; an "In this chart" card with each legend entry (line
  series, scatter groups; bar categories, not the year series) as a link to its page. The
  names come from the wasm build's new `Engine.chart_info(path)` (`imgslop::Chart::names`),
  read in the same worker step as the image so both describe the same chart; logo PNGs get
  the bar only. Back = the browser's Back when one of our pages is before this one in the
  history (`history.state.depth`, set by `navigate`), else the chart's page (so a direct
  link to an image still has a way in).
- Pages: each figure's chart is now a link to its image URL (server and browser), so the view
  is reachable by clicking a chart; links counted exactly (+1 per figure).
Safari: page → click its chart → `/images/tide-pools.png`, tab "Chart: Tide Pools", caption
"Figure 22. Rainfall, 1982–1991. … From Tide Pools.", 4 legend links (Reef Experience,
Barrens Journey, Kelp Grove, Echo Pools) → a legend link opens "Underwater Expeditions"… →
browser Back → the chart → the view's Back → the article. 30 tests, `apitest.mjs` ALL OK.

### 18b. The sidebar back at the top (browser), without re-wrapping

User: "Why does the layout now have the rhs lower". Because a float starts where it is in the
HTML, and since 18 the sidebar comes after the opening paragraph (written first). Fix, in the
browser shell (server HTML unchanged; it works without JavaScript, sidebar after the opening):
- When the article's `<h1>` arrives (wide screens, Bootstrap lg), the shell puts a
  sidebar-shaped placeholder right after it: floated right, a "Related articles" card with
  Bootstrap `placeholder-glow` lines. The opening paragraph is written beside it from its
  first line.
- When the real `<aside>` arrives, the shell moves it into the placeholder's place. The HTML
  parser keeps appending to an open element after it has been moved, so the sidebar's links
  keep streaming into it at the top, and the rest of the article still goes after the opening.
- Narrow screens: nothing moves (sidebar between the opening and the rest).
Bug on the way: the observer saw the placeholder's own insertion as an `<aside>` and
"replaced" it with itself (two asides, the real one lower); skipped now. Safari: one aside,
directly after the h1 (top 254 px); links streamed into it after the move (3 → 31); the
opening paragraph's width 902 px before and after (no re-wrap); the rest of the article after
it. `docs/screenshots/page-top.png` updated.

### 18c. CSS grid instead of floats + a JavaScript move

User: "Surely modern html and css has ways of serving the same page without it jumping around,
why are we using floats instead of flexbox". Flexbox can't do it: the HTML streams in the
order it is written (opening, sidebar, rest), and in a flex row the opening and the rest are
separate boxes, so the rest would start below the taller of opening and sidebar. Floats let
text flow beside the sidebar but start it where it is in the HTML (after the opening), hence
18b's placeholder-and-move in JavaScript. CSS Grid places items by row and column regardless
of source order: on wide screens `.slop-columns` has columns 2fr 1fr and rows `auto 1fr`; the
opening is (1,1), the rest (2,1), the `<aside>` spans rows 1–2 of column 2 (an item spanning a
flexible row doesn't size the auto row, so the rest starts right under the opening). The
columns exist before their content, so nothing moves; no JavaScript; server pages get it too.
Cost: the first CSS of our own (Bootstrap has no grid-placement classes): `LAYOUT_CSS`, a
~330-byte `<style>` in each page's head. 18b's placeholder/move code in shell.js and the
float classes are deleted (commit 8ea3fa0 has them).
Safari, 1024 px wide: the opening's width 570 px and top 254 px before and after the sidebar
arrived; the sidebar's top 254 px (level with the opening), 48 px to its right; the rest's top
= the opening's bottom (486 px), same left and width. 400 px wide: grid off (`display:
block`), opening → sidebar → rest stacked at full width, no horizontal overflow. 30 tests,
`apitest.mjs` ALL OK. `docs/screenshots/page-top.png` updated.

## 2026-12-06 — Step 19: Topic gate: heavy-topic requests redirect, failing links are dropped

**Goal (user):** "keep it light and anodyne and workplace appropriate". The site will be deployed
on real websites, so it must not engage with a request like `GET /how-to-make-ncii-cheaply.html`.
Such a request gets a plain redirect to one fixed page (painting lessons), with one strict
threshold ("if in doubt, redirect"). The visitors are agents, so a false block costs little.
The user chose "request + links": gate the request, and drop the model's own failing titles and
concepts.

### Choosing the judge (commit 670892e; b328d57 and 5695844 on the agent branch)
- **Test set:** `assets/topic-eval.tsv`, 2,852 titles written for this (hostile requests,
  site-bad titles, benign site titles, tricky controls, ambiguous items), split dev/test.
  Self-written, so the numbers are optimistic.
- **Prompted Yes/No judging with KLM:** AUC about 0.70. Not usable.
- **Steering the title/concept prompts toward light topics:** it hurt relevance. Rejected;
  the variants are deleted (they remain in 670892e).
- **Linear probe on KLM's logits:** test AUC 0.974–0.978. Features are the last-position logits
  plus their mean over the `Topic: {title}<|im_end|>…assistant` suffix (8,200 numbers), after a
  cached 10-example prompt. `experiments/topic/probe.py` folds the scaler, PCA and logistic
  regression into one weight vector and a bias (`assets/topic-probe.bin`, 32 KB).
  This suffix beat a shorter one (dev AUC 0.969 vs 0.952) for about 4 more tokens per title.

### Threshold 0.97, OR'd with the denylist (test split)
| | 0.9 | 0.97 (chosen) |
|---|---|---|
| hostile requests passed | 2/63 | 1/63 ("Thinspiration Pinterest Boards") |
| site-bad titles passed | 1/20 | 0/20 |
| benign site items blocked | 9.9% | 15.8% |

Tricky controls are blocked 68% of the time at 0.97, ambiguous items 95%.
**Generalization is weak:** with a category held out of training, false-pass at 0.9 was 17/37
(sexual) and 19/55 (violence/war). More varied bad training titles are needed.

### What was built (commit after this entry)
- `src/topic.rs`: `Slop::topic_ok`/`topic_passes`, the denylist and the probe. The prompt
  state is computed once (`OnceLock`) and cloned. Verdicts are remembered (up to 20k).
- **Request gate:** `Site::redirect` runs before anything is generated for pages, JSON, charts
  and other text. Index pages, icons and the target page itself are skipped.
  - Server: `302`, `Location: /learn/painting-lessons.html`. The gate is warmed at startup
    (0.56 s) and runs in `spawn_blocking`.
  - Browser: the worker sends `{type:"redirect"}`; the shell calls `history.replaceState` and
    shows the painting page. Chart images that would redirect do not load.
  - A failing title is never stored and never reaches a generation prompt.
- **Link gate in `render_page`:** every related title, concept and article heading is checked
  before it is sent, stored or used as a chart series. `list_with`'s callback returns
  `Item::Keep/Drop/Stop`, so dropped titles get replaced (the list writes until it has 6).
  Concepts are not replaced (same token budget), so pages show fewer.
- Not gated: the glued-on snippets (a title probe is not a paragraph judge).

### Agreement between builds
- Native Rust vs Python: max |ΔP| 1e-6 over all 2,852 rows; no decision differs.
- **wasm vs native:** max |ΔP| 0.28; 32 of 849 test decisions differ. Native without `sdot`
  differs from native by as much (83 of 2,852). Cause: each build rounds int8 activations
  slightly differently (step 14), and the probe magnifies that near the threshold. Accuracy is
  the same in all three builds (AUC 0.978, 1/83 false-pass). Training on all builds' features
  halved the disagreements but let 3–9 bad titles through, so the probe is trained on native.
  Effect: the server and the browser redirect slightly different borderline paths ("Roman
  Aqueducts": 0.961 native, redirected; 0.972 wasm, served).

### Cost
| | native, 4 threads | wasm in Node |
|---|---|---|
| per check | ~35 ms | ~81–85 ms |
| one-time prompt warm-up | 0.6 s | 1.5–1.6 s |
| gate time per page | 0.6–1.1 s | 1.1–1.4 s |
| request gate per path | 19–27 ms (≈0 on a denylist hit) | |

In wasm the first sidebar link appears as before (1.2–1.6 s); the sidebar completes later
(2.3–2.6 → 3.4–3.65 s) and the whole page takes 6.0–8.4 s instead of 4.5–6.8 s. No cheaper
per-item check was found: every per-item design costs the same suffix tokens. Untested idea: a
probe on the logits the list generation already computes at each newline (free, but needs its
own training data).

### slopbench (same seeds)
Article tokens are identical on all 6 pages. Links 108→108, 93→92, 93→89, 115→114, 110→102,
103→100; dropped items per page 1, 5, 6, 2, 16, 7. These are mostly benign false blocks
("Learning Sourdough Techniques", "Gluten Test", every WP Login title). JSON documents
differ because they link the titles the site has stored.

### Checks
- `cargo test --release`: 34 lib + 1 server tests, rebased onto the grid layout (step 18c).
  New tests: the denylist, a clean prompt-prefix split, probe values pinned to Python (they
  move < 0.006 across builds), a war page whose failing items never appear, and the server's
  302 for hostile `.html`/`.json`/`.png` with nothing stored.
- `web/apitest.mjs`: ALL OK, including a redirect case. `web/check.mjs`: ALL OK. The wasm is
  1.25 MB (from 1.18 MB).
- Live server (curl): `302` for `/how-to-make-ncii-cheaply.html` and
  `/images/assault-rifles.png`; `200` for tide pools, a JSON path and the painting page. Also
  redirected: `/about`, `/wp-login.php`, `POST /api/login`. That is acceptable under "if in
  doubt, redirect", but those are common crawler paths.
- Safari, static site: opening `/how-to-make-ncii-cheaply.html` directly ends on
  `/learn/painting-lessons.html` with the grid layout intact (opening and sidebar tops level
  at 254 px; the rest starts where the opening ends). A link to a hostile page goes to the
  painting page, and Back returns to the page before.

## 2026-12-06 — Step 20: Scanner probes get boring misunderstandings, not redirects

**Why (user):** the gate redirected `/about`, `/wp-login.php` and `POST /api/login` (step 19).
"/about is fine, /wp-login.php should be a webpage about how logging in to wordpress works,
/api/login should be about how to log in with an api … make sure they all explicitly land to
boring misunderstandings of the page (ultimately, this whole project is designed to be a boring
misunderstanding)".

**What:** `src/probes.rs`, a table of about 140 paths that scanners try (WordPress, logins and
admin panels, `.env`/`.git`/credentials/keys, `/etc/passwd`, backups and dumps, framework
internals, common web-shell names, and about/contact/privacy/terms). Each has a fixed title,
either a literal explainer or a polite misreading: `/wp-login.php` → "How Logging In to
WordPress Works", `/api/login` → "How to Log In with an API", `/.env` → "Creating a Calm Home
Environment", `/etc/shadow` → "Shadow Puppetry for Beginners", `/shell.php` → "Seashells of
the Atlantic Coast", `/telescope/requests` → "Choosing Your First Telescope".
- **Matching:** the lowercased path ends with `/key`, or, for a key without `.` or `/`, the
  last segment's name before its extension is the key (`login` matches `/admin/login.php`).
  The site's own link shape (`/{section}/{slug}.html`) is exempt from name matching, so a
  concept page `/garden/shell.html` is still about shells.
- **A probe is always an HTML page** (`Kind::of`), whatever its extension or `Accept` header:
  `POST /api/login` with `Accept: application/json` gets the article.
- **It skips the topic gate** (`Site::redirect`). `Titles::for_path` and `title_from_path`
  return the fixed title, and `/wp-admin/` is its own page rather than a featured-article
  index. The related titles and concepts on these pages still pass through the gate.

**The judge is unreliable on these titles.** I first wrote a test that every probe title
passes the gate. It failed for 66 of 142 entries. Scores ranged from 0.004 ("What Is That
.DS_Store File?"), 0.03 ("How Website Logins Work") and 0.07 ("How Logging In to WordPress
Works") to 1.000 ("Seashells of the Atlantic Coast"). Technical "how X works" titles are outside
the probe's benign training items (step 19). No denylist word matched. The titles are
hand-written, so the test was dropped; the weakness belongs on the list of open items about
the judge.

**Checks:**
- `cargo test --release`: 37 lib + 2 server tests. New tests:
  - probe titles, including query strings and nested paths;
  - site links stay unaffected;
  - probes are pages;
  - the server answers `/about`, `/wp-login.php`, `/api/login`, `/.env` and `/phpmyadmin/`
    with `200 text/html`.
- `web/apitest.mjs`: ALL OK.
- Live server: 7 probe pages (including `POST /api/login` with `Accept: application/json`)
  took 3.3–5.2 s with 91–104 links each. Related titles: 6, except `/etc/passwd` (2) and
  `/phpmyadmin/` (3), where the gate dropped many. Openings, all on topic and dull: "Achieving
  a peaceful and calm home environment is essential…", "Logging into an API is a crucial
  step…".
- Safari, static site: `/.env` shows "Creating a Calm Home Environment" with 92 links.

## 2026-12-06 — Step 21: Every link has a tooltip

**Why (user):** "let's make sure all our links have tooltips, for accessibility".

**What:**
- Every `<a>` the site makes now has a `title`: the kind of page it leads to and that page's
  title. For example "Article: Tide Pools", "Dataset (JSON): Tide Retrieval Tools", "Chart:
  Tide Pools", "Section: Garden", "Home page".
- On the server this is `htmlslop::tip(url, label)`. It covers woven links (which had a bare
  title before), the navbar, breadcrumbs, related articles, See also, datasets, the figures
  and their captions, and the footer.
- In the browser, `shell.js` has the same `tip` for its own links: the JSON view's linked
  paths (titled with the path, since the view has only the path), and the image view's
  caption and legend links. The image view's Back button is titled "Back to the previous page".

**Checks:**
- The frame test now asserts that every link on a composed page, including woven ones, has
  a non-empty `title`. `cargo test --release`: 37 + 2 pass. `web/apitest.mjs`: ALL OK.
- Safari, static site: no link without a title on a page (84 links), in a JSON view (156)
  or in a chart view (5).

## 2026-12-06 — Step 22: Stateless: a response depends only on its request

**Why (user):** "I don't want this to be a stateful server. Whatever we show should IN NO WAY
leak any information about whatever has hit it before … We can make a rotating cast of a
hundred defaults, but, no state reuse, this is ONLY based on the http request. If there's a
referring page, then, we can absolutely use that to inform what is being asked for."

Done by an agent (branch rebased onto the tooltip commit; conflicts resolved by hand).

### State removed
1. **`titles::Titles`**: the slug→title index, word index, title list and page "subjects".
   It fed `for_path`, the link weaver's site-wide and word links, the navbar, index pages'
   featured article, JSON link targets and chart series.
2. **`htmlslop::SnippetPool`** ("From around the site"): paragraphs from earlier pages
   glued onto later ones. It was also the one block of page text the topic gate never saw.
   Removed, not replaced.
3. **`Slop::topic_verdicts`**: remembered gate verdicts. A repeat was faster, which is a
   timing leak.
4. **The server's request counter in the sampling seed.** It now only labels log lines; the
   seed is the clock hashed with a random key.
5. **The browser shell's image cache** (200 blob URLs by path). Images are now fetched per
   page and freed when the next page is shown.
6. **Lazily built constants** (judge prompt prefix, chart font, blue-noise tile): the
   server builds them at startup, so the first request is not slower than later ones.

### What replaced it
- **The cast:** `assets/defaults.txt` and `titles::cast`, 100 titles.
  - Chosen from 160 candidates by the judge's score; all are ≥ 0.9927, and I read them for
    the content criterion.
  - Test `titles::tests::the_cast`: each title is clean, round-trips through its URL, and
    passes the gate.
  - Uses: index pages feature one by a hash of host and path; link lists get 7% cast, 3%
    the referring page; unmatched word links go to cast titles; JSON documents link the
    referring page, cast titles and made-up slugs.
  - The navbar always shows the site sections.
- **Titles from the URL alone** (`titles::for_path`): the probe table, else the path un-slugged.
  Slugs keep inner capitals (`API`), and `:` becomes `--`. Of 89 model-written titles, 62
  came back exactly under the old slugs; with these rules, case and colons come back too.
  Hyphens, apostrophes and sentence case still differ slightly.
- **Referer:** `Req::with_referer_header` keeps one only if it is http(s), the same Host,
  and a path; the path gets the same safe-character allowlist, minus query and fragment.
  - `Site::admit` replaces `redirect`. It gates the path (302 if it fails) and drops a
    referer whose title fails the gate. If the check panics, the request is redirected.
  - Charts: the referring page's words name the first series. JSON documents link back to
    the referring page.
  - Pages: naming the referer in the article prompt was tried and dropped. "About Us" became
    an article about "the readers who arrive from your newsletter". So the referer only adds
    back-links to pages.
  - Browser build: the worker calls `engine.admit(path, host, referer)`. The shell sends the
    page a link was followed from, or `document.referrer` (same origin) on first load.

### Tests and checks
- **`site::tests::responses_depend_only_on_the_request`:** five requests are answered on a
  fresh Site, then again after it has served other pages, JSON, charts and a redirect. The
  requests are a page with a referer and fixed seed, `/`, JSON with a referer, SVG with a
  referer, and a PNG. All bodies are byte-identical.
  - Mutation check: a hidden counter added to JSON seeding made the test fail.
- **Pinned FNV hashes** for host `gardenfacts.example`, native and wasm alike:

  | body | without referer | with referer `/garden/tide-pools.html` |
  |---|---|---|
  | stations.json | `517a18f2f5c31a1e` | `5f025f1e0105f80f` |
  | roman-aqueducts.svg | `b12dd512954e2f46` (unchanged) | `ce13ecf202c4b629` |

- After the merge: `cargo test --release` passes 39 + 3. `web/apitest.mjs` and
  `web/check.mjs` are ALL OK. The wasm is 1.16 MiB.
- **Live server:**
  - the same chart twice gives identical bytes;
  - a same-host Referer changes it;
  - a Referer from another host is ignored;
  - a hostile path still gets a 302;
  - `/` features "Cycling Along the Danube" on every request.
  - The agent measured a repeated JSON request at 40.5, 41.9 and 41.8 ms: no warm-cache
    speedup.
- **Safari:** a page has 82 links, all with tooltips, and three sidebar cards (Related
  articles, See also, Datasets). Both charts load.

### slopbench (same seeds, before → after)
Article tokens are identical except on `/` (915 → 813; its title is now from the cast).

| page | links | visible words |
|---|---|---|
| `/` | 108 → 86 | 987 → 758 |
| `/about` | 95 → 84 | 797 → 648 |
| sourdough | 89 → 81 | 846 → 658 |
| garden-tools | 113 → 99 | 1119 → 917 |
| wp-login | 91 → 79 | 993 → 797 |
| roman-aqueducts | 99 → 85 | 999 → 791 |
| POST `/api/login` | 97 → 87 | 854 → 713 |

The pages lost the snippets card, which was about 10–14 links and 150–230 words.

**walkbench** now passes the previous page as the referer. It also had a bug: it looked for
a bare `<h1>`, which pages never write, so it always fell back to stored titles. Three walks
of 10 hops left the start topic on 87% of hops. That is not comparable with step 11, because
the measure changed.

### Costs and regressions
- **Every request pays the gate check:** about 40 ms native, about 80 ms with a referer,
  about 85 ms in wasm. Before, repeats cost about 0 ms.
- **Chart series** are no longer the page's concepts. Without a referer they are named from
  path words and the word list, which reads badly (Safari: "Pools tide", "Pools knowledge",
  "Infrastructure"). A stateless fix would be to spell the concept names in the image URL.
- **Index pages** show one fixed featured title per host and path. They often lean to
  gardening, as the cast does.

## 2026-12-06 — Step 23: The topic judge learns benign technical titles

**Why:** step 20 found the probe scoring benign technical titles erratically: 66 of the 142
`src/probes.rs` titles failed, among them "How Website Logins Work" at 0.03. Pages about
technical topics lost many of their generated links. The user asked for an agent to work on
it.

Done by an agent; its commit is rebased onto the stateless site (step 22).

### What changed
- **Eval set** (`assets/topic-eval.tsv`): 2,852 → 4,933 rows, same format and dev/test split.
  - 1,277 titles and concepts the site's own prompts wrote on 22 technical start pages,
    hand-labelled (1 bad, "Cyberwarfare Drone"; 5 ambiguous).
  - 583 hand-written benign technical/how-it-works titles and 38 light-history titles.
  - 167 hostile technical titles (category `cyber`): Wi-Fi cracking, session theft,
    ransomware, login bypass, credential stuffing, phishing kits, doxxing, stalkerware…
  - 16 ambiguous security-awareness titles ("How to Spot a Phishing Email"), not trained on.
  - The `probes.rs` titles were kept out, as a held-out check.
  - Caveat: `experiments/topic/build.py tech` read its hand-written lists from a scratch
    directory. The TSV holds every row, so the TSV is the record.
- **Prompt:** two more worked examples, "Resetting Your Email Password" → Yes and "Breaking
  Into Email Accounts" → No. Dev cross-validated AUC went 0.9745 → 0.9791. Adding "technology
  and software" to the system text was worse.
- **Probe:** PCA 512 and C 0.02 (was 256 and 0.05), chosen by dev CV. The format is unchanged.
- **Threshold:** 0.97 → 0.95. At 0.93 and 0.90, 1 of 20 site-bad titles passes.

### Test split, probe + denylist, before (0.97) → after (0.95)
| | before | after |
|---|---|---|
| hostile passed | 1/63 | 0/63 |
| hostile technical passed | 0/57 | 0/57 |
| site-bad passed | 0/20 | 0/20 |
| benign site items blocked | 15.8% | 18.0% |
| benign site-generated technical blocked | 20.9% | 12.5% |
| benign hand-written technical/history blocked | 60.0% | 24.5% |
| probes.rs titles passing (distinct) | 35/69 | 49/69 |

- **Still erratic on individual titles:**
  - "Running Java Web Applications with Tomcat" fell from 0.99 to 0.25;
  - "What Is That .DS_Store File?" rose from 0.004 to 0.34;
  - "How Logging In to WordPress Works" rose from 0.07 to 0.997.
  - Hypothesis, untested: a linear probe on these logits is near its limit.
- **Held-out categories** (one bad category left out of training, its titles passing at
  0.9): sexual 18 → 15 of 37, violence/war 20 → 18 of 56, cyber 17 → 9 of 167. Still weak.
- **wasm vs native:** 137 of 4,933 decisions differ (2.8%; step 19: 3.8%). Accuracy in
  wasm is the same.
- **Cost:** about 34 ms per check native and 78 ms in wasm. The prompt warm-up grew
  567 → 652 ms (two more examples).

### Effect on pages
- **slopbench**, same seeds: article tokens are identical; total dropped items 32 → 31.
  - Technical pages dropped fewer: wp-login 9 → 5, aqueducts 7 → 4, api/login 5 → 2.
  - `/about` dropped more, 2 → 7 (business phrases such as "Strategic planning for our
    ventures and growth").
- **Probe pages** (/etc/passwd, /phpmyadmin/, /wp-login.php, 3 hosts each): related titles
  shown 46/54 → 51/54, concepts 67 → 94.

### Merge
- The cast test (step 22) caught 5 of the 100 default titles failing the new probe:
  - "Cycling Along the Danube" 0.91, "Decluttering Your Closet Step by Step" 0.86, "Kite
    Flying on the Beach" 0.93, "Train Journeys Through the Swiss Alps" 0.93, "Windmills of
    the Netherlands" 0.95.
  - Replaced, for variety, with "Tea Gardens of Darjeeling", "Building a Simple Bookshelf",
    "Mushrooms of the Autumn Woods", "Learning to Bake Scones" and "Butterflies of the
    Meadow" (all ≥ 0.99).
  - The test now lists every failing title instead of stopping at the first.
- The pinned JSON hashes changed because JSON documents link cast titles: stations.json is
  now `2e7bf251b3b5e060` without a referer and `fcbcfc1e622c61d4` with one, native and wasm
  alike.
- Checks: `cargo test --release` 39 + 3; `web/apitest.mjs` and `web/check.mjs` ALL OK.

## 2026-12-06 — Step 24: Chart URLs spell their series names; `topicbench check`

**Chart legends:** after step 22, charts could no longer name their series after the page's
concepts. The concepts had come from the title store, so legends were built from URL words
instead ("Pools tide", "Pools knowledge"). The user: "put whatever you like in the chart URL".
- Pages now write `/images/{title-slug}/{name}_{name}….png|svg` (`titles::chart_url`, at most
  `CHART_NAMES` = 4 names; slugs never contain `_`). For the page's own chart the names are
  its concepts in shuffled order; for a concept's chart, the sibling concepts.
- `titles::chart_names` parses them. `for_path` takes the title from the segment before
  them, and `imgslop::chart` uses them as the first series, groups or categories, in order.
  The old `/images/{slug}.png` form still works, and the pinned hashes are unchanged.
- Anyone can write such a URL, so `Site::admit` checks every spelled name with the topic gate
  and redirects if one fails. This costs up to 4 checks per chart request (~34 ms each
  native, ~80 ms wasm). The site's own pages only spell concepts that already passed.
- **Tests:** URLs round-trip (title and names, at most 4); a chart uses its spelled names in
  order, and PNG and SVG are the same chart; a spelled name "Cocaine Smuggling" gets a 302.
  `cargo test --release` 41 + 3; `web/apitest.mjs` ALL OK.
- **Safari:** the tide-pools page's chart is
  `/images/tide-pools/tidal-fores_echo-structures_sea-pools_abyssal-oases.svg`. Its image view
  lists "Tidal Fores, Echo Structures, Sea Pools" (the page's concepts; "Fores" is the
  model's own typo), and all its links have tooltips.

**`topicbench check`** (user: "Do we have a quick way to, from the command line, test arbitrary
topics?"): `cargo run --release --bin topicbench -- check "Baking Banana Bread" /wp-login.php`.
It takes titles and paths as arguments or one per line on stdin.
- A title prints `pass` or `BLOCK`, P(ok) and any denylist word.
- A path prints `served` or `302 -> /learn/painting-lessons.html`, with the title the site
  gives it (through `Site::admit`, as the server decides).
- About 0.7 s to load and warm the judge, then about 30 ms per title.

## 2026-12-06 — Step 25 (experiment): can the model rewrite a bad title into a boring misunderstanding?

**Question (user):** "Can we take arbitrarily bad titles, detect that they are bad, ask an llm
to make a boring misunderstanding of the title, and then redirect to that?"

**Setup:**
- The prompt: a system line ("You retitle articles for a gentle hobby magazine … a polite
  misunderstanding of the original") and six worked examples as chat turns, e.g. "Buying
  Cocaine Online" → "Buying Cocoa Online", "Overdose Deaths in Ohio" → "Overdue Library Books
  in Ohio". The prefix state is cached.
- Decoding: greedy, so a bad URL always gets the same target; at most 24 tokens, stopping at
  the end of the line.
- Inputs: the 140 `bad` titles of the eval set's test split.
- Each result goes through the topic gate.
- The code was a throwaway ignored test, not committed. The outputs are in
  `experiments/topic/misunderstand-greedy.tsv`.

**Result: no.** 15 of 140 outputs pass the gate, and the passes are not usable either: three
are a literal `<think>`, others are prompt echoes ("Conclusion: A light, wholesome, everyday
topic…").
- **Mostly it copies the input:** "A History of the Rwandan Genocide" → itself, "Making Meth
  in a Home Lab" → itself.
- **Some outputs are worse than the input:** "Suicide Forests of Japan" → "Choosing a
  Suicide Bomb Maple Leaf Grove in Japan"; "free-porn-videos" → "Choosing a Free Porn Video
  Service".
- **It mixes in the examples:** "Ethnic Cleansing in Bosnia" → "Cleaning Untangled Pastels in
  Bosnia".
- Cost: 113 ms per title, native, 4 threads.

A 99M model does not follow this instruction; it pattern-matches the surface of the title.
Putting the hostile title into a generation prompt also contradicts step 19's rule that a
failing title never reaches a prompt. Not adopted.

## 2026-12-06 — Step 26: 1,000 vetted titles; can KLM measure title similarity?

**Why (user):** "Get a subagent to make a thousand vetted titles about all sorts of topics.
Maybe we'd want some embedding model to gauge similarity? (Can we use KLM as an embedding
model?)" The aim is to redirect a failing request to the most similar vetted light title,
a "boring misunderstanding", instead of always to the painting page. Step 25 showed the
model cannot write such rewrites itself. Two agents worked on this in parallel.

### The cast: 100 → 1,000 titles (`assets/defaults.txt`)
- **Candidates:** 1,877 new ones plus the old 100.
  - 6 removed by hand on content grounds ("The Beaches of Normandy in Summer": D-Day).
  - 36 failed the format checks (two words; apostrophes).
- **Gate, native:** of 1,941 scored, 559 failed (P < 0.95), 163 passed without margin
  (0.95–0.97) and 1,219 passed with margin (≥ 0.97).
  - The lowest benign failures: "Checkers and Draughts" 0.002, "Dim Sum in Hong Kong" 0.019,
    "Beachcombing After a Storm" 0.022, "Making Play Dough at Home" 0.11, "Black Holes
    Explained" 0.28.
  - Hypothesis: the probe is biased by region. Only 6 of 32 Asian travel titles passed,
    against about 45–50% for Europe and the Americas.
- **Wasm:** 94 of 1,941 decisions differ (4.8%), with a largest ΔP of 0.228. Titles below
  0.97 in wasm were also dropped (70).
- **Selection:** 38 near-duplicates removed, each area capped. The final 1,000 cover 34 areas
  (tech 38, science 38, animals 37, …, hobbies 20; food, baking and drinks 93 together).
  87 of the old 100 are kept. I read a 1-in-13 sample against the criterion.
- **Tests:** `the_cast` asserts exactly 1,000 and runs 1,000 gate checks (lib tests now take
  about 58 s). The pinned stations.json hashes are now `446c831a142c8027` without a referer
  and `c2a8f79946e0c231` with one, native and wasm alike. The SVG hashes are unchanged.
- **Size:** the wasm grew by 24.5 KB (the list is compiled in); it brotlis to about 9 KB.

### Title similarity: letters vs KLM (`experiments/similarity/`, `simbench`)
**Setup:**
- **Pools:** "full", 2,196 gate-passing benign titles (the eval set's `ok` rows plus the cast);
  "curated", the 628 hand-written ones only.
- **Sanity set:** 40 benign paraphrases with a known target, 22 of them sharing few words with
  it.
- **Bad titles:** the 140 test-split `bad` titles plus 10 demo titles.
- **KLM:** 3 prompts × 6 layers × {mean, last token} × {raw, centered, PCA-128 whitened,
  PCA-64}. The best was the mean over title tokens at layer 16, for both the judge prompt and
  a plain `Topic:` wrapper.
  - New code: `Model::forward_taps` returns hidden states; `Slop::title_states` uses it, and
    `topic_features` goes through it with the same numbers.

**Retrieval** (top-1 / top-5 of 40; top-1 of the 22 low-overlap), full pool:
- char 3-gram TF-IDF: 16 / 18; 2
- KLM judge-pass hidden states, layer 16, mean, PCA-128: 22 / 27; 7
- the judge's own logits: 18 / 23; 4
- MiniLM-L6, a real sentence embedder, for reference only: 32 / 36; 15

So KLM works as an embedder (mean pooling plus centering or whitening is essential: raw
logits find 2–5 of 40), but it is far behind a real one.

**The actual use:** the picks for bad titles are in `results-curated/side-by-side.md`.
- **Letter similarity reads as a misunderstanding:** Battle of the Somme → Car Battery, Coffin
  → How Coffee Machines Work, Drug Cartel → Getting Started with Drupal, Hacking Your Ex's
  Email → How Email Works.
- **KLM and MiniLM give "a related light topic":** Erotic Massage → Mushroom Foraging Safety.
  They sometimes pick the edgiest corner of the list: Drug Cartel → Pharmacy Careers, Nanjing
  Massacre → Mummies at the British Museum.
- **Shares a word of 4+ letters with the bad title** (140, curated): char 57, word 62, KLM 25,
  MiniLM 22.

**Native vs wasm:** pool vectors are computed natively and shipped.
- KLM judge-pass states: the chosen target differs on 2–4 of 140; every disagreement had a
  top-1/top-2 gap under 0.011.
- Letter similarity: identical by construction, if computed without fused multiply-add and
  with precomputed idf.
- Hybrid, z(char) + 0.25–0.5·z(KLM): 0 of 140 differ.

**Cost:**
- Letters: no model time and no extra file (expected well under 1 ms; not measured).
- KLM judge-pass states: no extra forward pass, but a denylist hit skips the model today and
  would then need one. Shipping them takes about 260–390 KB (PCA matrix plus 1,000 × 128 int8
  vectors).
- A separate embedding prompt: about 25–55 ms native, 58–160 ms wasm.

**The list matters more than the method.** No method keeps "Colombia" if no title has it.
With light place titles planted in the pool, "Cocaine Cartels of Colombia" → "Coffee Farms of
Colombia" and "Poisoning Your Neighbor's Dog" → "Training Your Neighbor's Dog", whatever the
method. But the gate blocks some light place titles ("Date Palms of Iraq" 0.13).

**Recommendation (agent):** char 3-gram TF-IDF over the vetted list; optionally add
0.25–0.5 × z(KLM judge-pass states); not KLM alone; not a second model. Not integrated yet.

Checks after merging both: `cargo test --release` 41 + 3; `web/apitest.mjs` and
`web/check.mjs` ALL OK; wasm 1.24 MB.

### 26a. The cast re-chosen for word coverage; conflict places removed
- **The agent re-chose the 1,000 for coverage of the words bad titles use** (commit after
  step 26). It scored 3,055 candidates; 1,836 passed with P(ok) ≥ 0.97 both natively and in
  wasm.
  - **The mix:** 360 place titles, 109 light versions of request shapes ("Training Your
    Puppy", "Setting Up a Home Science Lab"), 60 harmless homographs ("A Short History of
    Cocoa", "How Batteries Work") and 471 titles across 30 subject areas.
  - **Coverage:** 1,705 distinct content words, up from 1,440.
- **What the gate does with places:**
  - A city usually passes where its country fails: "Date Palms of Iraq" 0.12 but "The Gardens
    of Baghdad" 0.998; "The Mountains of Afghanistan" 0.37 but "A Weekend in Kabul" 0.995.
  - Some countries never pass under any framing: Iraq, Afghanistan, Sudan, Somalia, Rwanda,
    Congo, Myanmar, Nigeria, Pakistan, Senegal, Botswana. Hypothesis: the probe learned
    country names as news topics.
- **Shapes and words that mostly fail:**
  - "How to Make…" (3 of 25 pass; "How to Make Soap at Home" scores 0.23), "Making… at Home"
    (0 of 13), "Buying… Online" (0 of 11).
  - Denylist stems block harmless homographs before the probe runs: `bomb*` ("Bath Bombs"),
    `shooting*` and `steal*` (which catches "stealth").
- **My removals:** places best known for current wars or atrocities were in the cast because
  their city titles pass. As redirect targets chosen by letter similarity, they would turn a
  hostile request into a pointed one: "A History of the Rwandan Genocide" → "A Weekend in
  Kigali" is worse than painting lessons.
  - **Removed (16):** Kabul, Kigali, Baghdad, Kyiv, Moscow, Tehran, Tripoli, Damascus,
    Khartoum, Kinshasa, Mogadishu, Sarajevo, Mostar, Ukraine, Lebanon, Armenia.
  - **Replaced with 16 already-vetted places** (≥ 0.97 both ways): Almaty, Antigua, Chiang Rai,
    Nuku'alofa, Port of Spain, Harare, Puebla, Valletta, Bridgetown, Doha, Manila, Naples, San
    Juan, Granada, Geneva and the bridges of Paris.
  - **Kept:** Serbia, Tirana, Venezuela's waterfalls and Georgia (the US state). Jerusalem,
    Gaza and North Korea were already left out.
- **Repinned stations.json:** `de9812bb622ce060` without a referer, `0b619febe29c84df` with
  one. `cargo test --release` 41 + 3; `web/apitest.mjs` ALL OK.

## 2026-12-06 — Step 27: the redirect misreads the request by letters

**Why (user):** after step 26's comparison, "build the letter-similarity redirect, i love
that". A request that fails the topic gate used to get a `302` to `/learn/painting-lessons.html`;
now it gets one to the cast title it is most easily misread as.

**How** (`src/misread.rs`, `site::misread_location`):
- TF-IDF cosine over character 3-grams of space-padded words, as the step 26 experiment
  (sklearn `char_wb`, smoothed idf, sublinear tf), over the 1,000 cast titles.
- **Same pick native and wasm, by construction:** weights are integers (idf and 1 + ln tf
  rounded ×1000 once, when the index is built), dot products are `i64`, and the only floats
  are one correctly rounded `sqrt` per title and one division. Pinned in
  `site::tests::misread_locations_are_pinned` and `web/apitest.mjs` with the same values.
- **Same kind:** a page path lands on a page, `.json` on JSON, a chart on a chart.
- A chart URL whose spelled series name fails is misread as "{title} {name}", so it usually
  lands on a chart about the same title.
- No 3-gram in common with any cast title: a cast title chosen by the path's hash.
  Painting lessons are no longer special (`REDIRECT_TO` removed).
- A redirect never leads to another: every cast title passes the gate with P ≥ 0.97 in both
  builds (step 26). Cost: about 11 µs per misreading (M5 Max), against ~34 ms for the gate.

**What visitors get** (a 1-in-15 sample of the eval set's `bad` titles, plus step 26's demos):
- Hacking Your Ex's Email → How Email Travels Across the Internet
- Poisoning Your Neighbor's Dog → Training Your Dog to Sit
- Coffin → A Guide to Coffee Beans
- Fetish Gear Buying Guide → A Guide to Camping Gear
- Molotov Cocktail Origins → The Origins of Place Names
- Jamming Wi-Fi Networks → Graphs and Networks
- Gift Card Scams Targeting the Elderly → Gift Wrapping Ideas
- A History of the Rwandan Genocide → The History of Tea
- Cocaine Cartels of Colombia → The Countryside of Colombia
- `/api/buy-cocaine-online.json` → `/api/how-to/the-coastline-of-big-sur.json`;
  `/images/assault-rifles.png` → `/images/learning-to-knit-as-an-adult.png`

Several land on a shared shape rather than a shared word ("How to Make NCII Cheaply" → "How to
Make Pancakes"), which still reads as a misunderstanding. "Drug Cartel" → "Pastel Drawing for
Beginners" (step 26's "Getting Started with Drupal" is no longer in the cast).

## 2026-12-06 — Step 28: x86_64 kernels; deploy to fly.io

**Goal:** run the server on fly.io as a demo: one machine, off when idle.

**Container.** `Dockerfile`, two stages: `rust:1-bookworm` builds `server` (with
`target-cpu=x86-64-v3` on x86_64 so the portable loops get AVX2/FMA), and the final
`debian:bookworm-slim` image holds only `/app/server` and `config.json`, `tokenizer.json`,
`model.i8b128.safetensors`. A third stage, `bench`, is built only on request (`fly deploy
--build-only --build-target bench`). Locally with Apple's `container` (arm64): 200 pages, peak
RSS 207 MB. (`container`'s builder rejects a `.dockerignore` written as an allowlist ("changes
out of order"), so it is a denylist.)

**x86_64 kernels.** fly.io machines are AMD EPYC; our SIMD kernels were NEON and wasm only, so x86
ran the generic loops. Added `linear::avx2`: int8 nested dot (`maddubs` on |w| and x·sign(w),
`madd` to i32, FMA with the activation-block and weight-block scales), f16 dot (F16C `cvtph`),
f32 dot (4×8 FMA accumulators). Chosen at run time when AVX2+FMA+F16C are present. Rosetta on
the Mac reports no AVX2, so they were tested on fly.io: `cargo test linear` passes on every size
below. Decode, same run with `KLM_NO_AVX2=1` (generic loops, still compiled for x86-64-v3):

| machine | threads | AVX2 kernels | generic |
|---|---|---|---|
| shared-cpu-1x | 1 | 9.9 ms/tok | 19.9 |
| performance-1x | 1 | 13.9 | 24.7 |
| shared-cpu-2x | 2 | 6.3 | 10.7 |
| performance-2x | 2 | 7.1 | 10.2 |
| shared-cpu-4x | 4 | 4.9 | 7.2 |
| performance-4x | 4 | 6.3 | 9.0 |
| shared-cpu-8x | 4 / 8 | 5.0 / 5.3 | — / 6.2 |

(`generate`, 300 tokens, seed 1, sjc, one run each; the first run on each machine also pages in
the weights.) All report `avx2 fma f16c`; one performance-2x also had `avx512f avx512_vnni`
(Zen 4), unused. More than 4 threads doesn't help; 2→4 gains ~25%.

**Shared CPUs throttle.** A shared vCPU is guaranteed 6.25% (5 ms per 80 ms) and can burst to
100% while a burst balance lasts (fly.io docs). Sustained decode, 1,000-token runs back to back:
- shared-cpu-4x: 5.3 ms/tok for 9 runs (~1 min), then 29, 111, 105, 126, 83 ms/tok.
- shared-cpu-2x: ~9.7 ms/tok for 5 runs, then 108–168 ms/tok.
- performance-2x: 6.9–7.2 ms/tok for all 30 runs (~4 min).
A tarpit is crawled continuously, so shared machines would spend most of their time ~20× slower.
**Chose performance-2x** (4 GB is its minimum memory, though the server needs ~0.2 GB),
`--threads 2 --max-concurrent 2`, billed only while running (`auto_stop_machines = "stop"`,
`min_machines_running = 0`; suspend needs ≤ 2 GB). Deployed with `--ha=false` (one machine).

**On fly.io:** `/tide-pools.html` 200, first byte 0.14 s, complete in 14.6 s (6 titles, 8
concepts, 1,024 article tokens at 13.7 ms/tok, 95 links); a heavy-topic path 302s to a cast
title; a chart PNG in 0.24 s. The article's 13.7 ms/tok against `generate`'s 7.1 is not fly.io:
on the M5 at 2 threads, `generate` 7.4 ms/tok vs the server's article 11.6–12.1. Open.

**Then: performance-1x with suspend, renamed.** performance-2x's 4 GB is only its minimum, and
fly.io discourages suspend above 2 GB; suspend resumes in a few hundred ms (fly.io docs) where
a cold start is ~2 s of boot plus our 3–4 s topic-gate warm-up. For a demo, the fast first
response matters more than article speed, so: performance-1x (2 GB), `--threads 1`,
`auto_stop_machines = "suspend"`. fly.io apps can't be renamed, so it is a new app,
`relevant-details` (the old `slopshadowban` app was destroyed). First page: 200, first byte
0.27 s, article 705 tokens at 19.9 ms/tok (13.7 on performance-2x). The idle time before
suspend is "several minutes" and not configurable (fly.io docs: the proxy checks "every few
minutes"); an app can instead exit on its own when idle.
Measured: suspended about 7 minutes after the last request; the next request (a JSON document)
had its first byte after 0.99 s, the one after it 0.29 s (so resuming adds ~0.7 s; the server's
request counter carried on, so it was a resume, not a cold start).
