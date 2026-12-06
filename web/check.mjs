// The browser build's model vs the PyTorch golden files and vs the native build (Node).
// usage: node web/check.mjs [--f32] [model_dir] [golden_dir] [native_dump_dir]
//   --f32: the f32 checkpoint (no int8 rounding): must match golden like native `check … f32`
//   (prefill and chunked max |Δlogit| < 1e-2, greedy identical).
//   Default, the packed int8 model: int8 activation rounding turns float-order and libm
//   differences into logit differences of up to ~1 between any two builds (native sdot vs native
//   generic differ that much too; step 14), so it is judged by mean KL(golden || build) per
//   position, the quality measure of steps 3–6: < 1e-2 per prompt (native: 4.5e-4–3.2e-3), and
//   with native dumps also < 2× native + 1e-3. Greedy agreement is shown, not required.
//   native_dump_dir: written by `check MODEL_DIR GOLDEN_DIR FILE.safetensors DUMP_DIR`.
import { readFileSync, readdirSync } from "node:fs";
import { initSync, Engine, ModelBytes } from "./pkg/slopweb.js";

const args = process.argv.slice(2);
const isF32 = args[0] === "--f32";
const [dir = "models/KLM-1.6-Chat", gdir = "golden-chat", ndir] = isF32 ? args.slice(1) : args;
const wasm = initSync({ module: readFileSync(new URL("./pkg/slopweb_bg.wasm", import.meta.url)) });

const VOCAB = 4160;
const f32 = (path) => { const b = readFileSync(path); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
const maxdiff = (a, b, off = 0) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[off + i])); return m; };
const argmax = (l) => { let best = 0; for (let i = 0; i < 4100; i++) if (l[i] > l[best]) best = i; return best; };
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
// Mean over positions of KL(softmax(p) || softmax(q)) on the 4100 real tokens.
function kl(p, q) {
  const n = p.length / VOCAB;
  let total = 0;
  for (let t = 0; t < n; t++) {
    const o = t * VOCAB, R = 4100;
    let mp = -Infinity, mq = -Infinity;
    for (let i = 0; i < R; i++) { mp = Math.max(mp, p[o + i]); mq = Math.max(mq, q[o + i]); }
    let zp = 0, zq = 0;
    for (let i = 0; i < R; i++) { zp += Math.exp(p[o + i] - mp); zq += Math.exp(q[o + i] - mq); }
    let k = 0;
    for (let i = 0; i < R; i++) {
      const lp = p[o + i] - mp - Math.log(zp), lq = q[o + i] - mq - Math.log(zq);
      k += Math.exp(lp) * (lp - lq);
    }
    total += k;
  }
  return total / n;
}

let t0 = performance.now();
const file = readFileSync(`${dir}/${isF32 ? "model.safetensors" : "model.i8b128.safetensors"}`);
const bytes = new ModelBytes(file.length);
new Uint8Array(wasm.memory.buffer, bytes.ptr(), file.length).set(file);
const engine = new Engine(bytes, readFileSync(`${dir}/config.json`, "utf8"), readFileSync(`${dir}/tokenizer.json`, "utf8"), isF32 ? "f32" : "packed");
console.log(`loaded in ${(performance.now() - t0).toFixed(0)} ms`);

let ok = true;
for (const name of readdirSync(gdir).filter((f) => f.endsWith(".json")).map((f) => f.slice(0, -5)).sort()) {
  const g = JSON.parse(readFileSync(`${gdir}/${name}.json`, "utf8"));
  const gold = f32(`${gdir}/${name}.logits.bin`);
  const ids = Uint32Array.from(g.ids);
  const tokOk = same(Array.from(engine.encode(g.text)), g.ids);
  const n = ids.length;

  // 1. whole prompt in one forward
  engine.reset();
  t0 = performance.now();
  const logits = engine.forward(ids, true);
  const prefillMs = performance.now() - t0;
  const dGold = maxdiff(logits, gold);

  // 2. prompt in two chunks, then token by token
  const split = Math.floor(n / 2);
  engine.reset();
  engine.forward(ids.slice(0, split), false);
  let last;
  for (const t of ids.slice(split)) last = engine.forward(Uint32Array.of(t), false);
  const dChunk = maxdiff(last, gold, (n - 1) * VOCAB);

  // 3. greedy decode
  engine.reset();
  let l = engine.forward(ids, false);
  const out = [];
  t0 = performance.now();
  for (let i = 0; i < g.greedy.length; i++) {
    const next = argmax(l);
    out.push(next);
    l = engine.forward(Uint32Array.of(next), false);
  }
  const msPerTok = (performance.now() - t0) / g.greedy.length;
  const gMatch = same(out, g.greedy);
  let line = `${name}: tokenizer ${tokOk ? "ok" : "MISMATCH"} | prefill ${n} tok ${prefillMs.toFixed(0)} ms, max|Δ| vs golden ${dGold.toExponential(2)}, chunked ${dChunk.toExponential(2)} | greedy vs golden ${gMatch ? "MATCH" : "differs"} (${msPerTok.toFixed(1)} ms/tok)`;
  ok &&= tokOk;
  if (isF32) {
    ok &&= dGold < 1e-2 && dChunk < 1e-2 && gMatch;
  } else {
    const k = kl(gold, logits);
    line += ` | KL vs golden ${k.toExponential(2)}`;
    ok &&= k < 1e-2;
    if (ndir) {
      const kn = kl(gold, f32(`${ndir}/${name}.logits.bin`));
      const gSame = same(out, JSON.parse(readFileSync(`${ndir}/${name}.greedy.json`, "utf8")));
      line += ` (native ${kn.toExponential(2)}), greedy vs native ${gSame ? "same" : "differs"}`;
      ok &&= k < 2 * kn + 1e-3;
    }
  }
  console.log(line);
}
console.log(ok ? "ALL OK" : "FAILURES");
process.exit(ok ? 0 : 1);
