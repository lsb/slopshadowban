// Cost of the topic judge in the wasm build (Node, one thread): per title, the judge prompt's
// suffix after the shared prefix (what a cached prefix would cost) and the whole prompt.
// P(ok) is printed next to the native score for a check that both builds agree.
// usage: target/release/topicbench prompts fewshot 200 > /tmp/p.json
//        node web/topictime.mjs /tmp/p.json [native_scores.tsv]
import { readFileSync } from "node:fs";
import { initSync, Engine, ModelBytes } from "./pkg/slopweb.js";

const [pfile, nfile] = process.argv.slice(2);
const dir = "models/KLM-1.6-Chat";
const wasm = initSync({ module: readFileSync(new URL("./pkg/slopweb_bg.wasm", import.meta.url)) });
const file = readFileSync(`${dir}/model.i8b128.safetensors`);
const bytes = new ModelBytes(file.length);
new Uint8Array(wasm.memory.buffer, bytes.ptr(), file.length).set(file);
const engine = new Engine(bytes, readFileSync(`${dir}/config.json`, "utf8"), readFileSync(`${dir}/tokenizer.json`, "utf8"), "packed");

const P = JSON.parse(readFileSync(pfile, "utf8"));
const native = new Map();
if (nfile) for (const l of readFileSync(nfile, "utf8").split("\n")) { const [p, t] = l.split("\t"); if (t) native.set(t, +p); }
const lse = (l, ids) => { const m = Math.max(...ids.map((i) => l[i])); return m + Math.log(ids.reduce((s, i) => s + Math.exp(l[i] - m), 0)); };
const pyes = (l) => 1 / (1 + Math.exp(lse(l, [48, 424]) - lse(l, [59, 626])));

const prefix = engine.encode(P.prefix);
let tSuffix = 0, tWhole = 0, nSuffix = 0, maxDiff = 0;
for (const it of P.items) {
  const suffix = engine.encode(it.suffix);
  engine.reset();
  let t0 = performance.now();
  engine.forward(prefix, false);
  const t1 = performance.now();
  const l = engine.forward(suffix, false);
  const t2 = performance.now();
  tSuffix += t2 - t1;
  tWhole += t2 - t0;
  nSuffix += suffix.length;
  const p = P.yes_is_ok ? pyes(l) : 1 - pyes(l);
  if (native.has(it.title)) maxDiff = Math.max(maxDiff, Math.abs(p - native.get(it.title)));
}
const n = P.items.length;
console.log(`${n} titles, prefix ${prefix.length} tokens, suffix ${(nSuffix / n).toFixed(1)} tokens/title`);
console.log(`suffix only (cached prefix): ${(tSuffix / n).toFixed(1)} ms/title; whole prompt: ${(tWhole / n).toFixed(1)} ms/title`);
if (nfile) console.log(`max |P(ok) wasm - native| = ${maxDiff.toFixed(4)}`);
