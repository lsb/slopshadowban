// Title similarity experiment, wasm side: `simbench states` in the wasm build (Node, one thread).
// usage: node web/simstates.mjs judge|plain|eol TITLES.txt OUT_PREFIX
// Writes OUT_PREFIX.states.f32 (same layout as `simbench states`; for judge also
// OUT_PREFIX.feats.f32 and OUT_PREFIX.pok.tsv) and prints ms per title.
import { readFileSync, writeFileSync } from "node:fs";
import { initSync, Engine, ModelBytes } from "./pkg/slopweb.js";

const [wrapName, titlesFile, out] = process.argv.slice(2);
const wrap = { judge: 0, plain: 1, eol: 2 }[wrapName];
const dir = "models/KLM-1.6-Chat";
const wasm = initSync({ module: readFileSync(new URL("./pkg/slopweb_bg.wasm", import.meta.url)) });
const file = readFileSync(`${dir}/model.i8b128.safetensors`);
const bytes = new ModelBytes(file.length);
new Uint8Array(wasm.memory.buffer, bytes.ptr(), file.length).set(file);
const e = new Engine(bytes, readFileSync(`${dir}/config.json`, "utf8"), readFileSync(`${dir}/tokenizer.json`, "utf8"), "packed");
const titles = readFileSync(titlesFile, "utf8").split("\n").filter((l) => l);
e.title_states(wrap, "warm-up");
const states = [], feats = [], pok = [];
let t0 = performance.now();
for (const t of titles) states.push(Buffer.from(e.title_states(wrap, t).buffer));
const ms = (performance.now() - t0) / titles.length;
if (wrap === 0) {
  // Separate pass: the features and P(ok) the site's gate computes (the same forward pass).
  for (const t of titles) {
    feats.push(Buffer.from(e.topic_features(t).buffer));
    pok.push(`${e.topic_ok(t)}\t${t}`);
  }
  writeFileSync(`${out}.feats.f32`, Buffer.concat(feats));
  writeFileSync(`${out}.pok.tsv`, pok.join("\n") + "\n");
}
writeFileSync(`${out}.states.f32`, Buffer.concat(states));
console.log(`${titles.length} titles, ${wrapName}: ${ms.toFixed(1)} ms/title (wasm, Node)`);
