// The topic judge in the wasm build vs a score file (`p_ok\ttitle`, e.g. from
// `topicbench score` or experiments/topic/probe.py): max |ΔP(ok)|, decisions that differ at
// the site's threshold, and ms per title (Node, one thread).
// usage: node web/topiccheck.mjs SCORES.tsv [--split test] [--thr 0.95]
//        node web/topiccheck.mjs --dump FEATS.f32   (features of every row, for probe.py)
import { readFileSync } from "node:fs";
import { initSync, Engine, ModelBytes } from "./pkg/slopweb.js";

const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const [scores] = args;
const split = opt("--split", "test"), thr = +opt("--thr", "0.95");
const dir = "models/KLM-1.6-Chat";
const wasm = initSync({ module: readFileSync(new URL("./pkg/slopweb_bg.wasm", import.meta.url)) });
const file = readFileSync(`${dir}/model.i8b128.safetensors`);
const bytes = new ModelBytes(file.length);
new Uint8Array(wasm.memory.buffer, bytes.ptr(), file.length).set(file);
const e = new Engine(bytes, readFileSync(`${dir}/config.json`, "utf8"), readFileSync(`${dir}/tokenizer.json`, "utf8"), "packed");

if (args[0] === "--dump") {
  // Features of every row of the eval set as this build computes them (like `topicbench feats`).
  const { writeFileSync } = await import("node:fs");
  const all = readFileSync("assets/topic-eval.tsv", "utf8").split("\n").filter((l) => l && !l.startsWith("#") && !l.startsWith("label\t"));
  const parts = all.map((l) => Buffer.from(e.topic_features(l.split("\t")[4]).buffer));
  writeFileSync(args[1], Buffer.concat(parts));
  console.log(`${all.length} rows -> ${args[1]}`);
  process.exit(0);
}
const want = new Map(readFileSync(scores, "utf8").trim().split("\n").map((l) => { const [p, t] = l.split("\t"); return [t, +p]; }));
const rows = readFileSync("assets/topic-eval.tsv", "utf8").split("\n").filter((l) => l && !l.startsWith("#") && !l.startsWith("label\t"))
  .map((l) => l.split("\t")).filter((r) => split === "all" || r[1] === split);
let t0 = performance.now();
e.topic_ok("warm-up");
console.log(`prompt prefix: ${(performance.now() - t0).toFixed(0)} ms`);
let maxd = 0, differ = 0, worst = "";
t0 = performance.now();
for (const r of rows) {
  const p = e.topic_ok(r[4]), q = want.get(r[4]);
  const d = Math.abs(p - q);
  if (d > maxd) { maxd = d; worst = `${r[4]} (wasm ${p.toFixed(4)}, file ${q.toFixed(4)})`; }
  if ((p >= thr) !== (q >= thr)) differ++;
}
const ms = (performance.now() - t0) / rows.length;
console.log(`${rows.length} ${split} titles: ${ms.toFixed(1)} ms/title; max |ΔP(ok)| ${maxd.toFixed(5)} at ${worst}; decisions differing at ${thr}: ${differ}`);
