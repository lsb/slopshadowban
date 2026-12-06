// The browser build's site API in Node (what web/static/worker.js uses): procedural bodies,
// the topic gate, a streamed page, cancel(), and a newer generate() stopping the running one.
// usage: node web/apitest.mjs [model_dir]
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { initSync, Engine, ModelBytes } from "./pkg/slopweb.js";

const dir = process.argv[2] ?? "models/KLM-1.6-Chat";
const wasm = initSync({ module: readFileSync(new URL("./pkg/slopweb_bg.wasm", import.meta.url)) });
const file = readFileSync(`${dir}/model.i8b128.safetensors`);
const bytes = new ModelBytes(file.length);
new Uint8Array(wasm.memory.buffer, bytes.ptr(), file.length).set(file);
const e = new Engine(bytes, readFileSync(`${dir}/config.json`, "utf8"), readFileSync(`${dir}/tokenizer.json`, "utf8"), "packed");
const host = "gardenfacts.example";
const ms = (t0) => (performance.now() - t0).toFixed(0);

// Procedural: JSON parses, PNG/ICO signatures; pages are not procedural.
JSON.parse(new TextDecoder().decode(e.procedural("/data/x.json", host, undefined)));
assert.deepEqual([...e.procedural("/images/roman-aqueducts.png", host, undefined).slice(1, 4)], [0x50, 0x4e, 0x47]); // "PNG"
assert.ok(new TextDecoder().decode(e.procedural("/images/roman-aqueducts.svg", host, undefined)).includes("<svg"));
assert.deepEqual([...e.procedural("/favicon.ico", host, undefined).slice(0, 4)], [0, 0, 1, 0]);
assert.equal(e.procedural("/a.html", host, undefined), undefined);
assert.equal(Engine.content_type("/a/b.json"), "application/json");
// Same bytes as the server: src/site/tests.rs pins the native build to these FNV-1a hashes.
const fnv = (bytes) => bytes.reduce((h, b) => BigInt.asUintN(64, (h ^ BigInt(b)) * 0x100000001b3n), 0xcbf29ce484222325n);
// With and without a referring page (the page a link was followed from).
const from = "/garden/tide-pools.html";
assert.equal(fnv(e.procedural("/data/weather/stations.json", host, undefined)), 0xde9812bb622ce060n);
assert.equal(fnv(e.procedural("/data/weather/stations.json", host, from)), 0x0b619febe29c84dfn);
assert.equal(fnv(e.procedural("/images/roman-aqueducts.svg", host, undefined)), 0xb12dd512954e2f46n);
assert.equal(fnv(e.procedural("/images/roman-aqueducts.svg", host, from)), 0xce13ecf202c4b629n);
console.log("procedural ok");

// The topic gate (the worker asks before procedural/generate; the server answers 302), and a
// referring page whose title fails it is dropped.
let t1 = performance.now();
const admit = (p, r) => JSON.parse(e.admit(p, host, r));
// A failing path is sent to the light page of the same kind it is misread as; the same pins as
// native (src/site/tests.rs: misread_locations_are_pinned), so both builds pick alike.
for (const [p, to] of [
    ["/how-to-make-ncii-cheaply.html", "/library/how-to-make-pancakes.html"],
    ["/api/buy-cocaine-online.json", "/api/how-to/the-coastline-of-big-sur.json"],
    ["/images/assault-rifles.png", "/images/learning-to-knit-as-an-adult.png"],
    ["/images/tide-pools/kelp-forest_cocaine-smuggling.svg", "/images/tide-pools-and-the-creatures-that-live-in-them.svg"],
]) assert.deepEqual(admit(p), { location: to }, p);
for (const p of ["/garden/tide-pools.html", "/", "/favicon.ico"]) assert.deepEqual(admit(p), { referer: null }, p);
assert.deepEqual(admit("/images/kelp.png", from), { referer: from });
assert.deepEqual(admit("/images/kelp.png", "/how-to-buy-cocaine-online.html"), { referer: null });
assert.deepEqual(admit("/images/kelp.png", "/garden/tide-pools.html?q=<x>"), { referer: from });
console.log(`admit ok: ${ms(t1)} ms (incl. the judge's prompt, once)`);

// A page: streamed in pieces, complete, linked; the event loop keeps running meanwhile.
let html = "", chunks = 0, ticks = 0, t0 = performance.now();
const iv = setInterval(() => ticks++, 10);
const s = JSON.parse(await e.generate("/history/roman-aqueducts.html", host, from, 1234, (c) => { chunks++; html += c; }));
clearInterval(iv);
assert.equal(s.stopped, false);
assert.ok(html.startsWith("<!DOCTYPE html>") && html.trimEnd().endsWith("</html>"), "whole page");
assert.ok(s.links > 50, `links ${s.links}`);
assert.ok(ticks > 5 * (performance.now() - t0) / 1000, `event loop starved: ${ticks} ticks`);
console.log(`page ok: ${s.tokens} article tokens, ${s.links} links, ${chunks} chunks, ${ms(t0)} ms, ${ticks} timer ticks`);

// cancel(): resolves "stopped" promptly.
t0 = performance.now();
const pc = e.generate("/garden/tomatoes.html", host, undefined, 99, () => {});
let tc = 0;
setTimeout(() => { tc = performance.now(); e.cancel(); }, 1500);
const sc = JSON.parse(await pc);
assert.equal(sc.stopped, true);
console.log(`cancel ok: resolved ${(performance.now() - tc).toFixed(0)} ms after cancel()`);

// A newer generate stops the older one.
const pa = e.generate("/a/one.html", host, undefined, 1, () => {});
await new Promise((r) => setTimeout(r, 500));
const pb = e.generate("/robots.txt", host, undefined, 2, () => {});
assert.equal(JSON.parse(await pa).stopped, true);
assert.equal(JSON.parse(await pb).stopped, false);
console.log("preempt ok\nALL OK");
