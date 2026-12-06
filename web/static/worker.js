// The site's "server", in a Web Worker: the wasm build of site::Site (model + generators).
// The model is downloaded once (in parts, kept with the Cache API) straight into wasm memory.
//
// in:  {type: "load"}
//      {type: "get", id, path, host, referer, seed, nav, image}
//          referer: the path of the page this request comes from (a followed link, an image on
//               a page), or undefined; the server gets it from the Referer header
//          nav: the page shown changes: a page still being written stops (a newer page
//               generation would stop it anyway; JSON and images wouldn't)
//          image: answer only with a procedural image, never with the model
// out: {type: "progress", loaded, total} | {type: "ready", ms} | {type: "error", id?, message}
//      {type: "redirect", id, location}                 the path's topic fails the topic gate:
//                                                         show `location` instead (server: 302)
//      {type: "body", id, contentType, bytes, info?}     procedural (JSON, chart, icon); info:
//                                                         a navigated chart's title, caption, legend
//      {type: "start", id, contentType} {type: "chunk", id, text}... {type: "done", id, stats}

import init, { Engine, ModelBytes } from "./pkg/slopweb.js";

const APP = new URL("./", import.meta.url); // BASE/_app/<version>/
const MODEL = new URL("../model/", APP); // shared by app versions; files named by content hash
const CACHE = "slop-model";
let engine = null;

async function fetchOk(url, init) {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`${new URL(url).pathname}: HTTP ${res.status}`);
  return res;
}

async function load() {
  const t0 = performance.now();
  const wasm = await init({ module_or_path: new URL("pkg/slopweb_bg.wasm", APP) });
  const m = await (await fetchOk(new URL("manifest.json", MODEL), { cache: "no-cache" })).json();
  // The Cache API exists only in secure contexts (https, localhost).
  const cache = "caches" in self ? await caches.open(CACHE).catch(() => null) : null;
  const url = (f) => new URL(f, MODEL).href;
  if (cache) {
    // Drop files of other model versions.
    const keep = new Set([...m.parts.map((p) => p.file), m.config, m.tokenizer].map(url));
    for (const req of await cache.keys()) if (!keep.has(req.url)) await cache.delete(req);
  }
  const abort = new AbortController(); // the first failure stops the other downloads
  const get = async (f) => (cache && (await cache.match(url(f)))) || { fresh: true, res: await fetchOk(url(f), { signal: abort.signal }) };
  const text = async (f) => {
    const r = await get(f);
    if (!r.fresh) return r.text();
    const t = await r.res.text();
    await cache?.put(url(f), new Response(t)).catch(() => {});
    return t;
  };
  const bytes = new ModelBytes(m.total);
  const ptr = bytes.ptr();
  let loaded = 0, last = 0;
  // Parts in parallel, each streamed into its place in wasm memory (progress as bytes arrive),
  // then a copy of the part put in the cache.
  const part = async (p) => {
    const r = await get(p.file);
    const res = r.fresh ? r.res : r;
    const reader = res.body.getReader();
    let at = ptr + p.offset;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (at + value.length > ptr + p.offset + p.size) throw new Error(`${p.file}: more than ${p.size} bytes`);
      // No allocation happens while we write, so wasm memory can't grow under us; view it fresh anyway.
      new Uint8Array(wasm.memory.buffer, at, value.length).set(value);
      at += value.length;
      loaded += value.length;
      if (performance.now() - last > 100 || loaded === m.total) {
        last = performance.now();
        if (!abort.signal.aborted) postMessage({ type: "progress", loaded, total: m.total });
      }
    }
    if (at !== ptr + p.offset + p.size) throw new Error(`${p.file}: ${at - ptr - p.offset} bytes, expected ${p.size}`);
    if (r.fresh && cache) {
      const copy = new Uint8Array(wasm.memory.buffer, ptr + p.offset, p.size).slice();
      await cache.put(url(p.file), new Response(copy)).catch(() => {});
    }
  };
  let config, tokenizer;
  try {
    [config, tokenizer] = await Promise.all([text(m.config), text(m.tokenizer), ...m.parts.map(part)]);
  } catch (e) {
    abort.abort();
    throw e;
  }
  engine = new Engine(bytes, config, tokenizer, "packed");
  postMessage({ type: "ready", ms: performance.now() - t0 });
}

async function get({ id, path, host, referer, seed, nav, image }) {
  if (nav) engine.cancel();
  // The topic gate: on the path (redirect) and on the referring page (dropped if it fails).
  const admitted = JSON.parse(engine.admit(path, host, referer));
  if (admitted.location !== undefined) {
    postMessage({ type: "redirect", id, location: admitted.location });
    return;
  }
  const from = admitted.referer ?? undefined;
  const contentType = Engine.content_type(path);
  // For an image shown on its own: what the chart shows (title, caption, legend), read in the
  // same step as the image so both describe the same chart.
  const info = nav ? engine.chart_info(path, host, from) : undefined;
  const body = engine.procedural(path, host, from);
  if (body) {
    postMessage({ type: "body", id, contentType, bytes: body.buffer, info: info && JSON.parse(info) }, [body.buffer]);
    return;
  }
  if (image) throw new Error(`${path}: not an image`);
  postMessage({ type: "start", id, contentType });
  const stats = JSON.parse(await engine.generate(path, host, from, seed, (text) => postMessage({ type: "chunk", id, text })));
  postMessage({ type: "done", id, stats });
}

onmessage = ({ data }) => {
  const fail = (e) => postMessage({ type: "error", id: data.id, message: String(e?.message ?? e) });
  if (data.type === "load") load().catch(fail);
  else if (data.type === "get") (engine ? get(data) : Promise.reject(new Error("model not loaded"))).catch(fail);
};
