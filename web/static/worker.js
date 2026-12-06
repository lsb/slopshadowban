// The site's "server", in a Web Worker: the wasm build of site::Site (model + generators).
// The model is downloaded once (in parts, cached with the Cache API) straight into wasm memory.
//
// in:  {type: "load"}
//      {type: "get", id, path, host, seed}   a response; a newer page generation stops the
//                                             running one at its next token (Engine.generate)
//      {type: "cancel"}                       stop the running generation
// out: {type: "progress", loaded, total} | {type: "ready", ms} | {type: "error", id?, message}
//      {type: "body", id, contentType, bytes}            procedural (JSON, chart, icon)
//      {type: "start", id, contentType} {type: "chunk", id, text}... {type: "done", id, stats}

import init, { Engine, ModelBytes } from "./pkg/slopweb.js";

const APP = new URL("./", import.meta.url); // .../_app/
const CACHE = "slop-model";
let engine = null;

async function cached(url) {
  // Model parts are named by content hash, so a cached copy is always the right one.
  const cache = "caches" in self ? await caches.open(CACHE).catch(() => null) : null;
  const hit = cache && (await cache.match(url));
  if (hit) return hit;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  if (cache) await cache.put(url, res.clone()).catch(() => {});
  return res;
}

async function load() {
  const t0 = performance.now();
  const wasm = await init({ module_or_path: new URL("pkg/slopweb_bg.wasm", APP) });
  const m = await (await fetch(new URL("model/manifest.json", APP), { cache: "no-cache" })).json();
  const [config, tokenizer] = await Promise.all(
    [m.config, m.tokenizer].map(async (f) => (await cached(new URL(`model/${f}`, APP))).text()),
  );
  // Drop cached parts of other model versions.
  if ("caches" in self) {
    const cache = await caches.open(CACHE);
    const keep = new Set([...m.parts.map((p) => p.file), m.config, m.tokenizer].map((f) => new URL(`model/${f}`, APP).href));
    for (const req of await cache.keys()) if (!keep.has(req.url)) await cache.delete(req);
  }
  const bytes = new ModelBytes(m.total);
  const ptr = bytes.ptr();
  let loaded = 0;
  // Parts in parallel, each streamed into its place in wasm memory.
  await Promise.all(
    m.parts.map(async (p) => {
      const res = await cached(new URL(`model/${p.file}`, APP));
      const reader = res.body.getReader();
      let at = ptr + p.offset;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        // wasm memory doesn't grow while we write (no allocation happens), but view it fresh anyway.
        new Uint8Array(wasm.memory.buffer, at, value.length).set(value);
        at += value.length;
        loaded += value.length;
        postMessage({ type: "progress", loaded, total: m.total });
      }
      if (at !== ptr + p.offset + p.size) throw new Error(`${p.file}: ${at - ptr - p.offset} bytes, expected ${p.size}`);
    }),
  );
  engine = new Engine(bytes, config, tokenizer, "packed");
  postMessage({ type: "ready", ms: performance.now() - t0 });
}

async function get({ id, path, host, seed }) {
  const contentType = Engine.content_type(path);
  const body = engine.procedural(path, host);
  if (body) {
    postMessage({ type: "body", id, contentType, bytes: body.buffer }, [body.buffer]);
    return;
  }
  postMessage({ type: "start", id, contentType });
  const stats = JSON.parse(await engine.generate(path, host, seed, (text) => postMessage({ type: "chunk", id, text })));
  postMessage({ type: "done", id, stats });
}

onmessage = ({ data }) => {
  const fail = (e) => postMessage({ type: "error", id: data.id, message: String(e?.message ?? e) });
  if (data.type === "load") load().catch(fail);
  else if (data.type === "get") (engine ? get(data) : Promise.reject(new Error("model not loaded"))).catch(fail);
  else if (data.type === "cancel") engine?.cancel();
};
