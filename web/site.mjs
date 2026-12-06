// Assemble the static site: node web/site.mjs [--base /] [--out dist] [--model DIR]
// Run ./web/build.sh first (web/pkg). Output:
//   index.html, 404.html     the shell (404.html: static hosts serve it for every unknown path,
//                            so deep links and reloads of /any/page.html start the shell too)
//   _app/shell.js, worker.js, pkg/   the app
//   favicon.ico, apple-touch-icon(-precomposed).png   the logo, drawn by the wasm build: browsers
//                            ask the host for these before any script runs
//   _app/model/manifest.json + the model in parts of PART bytes named by content hash (cached
//                            forever by the worker; hosts like Cloudflare Pages cap files at 25 MiB)
// --base: the URL path the site is served under ("/" or e.g. "/slopshadowban/").
import { createHash } from "node:crypto";
import { copyFileSync, cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { initSync, favicon_ico, logo_png } from "./pkg/slopweb.js";
import { join } from "node:path";

const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, all) => (v.startsWith("--") ? [...a, [v.slice(2), all[i + 1]]] : a), []));
const base = args.base ?? "/";
const out = args.out ?? "dist";
const modelDir = args.model ?? "models/KLM-1.6-Chat";
const web = new URL(".", import.meta.url).pathname;
const PART = 16 * 2 ** 20;
if (!/^\/([A-Za-z0-9._-]+\/)*$/.test(base)) throw new Error(`--base must look like / or /a/b/ (got ${base})`);

rmSync(out, { recursive: true, force: true });
mkdirSync(join(out, "_app/model"), { recursive: true });

const shell = readFileSync(join(web, "static/index.html"), "utf8").replaceAll("{{BASE}}", base);
writeFileSync(join(out, "index.html"), shell);
writeFileSync(join(out, "404.html"), shell);
for (const f of ["shell.js", "worker.js"]) copyFileSync(join(web, "static", f), join(out, "_app", f));
// The whole package: wasm-bindgen puts inline JS in pkg/snippets/.
cpSync(join(web, "pkg"), join(out, "_app/pkg"), { recursive: true, filter: (f) => !f.endsWith(".d.ts") && !f.endsWith(".gitignore") });
initSync({ module: readFileSync(join(web, "pkg/slopweb_bg.wasm")) });
writeFileSync(join(out, "favicon.ico"), favicon_ico());
for (const f of ["apple-touch-icon.png", "apple-touch-icon-precomposed.png"]) writeFileSync(join(out, f), logo_png(180));

const hash = (b) => createHash("sha256").update(b).digest("hex").slice(0, 12);
const named = (name, bytes) => {
  const f = name.replace(/(\.[a-z]+)$/, `.${hash(bytes)}$1`);
  writeFileSync(join(out, "_app/model", f), bytes);
  return f;
};
const model = readFileSync(join(modelDir, "model.i8b128.safetensors"));
const parts = [];
for (let off = 0; off < model.length; off += PART) {
  const bytes = model.subarray(off, Math.min(off + PART, model.length));
  parts.push({ file: named(`model.${parts.length}.bin`, bytes), offset: off, size: bytes.length });
}
const manifest = {
  total: model.length,
  parts,
  config: named("config.json", readFileSync(join(modelDir, "config.json"))),
  tokenizer: named("tokenizer.json", readFileSync(join(modelDir, "tokenizer.json"))),
};
writeFileSync(join(out, "_app/model/manifest.json"), JSON.stringify(manifest, null, 1));
console.log(`${out}: base ${base}, wasm ${(readFileSync(join(web, "pkg/slopweb_bg.wasm")).length / 2 ** 20).toFixed(2)} MiB, model ${parts.length} parts, ${(model.length / 2 ** 20).toFixed(1)} MiB`);
