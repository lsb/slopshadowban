// Assemble the static site: node web/site.mjs [--base /] [--out dist] [--model DIR]
// Run ./web/build.sh first (web/pkg). Output:
//   index.html, 404.html     the shell (404.html: static hosts serve it for every unknown path,
//                            so deep links and reloads of /any/page.html start the shell too),
//                            with the logo (drawn by the wasm build) inline as data: URIs
//   _app/<version>/shell.js, worker.js, pkg/   the app, in a directory named by the hash of its
//                            files (a cache can never mix an old slopweb.js with a new wasm)
//   _app/css/bootstrap-<version>.<hash>.min.css   the pages' stylesheet (assets/bootstrap/,
//                            stock), at the path the pages link (htmlslop::STYLESHEET)
//   .nojekyll              GitHub Pages (branch deploys) would otherwise drop `_app/`
//   _app/model/manifest.json + the model in parts of PART bytes named by content hash (cached
//                            forever by the worker; hosts like Cloudflare Pages cap files at 25 MiB)
// --base: the URL path the site is served under ("/" or e.g. "/slopshadowban/").
// --out: the output directory (emptied first).
import { createHash } from "node:crypto";
import { copyFileSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { initSync, favicon_ico, logo_png, stylesheet } from "./pkg/slopweb.js";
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
writeFileSync(join(out, ".nojekyll"), "");

initSync({ module: readFileSync(join(web, "pkg/slopweb_bg.wasm")) });
const dataUri = (type, bytes) => `data:${type};base64,${Buffer.from(bytes).toString("base64")}`;
// The app's files and their combined hash.
const pkgFiles = ["slopweb.js", "slopweb_bg.wasm", ...readdirSync(join(web, "pkg/snippets"), { recursive: true }).map((f) => join("snippets", f)).filter((f) => statSync(join(web, "pkg", f)).isFile())];
const appFiles = [...["shell.js", "worker.js"].map((f) => [f, join(web, "static", f)]), ...pkgFiles.map((f) => [join("pkg", f), join(web, "pkg", f)])];
const h = createHash("sha256");
for (const [name, src] of appFiles) h.update(name).update(readFileSync(src));
const app = `_app/${h.digest("hex").slice(0, 12)}/`;
for (const [name, src] of appFiles) {
  mkdirSync(join(out, app, name, ".."), { recursive: true });
  copyFileSync(src, join(out, app, name));
}
// The pages' stylesheet (stock Bootstrap), at the content-hashed path the pages link.
const css = stylesheet().slice(1);
mkdirSync(join(out, css, ".."), { recursive: true });
copyFileSync(join(web, "../assets/bootstrap/bootstrap.min.css"), join(out, css));
const shell = readFileSync(join(web, "static/index.html"), "utf8")
  .replaceAll("{{BASE}}", base)
  .replaceAll("{{APP}}", base + app)
  .replaceAll("{{STYLESHEET}}", base + css)
  .replace("{{FAVICON}}", dataUri("image/x-icon", favicon_ico()))
  .replace("{{TOUCH_ICON}}", dataUri("image/png", logo_png(180)));
writeFileSync(join(out, "index.html"), shell);
writeFileSync(join(out, "404.html"), shell);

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
console.log(`${out}: base ${base}, app ${app}, wasm ${(readFileSync(join(web, "pkg/slopweb_bg.wasm")).length / 2 ** 20).toFixed(2)} MiB, model ${parts.length} parts, ${(model.length / 2 ** 20).toFixed(1)} MiB`);
