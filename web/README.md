# The site in the browser

The same site as the HTTP server (`src/bin/server.rs`), as a static site: the language model
runs in your browser (WebAssembly, in a Web Worker), so any static file host can serve it
(S3, GitHub Pages, Cloudflare Pages…). How it works and how it was measured:
`RESEARCH_LOG.md`, step 14.

## Needs

- Rust via rustup, with the wasm target and wasm-bindgen's CLI at the version in `Cargo.lock`:

  ```
  rustup target add wasm32-unknown-unknown
  cargo install wasm-bindgen-cli --version 0.2.130 --locked
  ```

  (`web/build.sh` loads `~/.cargo/env` itself if `cargo` isn't on your PATH.)
- Node 20 or newer.
- The packed model in `models/KLM-1.6-Chat/`: `model.i8b128.safetensors`, `config.json`,
  `tokenizer.json` (not in git; see RESEARCH_LOG.md steps 0–6 for how it is made).

## Build and run locally

From the repository root:

```
./web/build.sh
node web/site.mjs
node web/serve.mjs dist 8000 /
```

Then open <http://127.0.0.1:8000/>. The first visit downloads the model (99 MiB); later visits
load it from the browser's cache.

`web/serve.mjs` only imitates a static host (files as they are, anything else gets `404.html`
with status 404); nothing runs server-side in production.

### Serving under a sub-path

If the site will live at e.g. `https://example.com/slop/`, build it for that path and serve it
there:

```
node web/site.mjs --base /slop/
node web/serve.mjs dist 8000 /slop/
```

and open <http://127.0.0.1:8000/slop/>.

## Deploy

Upload the contents of `dist/` as they are. The host must:

- answer unknown paths with `404.html` (S3 website hosting: set the error document to
  `404.html`; GitHub Pages and Cloudflare Pages do this by default) — every page URL of the
  site is "unknown" to the host, and the shell renders it;
- serve `.wasm` as `application/wasm`.

The model is cached only in secure contexts (https, or localhost): over plain http (e.g. an
S3 website endpoint without CloudFront) every visit downloads it again.

## Tests

```
node web/check.mjs                                  # the wasm model vs PyTorch golden files (int8: KL)
node web/check.mjs --f32 models/KLM-1.6-Chat golden-chat   # exact port check on the f32 weights (needs model.safetensors)
node web/apitest.mjs                                # the worker's API: JSON/charts, a streamed page, cancel
```
