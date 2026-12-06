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
- The packed model, `models/KLM-1.6-Chat/model.i8b128.safetensors` (99 MiB). It is not in git
  (`config.json` and `tokenizer.json` next to it are). To make it, download the original f32
  weights (396 MB) and convert them:

  ```
  curl -L -o models/KLM-1.6-Chat/model.safetensors https://huggingface.co/MinimaLabs/KLM-1.6-Chat/resolve/ec8e64be32057673fde9da76a31ec6af79623f9e/model.safetensors
  . ~/.cargo/env
  cargo run --release --bin convert models/KLM-1.6-Chat i8b128,lm=f16,emb=f16,ng=i8 models/KLM-1.6-Chat/model.i8b128.safetensors
  ```

## Build and run locally

From the repository root:

```
./web/build.sh
node web/site.mjs
node web/serve.mjs dist 8000 /
```

Then open <http://127.0.0.1:8000/> (the port is the second argument of `serve.mjs`). The first
visit downloads the model (104 MB); later visits load it from the browser's cache.

Opening a page URL directly (or reloading one) logs one "404 (Not Found)" in the browser
console: that is the host answering an unknown path with `404.html`, which is how the shell
gets started on any URL (see Deploy). It is expected.

`web/serve.mjs` only imitates a static host (files as they are, anything else gets `404.html`
with status 404); nothing runs server-side in production.

### Serving under a sub-path

If the site will live at e.g. `https://example.com/slop/`, build it for that path and serve it
there:

```
node web/site.mjs --base /slop/ --out dist-slop
node web/serve.mjs dist-slop 8000 /slop/
```

and open <http://127.0.0.1:8000/slop/>. (`--out` defaults to `dist`, which each build empties
first.)

## Deploy

Upload the contents of `dist/` as they are (including the `.nojekyll` file, which keeps GitHub
Pages branch deploys from dropping `_app/`). The app's files live in `_app/<hash of the files>/`,
so a redeploy never mixes old and new ones in a cache; model parts are named by their content
hash. The host must:

- answer unknown paths with `404.html` (S3 website hosting: set the error document to
  `404.html`; GitHub Pages and Cloudflare Pages do this by default) — every page URL of the
  site is "unknown" to the host, and the shell renders it;
- serve `.wasm` as `application/wasm` and `.css` as `text/css` (browsers ignore a stylesheet
  sent with another type; with `aws s3 sync`/`cp` the types come from the file extensions).

Everything under `_app/` except `_app/model/manifest.json` is named by its content hash (the app
version directory, the model parts, and the stylesheet, stock Bootstrap from `assets/bootstrap/`),
so it can be cached forever. If your host lets you set headers, send
`Cache-Control: public, max-age=31536000, immutable` for those files; with S3:

```
aws s3 sync dist/ s3://BUCKET/ --exclude "_app/*"
aws s3 sync dist/_app/ s3://BUCKET/_app/ --exclude "model/manifest.json" --cache-control "public, max-age=31536000, immutable"
aws s3 cp dist/_app/model/manifest.json s3://BUCKET/_app/model/manifest.json
```

The page shell fetches and parses the stylesheet once per visit and reuses it for every page it
shows, so following links costs no stylesheet requests either way.

The model is cached only in secure contexts (https, or localhost): over plain http (e.g. an
S3 website endpoint without CloudFront) every visit downloads it again.

## Tests

```
node web/apitest.mjs                                # the worker's API: JSON/charts, a streamed page, cancel
node web/check.mjs                                  # the wasm model vs PyTorch: int8, mean KL per prompt < 1e-2
node web/check.mjs --f32 models/KLM-1.6-Chat golden-chat   # the port on the f32 weights: logits within 1e-2
```

The two `check.mjs` runs need the PyTorch golden logits, `golden-chat/*.logits.bin`, which are
not in git (the `.json` files next to them are). They come from the official PyTorch code
(needs `uv` and the f32 `model.safetensors`):

```
cd reference && uv run python golden.py ../models/KLM-1.6-Chat ../golden-chat && cd ..
```

`--f32` also needs
`models/KLM-1.6-Chat/model.safetensors` (downloaded above).
