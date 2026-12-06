# Slop Shadowban

**Slop Shadowban is a web server that answers every request with plausible, machine-written
web content.** A small language model writes each page at the moment it is requested, and
every link on that page leads to another page that does not exist until someone follows it.
It is built as a *tarpit*: a site for unwanted crawlers and scrapers that they can crawl
forever without reaching anything real. The same site also runs entirely inside a web
browser, as a static website with no server at all.

![An article page: navigation bar, breadcrumbs, a machine-written article with links woven into the text, and a "Popular" sidebar](docs/screenshots/page-top.png)

## In brief

- **Every URL works.** Any path on a light topic gets a `200 OK`: article pages for HTML paths, large JSON
  documents for `.json`, charts for image paths. A link's text is the title of the page it
  leads to, and a chart is about the page that its URL names.
- **It stays light.** A path about a heavy topic (violence, sex, drugs, weapons, crime,
  self-harm, death or disease, hate, divisive politics or religion) gets a `302` to a page
  about painting lessons, and the model's own link titles and concepts pass the same check
  before they appear. The judge is the same small model with a trained linear probe, plus a
  word denylist (`src/topic.rs`).
- **Scanners get a polite misunderstanding.** About 140 paths that vulnerability scanners and
  login-guessers try on every site (`/wp-login.php`, `/.env`, `/phpmyadmin/`, `/api/login`…)
  get a page with a fixed, boring title instead (`src/probes.rs`): "How Logging In to
  WordPress Works", "Creating a Calm Home Environment", "Getting to Know phpMyAdmin".
- **It is fast enough to stream.** On an Apple M5 Max with 4 threads, a page starts arriving
  within a millisecond and is complete in about 3–4 seconds. In a browser (one thread,
  WebAssembly) a page with a full article takes about 9 seconds.
- **It is small.** The model is a single 104 MB file, included in the repository. The browser build adds 1.2 MB of
  WebAssembly (352 KB compressed) and a 23 KB stylesheet.
- **It runs anywhere.** The server is one Rust binary aimed at a Raspberry Pi 5. The browser
  version is plain files for any static host, such as Amazon S3 or GitHub Pages.
- **Status:** working. Speed on the Raspberry Pi 5 has not been measured yet.

## Contents

1. [What a visitor sees](#what-a-visitor-sees)
2. [Running the server](#running-the-server)
3. [Running it in a browser](#running-it-in-a-browser)
4. [How it works](#how-it-works)
5. [Performance](#performance)
6. [Project layout](#project-layout)
7. [Responsible use](#responsible-use)
8. [License and credits](#license-and-credits)

## What a visitor sees

A page is a long article in the style of a content site: an introduction, sections with
headings, lists, two charts with captions, a "See also" list, a sidebar of popular pages and
datasets, and a footer with two dozen more links. A typical page has about 100 internal
links, of which about 20 point to JSON documents. Pages, JSON and charts are linked to each
other, so a crawler that follows links never runs out.

| | |
|---|---|
| ![A machine-written page on a narrow phone-sized screen](docs/screenshots/mobile-top.png) | ![A JSON document shown in the browser, with its links in blue](docs/screenshots/json-view.png) |
| A page on a phone-sized screen | A JSON document; every quoted path in it is a link |

Each page links to topics that are related but different: concrete things the article
mentions (places, foods, objects, events). Following links therefore drifts from subject to
subject, the way reading Wikipedia does, rather than circling one topic.

Real outputs from the server, saved as they were sent:

- [`docs/examples/tide-pools.html`](docs/examples/tide-pools.html), a page (23 KB)
- [`docs/examples/tide-pools.json`](docs/examples/tide-pools.json), a JSON document (21 KB)
- [`docs/examples/tide-pools.png`](docs/examples/tide-pools.png) and
  [`.svg`](docs/examples/tide-pools.svg), the chart for that page:

![A line chart titled "Tide Pools" whose series are named after places the page mentions](docs/examples/tide-pools.png)

## Running the server

The server needs Rust (via [rustup](https://rustup.rs)). The packed model
(`models/KLM-1.6-Chat/model.i8b128.safetensors`, 104 MB) is in the repository, so a clone is
ready to run:

```
cargo run --release --bin server -- --listen 127.0.0.1:8080
```

Then open <http://127.0.0.1:8080/>, or any other path on it.

The packed model was made from the original 396 MB weights, which are not in the repository.
To remake it (for example in another format), download them and convert:

```
curl -L -o models/KLM-1.6-Chat/model.safetensors https://huggingface.co/MinimaLabs/KLM-1.6-Chat/resolve/ec8e64be32057673fde9da76a31ec6af79623f9e/model.safetensors
cargo run --release --bin convert models/KLM-1.6-Chat i8b128,lm=f16,emb=f16,ng=i8 models/KLM-1.6-Chat/model.i8b128.safetensors
```

Useful options: `--threads 4` (model threads), `--max-concurrent 4` (pages generated at once;
others wait), `--max-tokens 1024` and `--min-tokens 400` (article length). The server logs
each request with its timings. It uses only the method, the path and the `Host` header of a
request, each reduced to a small set of safe characters, so nothing a client sends can reach
the page markup or the model's prompt as instructions.

## Running it in a browser

The browser version is the same site compiled to WebAssembly. The model runs in a Web Worker
inside the visitor's browser; the host only serves files. Building it needs Node 20 or newer
as well:

```
./web/build.sh
node web/site.mjs
node web/serve.mjs dist 8000 /
```

Then open <http://127.0.0.1:8000/>. The first visit downloads the model (104 MB); later
visits load it from the browser's cache. Following a link does not reload the page, so the
model stays in memory. [`web/README.md`](web/README.md) explains deployment (for example to S3
or under a sub-path) and the browser tests.

## How it works

The model is [KLM-1.6-Chat](https://huggingface.co/MinimaLabs/KLM-1.6-Chat) by MinimaLabs:
a 99-million-parameter chat model with an unusual hybrid design (Gated DeltaNet layers mixed
with attention layers, n-gram memory tables, and attention over earlier layers' outputs
instead of a plain residual stream). No existing inference library runs it, so this project
includes its own implementation in Rust, checked against the official PyTorch code
(logits within 1.6 × 10⁻⁴). The weights are stored as 8-bit integers with 16-bit scales,
which keeps the file at 104 MB with a measured quality loss (KL divergence) of about 0.001.

A page is made in four steps:

1. **The frame is sent at once:** header, navigation and breadcrumbs, so the first byte
   leaves within a millisecond.
2. **The model lists related titles and concepts:** about 12 titles of related articles and
   12 short names of things the article would mention. These become the page's link targets.
3. **The model writes the article** in Markdown. Code turns it into HTML as it streams and
   weaves links into the text; the model never writes markup.
4. **Code adds the rest:** two charts, "See also", the sidebar and the footer.

JSON documents and charts are made by code alone, without the model, in
milliseconds. They are deterministic for a given URL and use the titles and concepts the site
has already written, so they link back into the same site. Charts are drawn with
[plotters](https://crates.io/crates/plotters) and have a blue-noise background texture.
Pages are styled with an unmodified copy of [Bootstrap](https://getbootstrap.com) 5.3.9.

The server and the browser build share all of this code (`src/site.rs`), so they serve the
same site; for the same URL they return byte-identical JSON and charts.

## Performance

Measured on an Apple M5 Max (laptop) unless noted.

| | Server (4 threads) | Browser (1 thread) |
|---|---|---|
| Writing speed | 2–5 ms per token | 4–5 ms per token (Node); slower and more variable in Safari |
| Reading the prompt | 1–2 ms per token | 3–4 ms per token |
| First byte of a page | under 1 ms | under 1 ms after the model has loaded |
| A complete page | about 3–4 s | about 9 s |
| JSON document or chart | under 1 ms (JSON), about 15 ms (PNG chart) | about 1 ms (JSON), about 40 ms (PNG chart) |
| Model load | instant (memory-mapped) | 104 MB download once, then about 0.1 s from cache |

The detailed measurements, including the experiments that did not work, are in
[`RESEARCH_LOG.md`](RESEARCH_LOG.md).

## Project layout

| Path | Contents |
|---|---|
| `src/model.rs`, `src/linear.rs` | The model: forward pass, int8 kernels (ARM NEON and WebAssembly SIMD) |
| `src/slop.rs`, `src/htmlslop.rs` | Prompts, generation, page assembly, Markdown rendering, link weaving |
| `src/jsonslop.rs`, `src/imgslop.rs` | JSON documents, charts and the logo |
| `src/site.rs` | One request to one response; shared by the server and the browser build |
| `src/bin/server.rs` | The HTTP server |
| `src/bin/` (others) | Tools: `check` (against PyTorch), `convert` (model packing), `slopbench`, `walkbench`, `titlebench` (measurement) |
| `web/` | The browser build: WebAssembly bindings, the page shell and worker, the static-site builder |
| `reference/` | The PyTorch reference used to check the Rust implementation |
| `RESEARCH_LOG.md` | Every experiment and measurement, in order |

Run the tests with `cargo test --release` and, for the browser build, `node web/apitest.mjs`.

## Responsible use

Everything this site serves is invented: articles, figures, data and charts are plausible
but not true, and the site does not say so on the page. Serve it only to clients you mean to
waste the time of, and keep it away from search engines and from people, who could mistake
it for real information. The pages are styled as a generic content site on purpose; do not
dress them up as a real organization.

## License and credits

The code in this repository is licensed under the
[GNU Affero General Public License, version 3 or later](LICENSE). If you run a modified
version of the server for others, the license requires you to offer them its source code.

- The model, KLM-1.6-Chat by MinimaLabs, is licensed under Apache 2.0; the packed copy in
  `models/KLM-1.6-Chat/` comes with its license file.
- Bootstrap (`assets/bootstrap/`) is licensed under the MIT License.
- The chart font, DejaVu Sans Condensed (`assets/fonts/`, a subset), is under the DejaVu
  fonts license.
