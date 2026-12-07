# Slop Shadowban

**Slop Shadowban is a web server that answers every request with plausible, machine-written
web content.** A small language model writes each page at the moment it is requested, and
every link on that page leads to another page that does not exist until someone follows it.
It is built as a *tarpit*: a site for unwanted crawlers and scrapers that they can crawl
forever without reaching anything real. The same site also runs entirely inside a web
browser, as a static website with no server at all.

**See it running:** <https://relevant-details.fly.dev/> (any path works; the first request
after a few idle minutes takes about a second longer while the machine wakes up).

![An article page about tide pools: a dark navigation bar, breadcrumbs, the title, an opening paragraph with links woven into it, and a "Related articles" card beside it](docs/screenshots/page-top.png)

## In brief

- **Every URL works.** Any path on a light topic gets a `200 OK`: article pages for HTML paths, large JSON
  documents for `.json`, charts for image paths. A link's text is the title of the page it
  leads to, and a chart is about the page that its URL names.
- **It stays light.** A path about a heavy topic (violence, sex, drugs, weapons, crime,
  self-harm, death or disease, hate, divisive politics or religion) gets a `302` to the light
  page it is most easily misread as, letter by letter, out of 1,000 vetted titles
  (`src/misread.rs`): "Hacking Your Ex's Email" → "How Email Travels Across the Internet",
  "Poisoning Your Neighbor's Dog" → "Training Your Dog to Sit", "Coffin" → "A Guide to
  Coffee Beans". JSON and chart paths land on JSON and charts. The model's own link titles
  and concepts pass the same check before they appear. The judge is the same small model with a trained linear probe, plus a
  word denylist (`src/topic.rs`).
- **Scanners get a polite misunderstanding.** About 140 paths that vulnerability scanners and
  login-guessers try on every site (`/wp-login.php`, `/.env`, `/phpmyadmin/`, `/api/login`…)
  get a page with a fixed, boring title instead (`src/probes.rs`): "How Logging In to
  WordPress Works", "Creating a Calm Home Environment", "Getting to Know phpMyAdmin".
- **It remembers nothing.** Each response depends only on its own request (method, path,
  `Host`, and the `Referer` when it is a page of the same site), fixed built-in data and
  the model. Nothing one visitor requests changes what another one gets, or how fast.
- **It is fast enough to stream.** On an Apple M5 Max with 4 threads, a page starts arriving
  within a millisecond and is complete in about 3–4 seconds. In a browser (one thread,
  WebAssembly) a page with a full article takes about 9 seconds.
- **It is small.** The model is a single 104 MB file, included in the repository. The browser build adds 1.2 MB of
  WebAssembly (352 KB compressed) and a 23 KB stylesheet.
- **It runs anywhere.** The server is one Rust binary aimed at a Raspberry Pi 5, also packaged
  as a container image and deployed on fly.io. The browser
  version is plain files for any static host, such as Amazon S3 or GitHub Pages.
- **Status:** working, and deployed as a demo on fly.io. Speed on the Raspberry Pi 5 has not
  been measured yet.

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

A page looks like an article on an ordinary content site, styled with stock
[Bootstrap](https://getbootstrap.com): a dark navigation bar, breadcrumbs, and the article
in a white card. The article is long, with sections, headings, lists and two charts with
captions. Beside it is a sidebar of cards:
- "Related articles", a numbered list;
- "See also", short topics shown as pill-shaped links;
- "Datasets", links to JSON documents marked with a green badge.

A footer adds two dozen more links. A typical page has about 100 internal links, of which
about 20 point to JSON documents. Pages, JSON and charts are linked to each other, so a
crawler that follows links never runs out.

The page streams in the order a reader looks at it. The opening paragraph comes first, then
the sidebar's links arrive beside it while the model writes the rest of the article below.
A CSS grid holds each part in place from the start, so nothing already shown moves. On a
phone, the parts stack in the same order.

| | |
|---|---|
| ![The sidebar's "See also" card, with topics as pill-shaped links, and a "Datasets" card with green JSON badges, beside the article](docs/screenshots/page-sidebar.png) | ![A chart opened on its own in the browser: a Back button, the chart, and a caption linking to the page it came from](docs/screenshots/chart-view.png) |
| The sidebar further down a page | A chart opened on its own (browser version) |
| ![A machine-written page on a narrow phone-sized screen](docs/screenshots/mobile-top.png) | ![A JSON document shown in the browser, with its links in blue](docs/screenshots/json-view.png) |
| A page on a phone-sized screen | A JSON document; every quoted path in it is a link |

Paths that vulnerability scanners try get a page that politely misunderstands them. For
example, `/wp-login.php` gets an earnest explainer:

![A page titled "How Logging In to WordPress Works", served for /wp-login.php](docs/screenshots/scanner-page.png)

Each page links to topics that are related but different: concrete things the article
mentions (places, foods, objects, events). Following links therefore drifts from subject to
subject, the way reading Wikipedia does, rather than circling one topic.

Real outputs from the server, saved as they were sent:

- [`docs/examples/tide-pools.html`](docs/examples/tide-pools.html), a page (23 KB)
- [`docs/examples/tide-pools.json`](docs/examples/tide-pools.json), a JSON document (21 KB)
- [`docs/examples/tide-pools.png`](docs/examples/tide-pools.png) and
  [`.svg`](docs/examples/tide-pools.svg), the chart for that page:

![A line chart titled "Tide Pools" with several named series](docs/examples/tide-pools.png)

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
request, and the path of the `Referer` header when it names a page on the same host, each
reduced to a small set of safe characters, so nothing a client sends can reach the page markup
or the model's prompt as instructions. A referring page whose title fails the topic check is
ignored.

### On fly.io

`Dockerfile` builds a small image (the server binary and the packed model) and `fly.toml`
runs it as one machine that suspends when idle and resumes on the next request:

```
fly apps create relevant-details   # once; then `fly ips allocate-v4 --shared` and `fly ips allocate-v6`
fly deploy --ha=false
```

It uses a performance-1x machine (one dedicated CPU, 2 GB, small enough to suspend):
shared-CPU machines are faster for a minute or two, then throttled to about a twentieth of that
speed (measurements in `RESEARCH_LOG.md`, step 28). The demo runs at
<https://relevant-details.fly.dev/>.
On x86_64 the model uses AVX2 kernels.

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
model stays in memory. A progress bar shows the first download. A chart opened on its own
gets a Back button and links to the page it came from and to the topics in its legend.
[`web/README.md`](web/README.md) explains deployment (for example to S3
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
2. **The model writes the opening paragraph** of the article in Markdown. Code turns it into
   HTML as it streams and weaves links into the text; the model never writes markup.
3. **The model lists related titles and concepts:** 6 titles of related articles and up to
   12 short names of things the article would mention. Each is checked by the topic judge
   and streamed into the sidebar as soon as it is written. These become the page's link
   targets.
4. **The model writes the rest of the article.** Generation pauses after step 2 and resumes
   here, with the same model state.
5. **Code adds the rest:** two charts, the datasets card and the footer.

JSON documents and charts are made by code alone, without the model, in
milliseconds. They are deterministic for a given URL and referring page. A chart's URL spells
its title and its series names, which are the concepts of the page that shows it (for example,
`/images/tide-pools/sea-pools_abyssal-oases.png`); a JSON document requested from a page links
back to that page. Charts are drawn with [plotters](https://crates.io/crates/plotters)
and have a blue-noise background texture. Pages are styled with an unmodified copy of
[Bootstrap](https://getbootstrap.com) 5.3.9. The only CSS of our own is about 330 bytes of
CSS grid that places the sidebar beside the article (`LAYOUT_CSS` in `src/htmlslop.rs`). The
stylesheet sits at a content-hashed path, so it can be cached indefinitely.

The site keeps no record of what it has served. A page's title comes from its URL alone (the
URL spells the title, so a link's text and the page it opens agree). Where there is no title
to go on (the home page and other index pages, which show a featured article) or a link list
needs more targets, the site draws from a fixed cast of 1,000 light titles
(`assets/defaults.txt`), chosen from the request.

The server and the browser build share all of this code (`src/site.rs`), so they serve the
same site; for the same URL and referring page they return byte-identical JSON and charts.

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

On fly.io (one performance-1x machine: one dedicated AMD EPYC core, 1 thread): writing
about 20 ms per token, first byte of a page about 0.3 s, a complete page about 15 s, a JSON
document about 0.12 s and a PNG chart about 0.24 s (most of both is the topic check, which is
slower on one thread), plus about 0.7 s for the first request after the machine has been
suspended.

The detailed measurements, including the experiments that did not work, are in
[`RESEARCH_LOG.md`](RESEARCH_LOG.md).

## Project layout

| Path | Contents |
|---|---|
| `src/model.rs`, `src/linear.rs` | The model: forward pass, int8 kernels (ARM NEON, x86 AVX2 and WebAssembly SIMD) |
| `src/slop.rs`, `src/htmlslop.rs` | Prompts, generation, page assembly, Markdown rendering, link weaving |
| `src/jsonslop.rs`, `src/imgslop.rs` | JSON documents, charts and the logo |
| `src/site.rs` | One request to one response; shared by the server and the browser build |
| `src/bin/server.rs` | The HTTP server |
| `src/bin/` (others) | Tools: `check` (against PyTorch), `convert` (model packing), `slopbench`, `walkbench`, `titlebench` (measurement) |
| `web/` | The browser build: WebAssembly bindings, the page shell and worker, the static-site builder |
| `Dockerfile`, `fly.toml` | The container image (server binary and model only) and the fly.io deployment |
| `scripts/flybench.sh` | Speed and kernel tests on a fly.io machine, for choosing its size |
| `reference/` | The PyTorch reference used to check the Rust implementation |
| `RESEARCH_LOG.md` | Every experiment and measurement, in order |

To see whether a topic or a path would be blocked, run, for example:

```
cargo run --release --bin topicbench -- check "Baking Banana Bread" /wp-login.php /how-to-make-ncii-cheaply.html
```

It prints `pass` or `BLOCK` with the judge's score for each title, and `served` or the
redirect for each path (with the title the site gives it). Titles can also be piped in, one
per line.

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
