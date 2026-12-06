// The browser site's main thread: one page load, then every URL of the site is answered by the
// worker (web/static/worker.js) and shown in a full-window iframe, the way the server would
// answer it: pages stream in as the model writes them (document.write into the iframe, so the
// browser parses the same HTML the server sends); JSON is shown as text with its links blue;
// images are the procedural charts. Links are intercepted (no reload: the model stays in
// memory) and the address bar follows with pushState; reloads and deep links come back here
// through 404.html (a copy of index.html).

const BASE = new URL("../../", import.meta.url).pathname; // the site root ("/" or "/repo/"); this file is BASE/_app/<version>/
const HOST = location.host;
const frame = document.getElementById("page");
const status = document.getElementById("status");
// The pages' stylesheet (stock Bootstrap; web/site.mjs puts its URL in index.html). Fetched and
// parsed once per visit, then adopted by every page shown in the iframe (adoptedStyleSheets):
// a <link> in each new document had the browser fetch (or revalidate) and parse 232 KB of CSS
// on every click, and show the page unstyled meanwhile.
const STYLESHEET = document.querySelector('link[rel="stylesheet"]').href;
const css = fetch(STYLESHEET).then((r) => r.text());
let sheet = null; // [iframe window, its CSSStyleSheet]
function adoptStyle(doc) {
  const win = frame.contentWindow;
  if (sheet?.[0] !== win) {
    const s = new win.CSSStyleSheet();
    s.replaceSync(cssText);
    sheet = [win, s];
  }
  doc.adoptedStyleSheets = [sheet[1]];
}
let cssText = "";
const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });

let nextId = 1;
let current = 0; // id of the request the iframe shows
let failed = false; // loading the model failed: keep the error on screen
let shown = null; // the site path the iframe shows: the referer of its images and links
// Blob URLs of the images in the document shown (revoked when another is shown). Images are
// not kept across pages: like the server, the worker answers each request on its own.
let blobs = [];
const pending = new Map(); // id -> handler for the worker's messages about it
// Paths the server answers with a procedural image (slop::Kind::of).
const IMAGE = /\.(png|jpe?g|gif|webp|bmp|svg|ico)$/i;

// Site path ("/learn/x.html") <-> URL path under BASE.
const toUrl = (path) => BASE + path.slice(1);
function toPath(urlPath) {
  return urlPath.startsWith(BASE) ? "/" + urlPath.slice(BASE.length) : urlPath;
}

/** Show `text` in the status box (hidden when empty), with a progress bar when `done` (0..1). */
function say(text, done) {
  status.replaceChildren(text);
  if (done !== undefined) {
    const pct = Math.round(done * 100);
    const bar = document.createElement("div");
    bar.className = "progress mt-2";
    bar.setAttribute("role", "progressbar");
    bar.setAttribute("aria-valuenow", pct);
    bar.setAttribute("aria-valuemin", 0);
    bar.setAttribute("aria-valuemax", 100);
    bar.innerHTML = `<div class="progress-bar progress-bar-striped progress-bar-animated" style="width:${pct}%"></div>`;
    status.append(bar);
  }
  status.hidden = !text;
}

worker.onerror = (e) => {
  failed = true;
  say(`Error starting the worker: ${e.message ?? "see the console"}`);
};
worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    if (!failed) say(`Downloading the language model: ${(data.loaded / 1e6).toFixed(0)} of ${(data.total / 1e6).toFixed(0)} MB (once; it is cached for next time)`, data.loaded / data.total);
  } else if (data.type === "ready") {
    css.then((t) => {
      cssText = t;
      say("");
      console.log(`model ready in ${(data.ms / 1000).toFixed(1)} s`);
      // Opened from a page of this site (a link opened in a new tab): that page is the referer.
      const from = document.referrer && new URL(document.referrer);
      show(toPath(location.pathname), from?.origin === location.origin ? toPath(from.pathname) : undefined);
    }, (e) => say(`Could not load the stylesheet: ${e.message}`));
  } else if (data.type === "error" && !pending.has(data.id)) {
    failed = true;
    say(`Could not load the site: ${data.message}. Reload to try again.`);
  } else {
    pending.get(data.id)?.(data);
  }
};

/**
 * Ask the worker for `path`; `on` gets its messages (body | start, chunk…, done | error).
 * `nav`: what the iframe will show (stops a page still being written); `image`: only a
 * procedural image will do (never starts the model). `referer`: the site path of the page this
 * request comes from (what a browser would send the server as its Referer), if any.
 */
function request(path, on, { nav = false, image = false, referer } = {}) {
  const id = nextId++;
  pending.set(id, (m) => {
    if (m.type === "body" || m.type === "done" || m.type === "error" || m.type === "redirect") pending.delete(id);
    on(m);
  });
  worker.postMessage({ type: "get", id, path, host: HOST, referer, seed: Date.now() * 1000 + (id % 1000), nav, image });
  return id;
}

/** A blob URL for a procedural image (a chart) on the page shown, requested from that page. */
function image(path) {
  const mine = blobs; // the document this image is for
  return new Promise((resolve, reject) => {
    request(path, (m) => {
      if (m.type === "body") {
        const u = URL.createObjectURL(new Blob([m.bytes], { type: m.contentType }));
        if (mine === blobs) mine.push(u);
        else URL.revokeObjectURL(u); // another page is shown by now
        resolve(u);
      } else if (m.type === "error") reject(new Error(m.message));
      else if (m.type === "redirect") reject(new Error(`${path}: redirected (topic)`));
    }, { image: true, referer: shown });
  });
}

/**
 * The start of a page showing a text body (JSON, other text kinds) in the pages' style; the
 * caller writes the (escaped) text and "</pre>". The pre-wrap style keeps the text's own lines.
 */
const textPage = (path) =>
  `<!doctype html><title>${esc(path)}</title><body class="bg-body-tertiary">` +
  `<main class="container-xl py-4"><h1 class="h6 font-monospace text-body-secondary text-break mb-3">${esc(path)}</h1>` +
  `<pre class="bg-body border rounded-3 shadow-sm p-4 text-break" style="white-space:pre-wrap">`;

/** The image view: `info` from the worker (title, caption, page, names) for charts. */
function imagePage(path, info) {
  const back = info?.page ?? "/";
  let html = `<!doctype html><title>${esc(info ? `Chart: ${info.title}` : path)}</title><body class="bg-body-tertiary">` +
    `<nav class="navbar bg-dark shadow-sm" data-bs-theme="dark"><div class="container-xl gap-3 flex-nowrap">` +
    `<a class="btn btn-sm btn-outline-light text-nowrap" href="${back}" title="Back to the previous page" data-back>&larr; Back</a>` +
    `<span class="navbar-text font-monospace small text-truncate">${esc(path)}</span></div></nav>` +
    `<main class="container-xl py-4"><figure class="figure d-block text-center mb-4">` +
    `<img alt="${esc(info ? `Chart: ${info.title}` : path)}" class="figure-img img-fluid rounded border shadow-sm bg-body">`;
  if (info) {
    html += `<figcaption class="figure-caption">${esc(info.caption)} From <a href="${info.page}"${tip(info.page, esc(info.title))}>${esc(info.title)}</a>.</figcaption>`;
  }
  html += `</figure>`;
  if (info?.names.length) {
    html += `<section class="card shadow-sm col-lg-8 mx-auto"><h2 class="card-header h6 text-uppercase py-3">In this chart</h2>` +
      `<div class="card-body"><ul class="list-inline mb-0">` +
      info.names.map((n) => `<li class="list-inline-item mb-2"><a class="btn btn-sm btn-outline-primary rounded-pill" href="${n.url}"${tip(n.url, esc(n.name))}>${esc(n.name)}</a></li>`).join("") +
      `</ul></div></section>`;
  }
  return html + `</main>`;
}

/**
 * A link's tooltip attribute, like `htmlslop::tip` on the server's pages: the kind of page the
 * link leads to and its title (`label`, already escaped).
 */
function tip(url, label) {
  if (url === "/") return ` title="Home page"`;
  const kind = url.endsWith("/") ? "Section" : url.endsWith(".json") ? "Dataset (JSON)"
    : /\.(png|svg)$/.test(url) ? "Chart" : "Article";
  return ` title="${kind}: ${label}"`;
}

const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

/** Follow a link to `path` (+ `hash`): a new history entry, unless it is the page shown. */
function navigate(path, hash) {
  const url = toUrl(path) + hash;
  // `depth`: how many of our pages lie before this one in the history (Back on the image view).
  const depth = history.state?.depth ?? 0;
  if (toPath(location.pathname) === path) history.replaceState({ depth }, "", url);
  else history.pushState({ depth: depth + 1 }, "", url);
  show(path, shown ?? undefined);
}

/** Show the response for `path`, requested from the page at `referer` (a site path) if any. */
function show(path, referer) {
  const doc = frame.contentDocument;
  doc.open();
  adoptStyle(doc);
  watch(doc);
  for (const u of blobs) URL.revokeObjectURL(u);
  blobs = [];
  shown = path;
  let kind = null;
  let head = null; // an HTML page's text before "</head>", while incomplete
  current = request(path, (m) => {
    if (m.type === "done") console.log(path, m.stats); // also for superseded pages: "stopped": true
    if (m.id !== current) return; // superseded by a newer navigation
    if (m.type === "redirect") {
      // The path's topic fails the topic gate (the server answers 302): show the light page
      // instead, replacing this history entry so the requested URL is neither in the address
      // bar nor in the history.
      doc.close();
      history.replaceState(history.state, "", toUrl(m.location));
      show(m.location, referer);
    } else if (m.type === "body") {
      kind = m.contentType;
      if (kind.startsWith("application/json")) {
        const text = new TextDecoder().decode(m.bytes);
        // The document's own text; quoted site paths become links.
        const linked = esc(text).replace(/&quot;(\/[A-Za-z0-9\/_.-]*)&quot;/g, (_, p) => `&quot;<a href="${p}"${tip(p, p)}>${p}</a>&quot;`);
        doc.write(`${textPage(path)}${linked}</pre>`);
      } else {
        // An image on its own: a bar with Back, the chart, what it's from, and its legend
        // entries as links (they are the page's concepts: pages of their own).
        doc.write(imagePage(path, m.info));
        const u = URL.createObjectURL(new Blob([m.bytes], { type: kind }));
        blobs.push(u);
        doc.querySelector("img").src = u;
      }
      document.title = doc.title || path;
      doc.close();
    } else if (m.type === "start") {
      kind = m.contentType;
      if (kind.startsWith("text/html")) head = "";
      else doc.write(textPage(path));
    } else if (m.type === "chunk") {
      let text = m.text;
      if (head !== null) {
        // The page's <head> is held back until complete and written without its stylesheet
        // <link> (the document already has the stylesheet, adopted).
        head += text;
        const end = head.indexOf("</head>");
        if (end < 0) return;
        text = head.slice(0, end).replace(/<link rel="stylesheet"[^>]*>\n?/g, "") + head.slice(end);
        head = null;
      }
      doc.write(kind.startsWith("text/html") ? text : esc(text));
      if (doc.title && document.title !== doc.title) document.title = doc.title;
    } else if (m.type === "done") {
      if (head) doc.write(head);
      doc.close();
    } else if (m.type === "error") {
      if (head) doc.write(head);
      doc.write(`<pre>${esc(m.message)}</pre>`);
      doc.close();
    }
  }, { nav: true, referer });
}

/**
 * Hook a freshly opened iframe document: follow links in place, give images their charts.
 * (document.open clears the document's listeners: once per page.)
 */
function watch(doc) {
  doc.addEventListener("click", (e) => {
    const a = e.target.closest?.("a[href]");
    if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    if (a.target && a.target !== "_self") return;
    if (a.hasAttribute("data-back") && history.state?.depth > 0) {
      // Back within the site; arrived here directly (no page of ours before): the link's page.
      e.preventDefault();
      history.back();
      return;
    }
    const url = new URL(a.getAttribute("href"), location.href);
    if (url.origin !== location.origin || (url.pathname === location.pathname && url.hash)) return;
    e.preventDefault();
    navigate(toPath(url.pathname), url.hash);
  });
  new MutationObserver((records) => {
    for (const r of records) {
      for (const n of r.addedNodes) {
        if (n.nodeType !== 1) continue;
        for (const el of [n, ...n.querySelectorAll("a[href], img[src]")]) fix(el);
      }
    }
  }).observe(doc, { childList: true, subtree: true });
}

function fix(el) {
  if (el.tagName === "A") {
    // Site links are root-relative ("/x.html"); under a sub-path site they need BASE, so that
    // open-in-new-tab and copy-link give working URLs.
    const h = el.getAttribute("href");
    if (BASE !== "/" && h?.startsWith("/") && !h.startsWith(BASE)) el.setAttribute("href", toUrl(h));
  } else if (el.tagName === "IMG") {
    const src = el.getAttribute("src");
    if (src?.startsWith("/")) {
      el.removeAttribute("src"); // the static host has no such file
      if (IMAGE.test(src)) image(src).then((u) => (el.src = u), () => {});
    }
  }
}

addEventListener("popstate", () => show(toPath(location.pathname)));
say("Loading…");
worker.postMessage({ type: "load" });
