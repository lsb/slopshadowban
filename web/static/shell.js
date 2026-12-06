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
let viewerUrl = null; // blob URL of the image shown on its own (revoked on the next view)
const pending = new Map(); // id -> handler for the worker's messages about it
const images = new Map(); // site path -> Promise<blob URL>, at most MAX_IMAGES (oldest revoked)
const MAX_IMAGES = 200;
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
      show(toPath(location.pathname));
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
 * procedural image will do (never starts the model).
 */
function request(path, on, { nav = false, image = false } = {}) {
  const id = nextId++;
  pending.set(id, (m) => {
    if (m.type === "body" || m.type === "done" || m.type === "error") pending.delete(id);
    on(m);
  });
  worker.postMessage({ type: "get", id, path, host: HOST, seed: Date.now() * 1000 + (id % 1000), nav, image });
  return id;
}

/** A blob URL for a procedural image (a chart), made once per path. */
function image(path) {
  if (!images.has(path)) {
    const p = new Promise((resolve, reject) => {
      request(path, (m) => {
        if (m.type === "body") resolve(URL.createObjectURL(new Blob([m.bytes], { type: m.contentType })));
        else if (m.type === "error") reject(new Error(m.message));
      }, { image: true });
    });
    p.catch(() => images.delete(path)); // not cached: the next page may try again
    images.set(path, p);
    if (images.size > MAX_IMAGES) {
      const [oldest, q] = images.entries().next().value;
      images.delete(oldest);
      q.then((u) => URL.revokeObjectURL(u), () => {});
    }
  }
  return images.get(path);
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
    `<a class="btn btn-sm btn-outline-light text-nowrap" href="${back}" data-back>&larr; Back</a>` +
    `<span class="navbar-text font-monospace small text-truncate">${esc(path)}</span></div></nav>` +
    `<main class="container-xl py-4"><figure class="figure d-block text-center mb-4">` +
    `<img alt="${esc(info ? `Chart: ${info.title}` : path)}" class="figure-img img-fluid rounded border shadow-sm bg-body">`;
  if (info) {
    html += `<figcaption class="figure-caption">${esc(info.caption)} From <a href="${info.page}">${esc(info.title)}</a>.</figcaption>`;
  }
  html += `</figure>`;
  if (info?.names.length) {
    html += `<section class="card shadow-sm col-lg-8 mx-auto"><h2 class="card-header h6 text-uppercase py-3">In this chart</h2>` +
      `<div class="card-body"><ul class="list-inline mb-0">` +
      info.names.map((n) => `<li class="list-inline-item mb-2"><a class="btn btn-sm btn-outline-primary rounded-pill" href="${n.url}">${esc(n.name)}</a></li>`).join("") +
      `</ul></div></section>`;
  }
  return html + `</main>`;
}

const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

/** Follow a link to `path` (+ `hash`): a new history entry, unless it is the page shown. */
function navigate(path, hash) {
  const url = toUrl(path) + hash;
  // `depth`: how many of our pages lie before this one in the history (Back on the image view).
  const depth = history.state?.depth ?? 0;
  if (toPath(location.pathname) === path) history.replaceState({ depth }, "", url);
  else history.pushState({ depth: depth + 1 }, "", url);
  show(path);
}

function show(path) {
  const doc = frame.contentDocument;
  doc.open();
  adoptStyle(doc);
  watch(doc);
  if (viewerUrl) URL.revokeObjectURL(viewerUrl);
  viewerUrl = null;
  let kind = null;
  let head = null; // an HTML page's text before "</head>", while incomplete
  current = request(path, (m) => {
    if (m.type === "done") console.log(path, m.stats); // also for superseded pages: "stopped": true
    if (m.id !== current) return; // superseded by a newer navigation
    if (m.type === "body") {
      kind = m.contentType;
      if (kind.startsWith("application/json")) {
        const text = new TextDecoder().decode(m.bytes);
        // The document's own text; quoted site paths become links.
        const linked = esc(text).replace(/&quot;(\/[A-Za-z0-9\/_.-]*)&quot;/g, (_, p) => `&quot;<a href="${p}">${p}</a>&quot;`);
        doc.write(`${textPage(path)}${linked}</pre>`);
      } else {
        // An image on its own: a bar with Back, the chart, what it's from, and its legend
        // entries as links (they are the page's concepts: pages of their own).
        doc.write(imagePage(path, m.info));
        viewerUrl = URL.createObjectURL(new Blob([m.bytes], { type: kind }));
        doc.querySelector("img").src = viewerUrl;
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
  }, { nav: true });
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
  const wide = matchMedia("(min-width: 992px)").matches; // Bootstrap's lg: the sidebar floats right
  let slot = null;
  new MutationObserver((records) => {
    for (const r of records) {
      for (const n of r.addedNodes) {
        if (n.nodeType !== 1) continue;
        if (wide && n.tagName === "H1" && n.parentElement?.tagName === "ARTICLE") slot = sidebarSlot(n);
        if (slot && n.tagName === "ASIDE" && n !== slot) {
          // The sidebar comes after the article's opening in the HTML (the opening is written
          // first); on wide screens it takes the slot at the top. The parser keeps adding the
          // sidebar's links to it there, and the rest of the article after the opening.
          slot.replaceWith(n);
          slot = null;
        }
        for (const el of [n, ...n.querySelectorAll("a[href], img[src]")]) fix(el);
      }
    }
  }).observe(doc, { childList: true, subtree: true });
}

/**
 * A sidebar-shaped placeholder floated right just below the title (wide screens): the opening
 * paragraph is written beside it from its first line, so nothing re-wraps when the real
 * sidebar, written after the opening, replaces it.
 */
function sidebarSlot(h1) {
  const slot = h1.ownerDocument.createElement("aside");
  slot.className = "float-lg-end col-lg-4 ms-lg-4 mb-4";
  slot.setAttribute("aria-hidden", "true");
  slot.innerHTML = `<section class="card shadow-sm mb-4"><h2 class="card-header h6 text-uppercase py-3">Related articles</h2>` +
    `<ul class="list-group list-group-flush placeholder-glow">` +
    [9, 7, 10, 8, 6, 9].map((w) => `<li class="list-group-item"><span class="placeholder col-${w}"></span></li>`).join("") +
    `</ul></section>`;
  h1.after(slot);
  return slot;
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
