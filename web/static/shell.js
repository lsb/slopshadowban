// The browser site's main thread: one page load, then every URL of the site is answered by the
// worker (web/static/worker.js) and shown in a full-window iframe, the way the server would
// answer it: pages stream in as the model writes them (document.write into the iframe, so the
// browser parses the same HTML the server sends); JSON is shown as text with its links blue;
// images are the procedural charts. Links are intercepted (no reload: the model stays in
// memory) and the address bar follows with pushState; reloads and deep links come back here
// through 404.html (a copy of index.html).

const BASE = new URL("../", import.meta.url).pathname; // the site root, e.g. "/" or "/repo/"
const HOST = location.host;
const frame = document.getElementById("page");
const status = document.getElementById("status");
const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });

let nextId = 1;
let current = 0; // id of the request the iframe shows
const pending = new Map(); // id -> handler for the worker's messages about it
const images = new Map(); // site path -> Promise<blob URL>

// Site path ("/learn/x.html") <-> URL path under BASE.
const toUrl = (path) => BASE + path.slice(1);
function toPath(urlPath) {
  return urlPath.startsWith(BASE) ? "/" + urlPath.slice(BASE.length) : urlPath;
}

function say(text) {
  status.textContent = text;
  status.hidden = !text;
}

worker.onerror = (e) => say(`Error starting the worker: ${e.message ?? "see the console"}`);
worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    say(`Downloading the language model: ${(data.loaded / 2 ** 20).toFixed(0)} of ${(data.total / 2 ** 20).toFixed(0)} MB (once; it is cached for next time)`);
  } else if (data.type === "ready") {
    say("");
    console.log(`model ready in ${(data.ms / 1000).toFixed(1)} s`);
    show(toPath(location.pathname));
  } else if (data.type === "error" && !pending.has(data.id)) {
    say(`Error: ${data.message}`);
  } else {
    pending.get(data.id)?.(data);
  }
};

/** Ask the worker for `path`; `on` gets its messages (body | start, chunk…, done | error). */
function request(path, on) {
  const id = nextId++;
  pending.set(id, (m) => {
    if (m.type === "body" || m.type === "done" || m.type === "error") pending.delete(id);
    on(m);
  });
  worker.postMessage({ type: "get", id, path, host: HOST, seed: Date.now() * 1000 + (id % 1000) });
  return id;
}

/** A blob URL for a procedural image (charts, icons), made once per path. */
function image(path) {
  if (!images.has(path)) {
    images.set(path, new Promise((resolve, reject) => {
      request(path, (m) => {
        if (m.type === "body") resolve(URL.createObjectURL(new Blob([m.bytes], { type: m.contentType })));
        else if (m.type === "error") reject(new Error(m.message));
      });
    }));
  }
  return images.get(path);
}

const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** Show `path` in the iframe; `push`: a new history entry (a followed link). */
function navigate(path, push) {
  if (push) history.pushState(null, "", toUrl(path));
  show(path);
}

function show(path) {
  const doc = frame.contentDocument;
  doc.open();
  watch(doc);
  let kind = null;
  current = request(path, (m) => {
    if (m.type === "done") console.log(path, m.stats); // also for superseded pages: "stopped": true
    if (m.id !== current) return; // superseded by a newer navigation
    if (m.type === "body") {
      kind = m.contentType;
      if (kind.startsWith("application/json")) {
        const text = new TextDecoder().decode(m.bytes);
        // The document's own text; quoted site paths become links.
        const linked = esc(text).replace(/"(\/[A-Za-z0-9\/_.-]*)"/g, (_, p) => `"<a href="${p}">${p}</a>"`);
        doc.write(`<!doctype html><title>${esc(path)}</title><pre style="white-space:pre-wrap;word-break:break-word">${linked}</pre>`);
        document.title = path;
      } else {
        // An image: the chart (or the logo) on its own, as a browser shows an image URL.
        doc.write(`<!doctype html><title>${esc(path)}</title><body style="margin:0;display:grid;place-items:center;min-height:100vh;background:#222"><img alt="${esc(path)}">`);
        doc.querySelector("img").src = URL.createObjectURL(new Blob([m.bytes], { type: kind }));
        document.title = path;
      }
      doc.close();
    } else if (m.type === "start") {
      kind = m.contentType;
      if (!kind.startsWith("text/html")) doc.write(`<!doctype html><title>${esc(path)}</title><pre style="white-space:pre-wrap">`);
    } else if (m.type === "chunk") {
      doc.write(kind.startsWith("text/html") ? m.text : esc(m.text));
      if (doc.title && document.title !== doc.title) document.title = doc.title;
    } else if (m.type === "done") {
      doc.close();
    } else if (m.type === "error") {
      doc.write(`<pre>${esc(m.message)}</pre>`);
      doc.close();
    }
  });
}

/**
 * Hook a freshly opened iframe document: follow links in place, give images their charts.
 * (document.open clears the document's listeners: once per page.)
 */
function watch(doc) {
  doc.addEventListener("click", (e) => {
    const a = e.target.closest?.("a[href]");
    if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const url = new URL(a.getAttribute("href"), location.href);
    if (url.origin !== location.origin || (url.pathname === location.pathname && url.hash)) return;
    e.preventDefault();
    navigate(toPath(url.pathname), true);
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
      image(src).then((u) => (el.src = u), () => {});
    }
  }
}

addEventListener("popstate", () => show(toPath(location.pathname)));
say("Loading…");
worker.postMessage({ type: "load" });
