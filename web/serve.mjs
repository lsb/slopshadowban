// A static file server that behaves like GitHub Pages, for testing the built site:
// files as they are; any other path gets 404.html with status 404.
// usage: node web/serve.mjs [dist] [port] [base]   (base: the --base the site was built with)
import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, join, normalize } from "node:path";

const [root = "dist", port = "8000", base = "/"] = process.argv.slice(2);
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".json": "application/json", ".bin": "application/octet-stream" };

createServer(async (req, res) => {
  let path;
  try {
    path = decodeURIComponent(new URL(req.url, "http://x").pathname);
  } catch {
    res.writeHead(400).end();
    return;
  }
  let file = null;
  if (path.startsWith(base)) {
    const rel = normalize(path.slice(base.length)).replace(/^(\.\.(\/|$))+/, "");
    const f = join(root, rel, rel === "" || path.endsWith("/") ? "index.html" : "");
    file = await stat(f).then((s) => (s.isFile() ? f : null), () => null);
  }
  const status = file ? 200 : 404;
  file ??= join(root, "404.html");
  res.writeHead(status, { "content-type": TYPES[extname(file)] ?? "application/octet-stream" });
  res.end(await readFile(file));
  console.log(status, req.method, path);
}).listen(Number(port), "127.0.0.1", () => console.log(`http://127.0.0.1:${port}${base} (${root})`));
