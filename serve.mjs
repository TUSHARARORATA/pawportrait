// Tiny static server for local testing: node serve.mjs  ->  http://127.0.0.1:8746
import http from "node:http"; import fs from "node:fs"; import path from "node:path";
const root = path.resolve("web"), types = {".html":"text/html",".js":"text/javascript",".css":"text/css",".json":"application/json",".jpg":"image/jpeg",".png":"image/png"};
http.createServer((req, res) => {
  const p = path.join(root, decodeURIComponent(new URL(req.url, "http://x").pathname).replace(/\/$/, "/index.html"));
  if (!p.startsWith(root) || !fs.existsSync(p)) { res.writeHead(404); return res.end("not found"); }
  res.writeHead(200, {"content-type": types[path.extname(p)] || "application/octet-stream"}); fs.createReadStream(p).pipe(res);
}).listen(8746, "127.0.0.1", () => console.log("http://127.0.0.1:8746"));
