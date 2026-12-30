"""Read-only, loopback-only preview. No directories, unlisted paths or private caches."""
import argparse
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def routes():
    manifest = json.loads((ROOT / "runs/illustrated/report.json").read_text())
    allowed = {path: manifest["inputs"][path] for path in manifest["links"]}
    allowed["reports/index.html"] = manifest["sha256"]
    return {"/" + key: value for key, value in allowed.items()}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/reports/index.html")
            self.end_headers()
            return
        file = (ROOT / path.lstrip("/")).resolve()
        if path not in self.server.allowed or not file.is_relative_to(ROOT) or not file.is_file():
            self.send_error(404)
            return
        data = file.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.server.allowed[path]:
            self.send_error(409)
            return
        mime = {".html":"text/html", ".json":"application/json", ".npz":"application/octet-stream",
                ".parquet":"application/octet-stream"}.get(file.suffix, "text/plain")
        self.send_response(200)
        self.send_header("Content-Type", mime + ("; charset=utf-8" if mime.startswith("text/") else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    with ThreadingHTTPServer(("127.0.0.1", parser.parse_args().port), Handler) as server:
        server.allowed = routes()
        print(f"http://127.0.0.1:{server.server_port}/reports/index.html", flush=True)
        server.serve_forever()


# Legacy GTPase analysis code uses the original list of source titles.
# It does not control the routes of the new server.
if __package__:
    from .tumor_links import TUMOR_INDEX, TUMOR_SOURCES
INDEX = "reports/index.html"
MOUSE_INDEX = "reports/yummer.html"
if __package__:
    # Immutable inventory used by the archived comparison checker only.
    ALLOWED = set(TUMOR_SOURCES) | {INDEX, MOUSE_INDEX, TUMOR_INDEX}
