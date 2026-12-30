"""Exercise the private report server on an ephemeral loopback port."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reporting"))
import serve


class Quiet(serve.Handler):
    def log_message(self, *args):
        pass


def check():
    blocked = [
        "/results/yummer/tumor/fields.tsv", "/results/yummer/tumor/pairs.tsv",
        "/results/yummer_qc/matched.json", "/.git/config", "/data/", "/runs/cache/", "/review/linkage_SECRET.tsv",
        "/../.git/config", "/%2e%2e/.ssh/config", "/reports/", "/results/biology/private/",
    ]
    with serve.ThreadingHTTPServer(("127.0.0.1", 0), Quiet) as server:
        server.allowed = serve.routes()
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def request(route):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=15)
            try:
                connection.request("GET", route)
                response = connection.getresponse()
                if route == "/":
                    return response.status == 302 and response.getheader("Location") == "/reports/index.html"
                if route in blocked:
                    return response.status == 404
                return (response.status == 200
                        and response.getheader("Cache-Control") == "no-store"
                        and sha256(response.read()).hexdigest() == server.allowed[route])
            finally:
                connection.close()

        try:
            routes = ["/", *server.allowed, *blocked]
            with ThreadPoolExecutor(4) as pool:
                for path, ok in zip(routes, pool.map(request, routes), strict=True):
                    if not ok:
                        raise ValueError(f"Wrong response for {path}")
        finally:
            server.shutdown()
            worker.join()
    return {
        "sha256": server.allowed["/reports/index.html"], "status": "verified",
        "bind": "127.0.0.1", "served": len(server.allowed), "blocked": len(blocked), "redirect": True,
    }


if __name__ == "__main__":
    result = json.dumps(check(), indent=2) + "\n"
    if sys.argv[1:] == ["--write"]:
        (ROOT / "runs/illustrated/loopback.json").write_text(result)
    print(result)
