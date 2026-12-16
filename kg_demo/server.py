"""Local web UI for the negation paper. Usage: python server.py   then open http://localhost:8137
Listens on 127.0.0.1 only; nothing leaves this computer."""
import json
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

print("Loading NELL995 and the trained model (about 10 s)...", flush=True)
import engine as E  # noqa: E402
import ask  # noqa: E402
import stories  # noqa: E402

PORT = 8137
HERE = Path(__file__).resolve().parent
PAGES = {"/": HERE / "index.html", "/advanced": HERE / "advanced.html"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def local(self):
        return self.headers.get("Host", "") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")

    def send(self, body, ctype="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.local():
            return self.send({"error": "local requests only"}, code=403)
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in PAGES:
                return self.send(PAGES[u.path].read_bytes(), "text/html; charset=utf-8")
            with E.LOCK:
                if u.path == "/api/entities":
                    return self.send(E.search_entities(q.get("q", [""])[0]))
                if u.path == "/api/relations":
                    return self.send(E.relations_of(int(q["e"][0])))
                if u.path == "/api/examples":
                    return self.send(E.examples())
                if u.path == "/api/random":
                    return self.send(E.random_query())
                if u.path == "/api/find":
                    return self.send(ask.find(q.get("q", [""])[0]))
                if u.path == "/api/options":
                    return self.send(ask.options(int(q["e"][0])))
                if u.path == "/api/facts":
                    return self.send(ask.facts(int(q["e"][0]), q.get("q", [""])[0], q.get("g", [None])[0]))
                if u.path == "/api/stories":
                    return self.send(stories.cards())
                if u.path == "/api/surprise":
                    return self.send(ask.surprise())
                if u.path == "/api/random-testable":
                    return self.send(E.random_testable())
            self.send({"error": "not found"}, code=404)
        except Exception as ex:
            traceback.print_exc()
            self.send({"error": str(ex)}, code=500)

    def do_POST(self):
        if not self.local() or self.headers.get_content_type() != "application/json":
            return self.send({"error": "local JSON requests only"}, code=403)
        try:
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            lam = min(max(float(d.get("lam", 10)), 0.0), 10000.0)
            with E.LOCK:
                if self.path == "/api/nell":
                    return self.send(E.answer_nell(d["pos"], d["neg"], lam, bool(d.get("uq"))))
                if self.path == "/api/parse":
                    return self.send(ask.parse(str(d.get("question", ""))[:500]))
                if self.path == "/api/answer":
                    with ask.view(d.get("changes") or []):
                        result = ask.answer(d["pos"], d["neg"])
                    return self.send(result)
                if self.path == "/api/story":
                    i = int(d["id"])
                    if not 0 <= i < len(stories.ALL):
                        raise ValueError("no such example")
                    return self.send(stories.show(i, list(d.get("nodes") or [])[:8], d.get("q") or {}))
                if self.path == "/api/explain":
                    return self.send(E.explain_nell(d["pos"], d["neg"], lam, min(max(int(d.get("k", 3)), 0), 1000)))
                if self.path == "/api/custom":
                    default = min(max(float(d.get("default", 0.01)), 0.0), 1.0)
                    return self.send(E.answer_custom(d["graph"], d["pos"], d["neg"], lam, d.get("mode", "manual"), default))
            self.send({"error": "not found"}, code=404)
        except ValueError as ex:
            self.send({"error": str(ex)}, code=400)
        except Exception as ex:
            traceback.print_exc()
            self.send({"error": f"{type(ex).__name__}: {ex}"}, code=500)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Ready: http://localhost:{PORT}   (Ctrl+C to stop)", flush=True)
    if "--open" in sys.argv:
        threading.Timer(0.5, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
