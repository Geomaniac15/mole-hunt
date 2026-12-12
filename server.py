"""MOLE HUNT server. Standard library only (plus `anthropic` for Claude mode).
Run:  python3 server.py   then open http://localhost:8000
"""
import json, os, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from game import EventBus, Game
from brains import call_claude

ROOT = os.path.dirname(os.path.abspath(__file__))
BUS = EventBus()
STATE = {"game": None}
PORT = int(os.environ.get("PORT", 8000))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(ROOT, "static", "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if self.path == "/events":
            return self.stream()
        self._send(404, {"error": "not found"})

    def stream(self):
        """Server-Sent Events: replay everything so far, then push live events."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        i = 0
        try:
            while True:
                with BUS.cond:
                    if i > len(BUS.events):  # bus was reset
                        i = 0
                    while i == len(BUS.events):
                        if not BUS.cond.wait(timeout=15):
                            break
                    batch = BUS.events[i:]
                    i = len(BUS.events)
                if not batch:
                    self.wfile.write(b": ping\n\n")
                for ev in batch:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        if self.path == "/start":
            n = int(self.headers.get("Content-Length") or 0)
            opts = json.loads(self.rfile.read(n) or b"{}")
            if STATE["game"]:
                STATE["game"].stop()
            BUS.reset()
            BUS.emit("reset")
            try:
                g = Game(BUS, mode=opts.get("mode", "mock"), max_rounds=int(opts.get("rounds", 6)),
                         pace=float(opts.get("pace", 1.0)), seed=opts.get("seed"),
                         n_agents=int(opts.get("agents", os.environ.get("MOLE_AGENTS", 5))), port=PORT,
                         text_only=opts.get("text_only") if "text_only" in opts else None, policy=opts.get("policy"))
            except Exception as e:
                return self._send(400, {"error": f"could not start: {e}"})
            STATE["game"] = g
            threading.Thread(target=g.run, daemon=True).start()
            return self._send(200, {"ok": True})
        if self.path == "/llm":
            # Relay for agent processes (Mac ones directly, the UNO Q one through `adb reverse`).
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            try:
                return self._send(200, {"text": call_claude(req["system"], req["user"])})
            except Exception as e:
                print(f"[llm] {req.get('agent')} {req.get('phase')} failed: {e}")
                return self._send(200, {"error": f"{type(e).__name__}: {e}"})
        self._send(404, {"error": "not found"})


if __name__ == "__main__":
    print(f"MOLE HUNT open on http://localhost:{PORT}")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
