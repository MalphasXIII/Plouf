# A `plouf serve` that holds its port's lock as the launcher does, starts for 0.3 s, then serves
# until SIGTERM (BackgroundTests): run by the app, or by a test as a terminal would.
import fcntl
import json
import os
import runpy
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def argument(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


port = int(argument("--port"))
host = argument("--host", "127.0.0.1")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = {"data": [{"id": argument("--model"), "context_length": 4096}]}
        if self.path == "/status":
            body = {"requests": {"completed": 7}, "active_requests": []}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


runpy.run_path(str(Path(__file__).with_name("app_bound.py")))["end_with_app"]()
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))

runtime = root / "build/runtime"
runtime.mkdir(parents=True, exist_ok=True)
lock = (runtime / f"serve-{port}.lock").open("a+")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
lock.truncate(0)
owner = {"pid": os.getpid(), "model": argument("--model"), "port": port, "host": host}
lock.write(json.dumps(owner))
lock.flush()
record = runtime / f"serve-{port}.json"
record.write_text(json.dumps({"pid": os.getpid(), "phase": "loading"}))
time.sleep(0.3)
server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
record.write_text(json.dumps({"pid": os.getpid(), "phase": "ready"}))
server.serve_forever()
