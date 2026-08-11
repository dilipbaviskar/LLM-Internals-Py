from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from urllib.parse import urlparse

from src.routes.simple_chat import handle_simple_chat
from src.routes.bpe_tokenize import handle_bpe_tokenize
from src.routes.neural_net import handle_neural_net
from src.routes.train_embed import handle_train_embed
from src.routes.train_transformer import handle_train_transformer
from src.server.sse import SSEEmitter

HOST = "127.0.0.1"
PORT = 8000

STATIC_ASSETS = {
    "/": "index.html",
    "/index.html": "index.html",
    "/styles.css": "styles.css",
    "/app.js": "app.js",
}

STATIC_MIME_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "styles.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
}


def _json_error(message: str, status: int = 400) -> bytes:
    payload = json.dumps({"error": message}).encode()
    return payload


class LLMDemoHandler(BaseHTTPRequestHandler):
    routes = {
        "/simple-chat": handle_simple_chat,
        "/bpe-tokenize": handle_bpe_tokenize,
        "/neural-net": handle_neural_net,
        "/train-embed": handle_train_embed,
        "/train-transformer": handle_train_transformer,
    }

    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        handler = self.routes.get(path)

        if handler is None:
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(_json_error(f"No implementation found for {path}"))
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(_json_error("Invalid JSON body"))
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        try:
            iterator = handler(body)
            emitter = SSEEmitter(self.wfile)
            for event in iterator:
                emitter.emit(event["data"], event["event"], event.get("delay", 0))
        except Exception as exc:
            try:
                emitter = SSEEmitter(self.wfile)
                emitter.emit({"error": str(exc)}, "error")
            except Exception:
                pass

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            accept = self.headers.get("Accept", "")
            if "text/html" in accept.lower() or "*/*" in accept.lower():
                asset_path = STATIC_ASSETS[path]
                with open(asset_path, "rb") as file:
                    content = file.read()
                self.send_response(200)
                self.send_header("Content-Type", STATIC_MIME_TYPES.get(asset_path, "text/html; charset=utf-8"))
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                payload = {
                    "name": "llm-internals-python",
                    "status": "ok",
                    "routes": sorted(self.routes.keys()),
                }
                response = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)
            return

        if path in STATIC_ASSETS and path != "/":
            asset_name = STATIC_ASSETS[path]
            try:
                with open(asset_name, "rb") as file:
                    content = file.read()
            except FileNotFoundError:
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(_json_error("Not found"))
                return

            self.send_response(200)
            self.send_header("Content-Type", STATIC_MIME_TYPES.get(asset_name, "application/octet-stream"))
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(_json_error("Not found"))


if __name__ == "__main__":
    os.makedirs(".data", exist_ok=True)
    server = ThreadingHTTPServer((HOST, PORT), LLMDemoHandler)
    print(f"Serving llm-internals-python on http://{HOST}:{PORT}")
    server.serve_forever()
