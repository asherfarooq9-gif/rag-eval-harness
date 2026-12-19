"""Serve the toy RAG over HTTP to demo the HTTP adapter: ``python server.py --chunk-words 30``.

POST /query with {"question": "..."} -> {"answer": str, "contexts": [str]}.
Binds to 127.0.0.1 unless --host is given; caps the request body. A demo, not production.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from toy_rag import ToyRag

MAX_BODY = 10_000


def make_handler(rag: ToyRag) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if self.path != "/query" or not 0 < length <= MAX_BODY:
                self.send_error(400)
                return
            try:
                question = json.loads(self.rfile.read(length))["question"]
                if not isinstance(question, str):
                    raise TypeError
            except (ValueError, KeyError, TypeError):
                self.send_error(400)
                return
            body = json.dumps(rag.answer(question)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # silence default stderr log
            return

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-words", type=int, default=30)
    ap.add_argument("--host", default="127.0.0.1", help="bind address")
    ap.add_argument("--port", type=int, default=8808)
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    server = HTTPServer((args.host, args.port), make_handler(ToyRag(args.chunk_words)))
    print(f"toy RAG on http://{args.host}:{args.port}/query (chunk_words={args.chunk_words})")
    server.serve_forever()


if __name__ == "__main__":
    main()
