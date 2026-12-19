import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rag_eval.adapters import AdapterError, CallableAdapter, HttpAdapter, load_callable


def test_callable_adapter_normalises_dict_and_dict_contexts():
    ad = CallableAdapter(lambda q: {"answer": q.upper(), "contexts": [{"text": "c1"}, "c2"]})
    r = ad.query("hi")
    assert r.answer == "HI" and r.contexts == ["c1", "c2"]


def test_callable_adapter_wraps_exceptions_and_bad_shapes():
    def boom(q):
        raise RuntimeError("down")

    with pytest.raises(AdapterError, match="down"):
        CallableAdapter(boom).query("x")
    with pytest.raises(AdapterError, match="expected dict"):
        CallableAdapter(lambda q: "text").query("x")
    with pytest.raises(AdapterError, match="validation"):
        CallableAdapter(lambda q: {"contexts": []}).query("x")


def test_load_callable_validates_spec():
    with pytest.raises(ValueError, match="callable spec"):
        load_callable("os; rm -rf /")
    with pytest.raises(ValueError, match="not callable"):
        load_callable("os:sep")
    assert load_callable("toy_rag:small_chunks").query("How many devices can the Mini pair?")


def serve(handler_cls):
    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/q"


def make_handler(status=200, body=b"", seen=None):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers["Content-Length"])
            if seen is not None:
                seen.append((json.loads(self.rfile.read(n)), self.headers.get("Authorization")))
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            return

    return H


def test_http_adapter_roundtrip_with_auth_header():
    seen: list = []
    body = json.dumps({"answer": "a", "contexts": ["c"], "usage": {"input_tokens": 5}}).encode()
    srv, url = serve(make_handler(body=body, seen=seen))
    try:
        r = HttpAdapter(url, bearer_token="tok").query("q?")
    finally:
        srv.shutdown()
    assert r.answer == "a" and r.usage and r.usage.input_tokens == 5
    assert seen == [({"question": "q?"}, "Bearer tok")]


@pytest.mark.parametrize(
    ("status", "body", "match"),
    [(500, b"{}", "HTTP 500"), (200, b"not json", "invalid JSON"), (200, b"x" * 5000, "exceeds")],
)
def test_http_adapter_failure_modes(status, body, match):
    srv, url = serve(make_handler(status, body))
    try:
        with pytest.raises(AdapterError, match=match):
            HttpAdapter(url, max_bytes=1000).query("q")
    finally:
        srv.shutdown()


def test_http_adapter_rejects_bad_url_and_unreachable():
    with pytest.raises(ValueError):
        HttpAdapter("file:///etc/passwd")
    with pytest.raises(AdapterError, match="HTTP error"):
        HttpAdapter("http://127.0.0.1:1/q", timeout_s=1).query("q")


@pytest.mark.parametrize("url", ["http://example.com/q", "http://10.0.0.5:8000/q"])
def test_token_refused_over_plain_http_to_remote_host(url):
    with pytest.raises(ValueError, match="bearer token over plain http"):
        HttpAdapter(url, bearer_token="tok")


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:1/q", "http://localhost/q", "http://[::1]:1/q", "https://example.com/q"],
)
def test_token_allowed_on_loopback_or_https(url):
    HttpAdapter(url, bearer_token="tok")


def test_token_over_remote_http_needs_explicit_opt_in_and_no_token_is_fine():
    HttpAdapter("http://example.com/q", bearer_token="tok", allow_insecure_http=True)
    HttpAdapter("http://example.com/q")


def test_cli_refuses_token_over_remote_http(monkeypatch, capsys, mini_dataset, tmp_path):
    from rag_eval.cli import main

    monkeypatch.setenv("RAG_EVAL_HTTP_BEARER_TOKEN", "secret")
    argv = ["run", "--dataset", str(mini_dataset), "--http", "http://example.com/q",
            "--name", "n", "--out", str(tmp_path / "o.json")]  # fmt: skip
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert "allow-insecure-http" in err and "secret" not in err


def _drip_handler(total=200, delay=0.05):
    import time

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", str(total))
            self.end_headers()
            try:
                for _ in range(total):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(delay)
            except OSError:
                pass

        def log_message(self, *a):
            return

    return H


def test_slow_drip_server_hits_total_deadline_despite_per_op_timeout():
    import time

    srv, url = serve(_drip_handler())  # 200 bytes at 20 B/s = 10 s; every read is < 1 s apart
    try:
        t0 = time.monotonic()
        with pytest.raises(AdapterError, match="total deadline"):
            HttpAdapter(url, timeout_s=5, deadline_s=0.5).query("q")
        assert time.monotonic() - t0 < 3
    finally:
        srv.shutdown()
