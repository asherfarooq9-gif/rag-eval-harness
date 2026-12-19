"""Adapters: the only thing a RAG system must provide to be evaluated.

An adapter turns a question into ``RagResponse(answer, contexts[, usage])``. Two ship here:
an HTTP adapter for a JSON endpoint and a Python-callable adapter. Keeping this surface tiny is
the point: the harness never needs to know how retrieval or generation work.
"""

from __future__ import annotations

import importlib
import ipaddress
import json
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from .models import RagResponse


class AdapterError(RuntimeError):
    """The RAG system failed or returned something unusable for one question."""


class Adapter(Protocol):
    name: str

    def query(self, question: str) -> RagResponse: ...


class CallableAdapter:
    """Wraps ``fn(question) -> dict | RagResponse``. The easiest way to test in-process."""

    def __init__(self, fn: Callable[[str], Any], name: str = "callable") -> None:
        self._fn = fn
        self.name = name

    def query(self, question: str) -> RagResponse:
        try:
            raw = self._fn(question)
        except Exception as exc:  # the system under test may raise anything
            raise AdapterError(f"callable raised {type(exc).__name__}: {exc}") from exc
        return _coerce(raw)


class HttpAdapter:
    """POSTs ``{"question": ...}`` and expects ``{"answer": str, "contexts": [str|{"text"}]}``.

    Redirects are not followed and the body is size-capped: the endpoint is the system under
    test, not a trusted party.
    """

    def __init__(
        self,
        url: str,
        timeout_s: float = 30.0,
        max_bytes: int = 2_000_000,
        bearer_token: str | None = None,
        client: httpx.Client | None = None,
        allow_insecure_http: bool = False,
        deadline_s: float | None = 60.0,
    ) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("HTTP adapter URL must be http(s)://host[:port]/path")
        if (
            bearer_token
            and parsed.scheme == "http"
            and not allow_insecure_http
            and not _is_loopback(parsed.hostname)
        ):
            raise ValueError(
                "refusing to send a bearer token over plain http:// to a non-loopback host; "
                "use https:// or pass --allow-insecure-http"
            )
        self.url = url
        # never use netloc: it may carry user:password@, which would end up in reports
        host = f"[{parsed.hostname}]" if ":" in (parsed.hostname or "") else parsed.hostname
        port = f":{parsed.port}" if parsed.port else ""
        self.name = f"http:{host}{port}{parsed.path}"
        self._max_bytes = max_bytes
        self._deadline_s = deadline_s
        self._headers = {"Authorization": f"Bearer {bearer_token}"} if bearer_token else {}
        self._client = client or httpx.Client(timeout=timeout_s, follow_redirects=False)

    def query(self, question: str) -> RagResponse:
        # httpx timeouts are per operation (connect/read/write), so a server that drips one
        # byte just under the read timeout could stall a run forever; enforce a wall-clock cap
        started = time.monotonic()
        try:
            with self._client.stream(
                "POST", self.url, json={"question": question}, headers=self._headers
            ) as resp:
                if resp.status_code != 200:
                    raise AdapterError(f"HTTP {resp.status_code} from endpoint")
                body = bytearray()
                for chunk in resp.iter_bytes():
                    body.extend(chunk)
                    if (
                        self._deadline_s is not None
                        and time.monotonic() - started > self._deadline_s
                    ):
                        raise AdapterError(
                            f"request exceeded total deadline of {self._deadline_s}s"
                        )
                    if len(body) > self._max_bytes:
                        raise AdapterError(f"response exceeds {self._max_bytes} bytes")
        except httpx.HTTPError as exc:
            raise AdapterError(f"HTTP error: {type(exc).__name__}") from exc
        try:
            return _coerce(json.loads(bytes(body)))
        except ValueError as exc:
            raise AdapterError(f"invalid JSON body: {exc}") from exc


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _coerce(raw: Any) -> RagResponse:
    if isinstance(raw, RagResponse):
        return raw
    if not isinstance(raw, dict):
        raise AdapterError(f"expected dict with 'answer' and 'contexts', got {type(raw).__name__}")
    contexts = raw.get("contexts", [])
    if isinstance(contexts, list):
        contexts = [c["text"] if isinstance(c, dict) and "text" in c else c for c in contexts]
    try:
        return RagResponse.model_validate({**raw, "contexts": contexts})
    except ValidationError as exc:
        raise AdapterError(f"response failed validation: {exc.errors()[0]['msg']}") from exc


_SPEC_RE = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")


def load_callable(spec: str, search_path: Path | None = None) -> CallableAdapter:
    """Load ``package.module:function``.

    This imports and runs the named module, i.e. arbitrary local code, exactly like
    ``python -m``. It is meant for the user's own RAG code, never for untrusted input; the
    regex only rejects malformed specs.
    """
    if not _SPEC_RE.match(spec):
        raise ValueError("callable spec must look like 'package.module:function'")
    module_name, func_name = spec.split(":")
    if search_path is not None and str(search_path) not in sys.path:
        # append, never prepend: a directory of the user's own code must not be able to shadow
        # stdlib or already-installed modules
        sys.path.append(str(search_path))
    module = importlib.import_module(module_name)
    mod_file = getattr(module, "__file__", None)
    if search_path is not None and mod_file:
        root = search_path.resolve()
        if root not in Path(mod_file).resolve().parents:
            # appended path loses to an installed/stdlib module of the same name; never run
            # code from somewhere other than where the user pointed
            raise ValueError(
                f"module {module_name!r} was imported from {mod_file}, not from --python-path "
                f"{search_path}; an installed or stdlib module with that name takes precedence"
            )
    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise ValueError(f"{spec} is not callable")
    return CallableAdapter(fn, name=f"callable:{spec}")
