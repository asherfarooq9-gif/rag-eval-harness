import json
import threading
from http.server import HTTPServer
from pathlib import Path

import pytest
from server import make_handler

from rag_eval.cli import main
from toy_rag import ABSTAIN_TEXT, ToyRag, chunk_text

CORPUS = Path(__file__).resolve().parent.parent / "examples" / "toy_rag" / "corpus"


def test_chunk_text_respects_size_and_keeps_sentences_whole():
    text = "One two three four. Five six seven eight. Nine ten."
    assert chunk_text(text, 5) == ["One two three four.", "Five six seven eight.", "Nine ten."]
    assert chunk_text(text, 100) == [text]


def test_smaller_chunks_mean_more_chunks():
    assert len(ToyRag(30).chunks) > len(ToyRag(120).chunks)


def test_toy_rag_answers_cites_and_abstains():
    rag = ToyRag(30)
    ans = rag.answer("How many devices can the Aurora Mini pair at the same time?")
    assert "16 paired devices" in str(ans["answer"]) and str(ans["answer"]).endswith("[1]")
    assert rag.answer("Who is the chief executive officer of Aurora?")["answer"] == ABSTAIN_TEXT
    assert ToyRag(30, corpus_dir=CORPUS).answer("zzzz qqqq")["answer"] == ABSTAIN_TEXT


def run_cli(*args):
    return main([*map(str, args)])


def test_cli_run_gate_compare_report_end_to_end(tmp_path, mini_dataset, capsys):
    outs = {}
    for size in ("small", "large"):
        outs[size] = tmp_path / f"{size}.json"
        rc = run_cli(
            "run", "--dataset", mini_dataset, "--callable", f"toy_rag:{size}_chunks",
            "--name", size, "--out", outs[size], "--report-dir", tmp_path / "rep",
        )  # fmt: skip
        assert rc == 0
    data = json.loads(outs["small"].read_text())
    assert data["meta"]["n_items"] == 30 and data["aggregate"]["context_recall"] is not None
    assert (tmp_path / "rep" / "small.html").read_text().startswith("<!doctype html>")

    assert run_cli("gate", outs["small"], "--fail-under", "context_recall=0.5") == 0
    assert run_cli("gate", outs["small"], "--fail-under", "context_recall=1.01") == 2
    assert run_cli("gate", outs["small"], "--fail-over", "hallucination_rate=0.0") in {0, 2}
    assert run_cli("gate", outs["small"]) == 1  # no thresholds is a usage error

    capsys.readouterr()
    assert run_cli("compare", outs["small"], outs["large"], "--report-dir", tmp_path / "cmp") == 0
    out = capsys.readouterr().out
    assert "CI=[" in out and (tmp_path / "cmp" / "small_vs_large.md").exists()
    assert run_cli("compare", outs["small"], outs["large"], "--pairwise", "--both-orders") == 0
    assert run_cli("report", outs["small"], "--report-dir", tmp_path / "r2") == 0


def test_cli_run_fail_under_returns_2(tmp_path, mini_dataset):
    rc = run_cli(
        "run", "--dataset", mini_dataset, "--callable", "toy_rag:small_chunks", "--name", "x",
        "--out", tmp_path / "x.json", "--fail-under", "abstention_accuracy=0.999",
    )  # fmt: skip
    assert rc == 2


def test_cli_run_over_http(tmp_path, mini_dataset):
    srv = HTTPServer(("127.0.0.1", 0), make_handler(ToyRag(30)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        rc = run_cli(
            "run", "--dataset", mini_dataset, "--http",
            f"http://127.0.0.1:{srv.server_address[1]}/query", "--name", "http",
            "--out", tmp_path / "h.json",
        )  # fmt: skip
    finally:
        srv.shutdown()
    assert rc == 0 and json.loads((tmp_path / "h.json").read_text())["aggregate"]["error_rate"] == 0


def test_cli_validate_schema_calibrate_and_errors(tmp_path, mini_dataset, calibration_file, capsys):
    assert run_cli("validate", mini_dataset) == 0
    assert run_cli("schema") == 0
    assert run_cli("calibrate", "--data", calibration_file, "--report-dir", tmp_path) == 0
    assert (tmp_path / "calibration.md").exists()
    assert run_cli("calibrate", "--data", calibration_file, "--rater", "judge") == 0
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x"}\n')
    assert run_cli("validate", bad) == 1
    assert "error:" in capsys.readouterr().err
    assert run_cli("report", tmp_path / "nope.json", "--report-dir", tmp_path) == 1


def test_cli_requires_exactly_one_target(mini_dataset):
    with pytest.raises(SystemExit):
        run_cli("run", "--dataset", mini_dataset, "--name", "n", "--out", "o.json")


def test_toy_server_rejects_bad_requests():
    import http.client

    srv = HTTPServer(("127.0.0.1", 0), make_handler(ToyRag(30)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1])
        conn.request("POST", "/query", body=b"not json", headers={"Content-Length": "8"})
        assert conn.getresponse().status == 400
        conn.close()
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1])
        conn.request("POST", "/other", body=b"{}", headers={"Content-Length": "2"})
        assert conn.getresponse().status == 400
    finally:
        srv.shutdown()


def test_report_name_cannot_escape_report_dir(tmp_path, mini_dataset):
    from rag_eval.cli import safe_stem

    assert "/" not in safe_stem("../../etc/x") and safe_stem("..") == "report"
    out = tmp_path / "r.json"
    run_cli("run", "--dataset", mini_dataset, "--callable", "toy_rag:small_chunks",
            "--name", "../../evil", "--out", out)  # fmt: skip
    assert run_cli("report", out, "--report-dir", tmp_path / "rep") == 0
    assert len(list((tmp_path / "rep").iterdir())) == 2
    assert not (tmp_path.parent / "evil.md").exists()


def test_cli_run_gate_fails_when_adapter_fails(tmp_path, mini_dataset, capsys):
    rc = run_cli(
        "run", "--dataset", mini_dataset, "--http", "http://127.0.0.1:1/q", "--name", "dead",
        "--out", tmp_path / "d.json", "--fail-under", "context_recall=0.0",
    )  # fmt: skip
    out = capsys.readouterr().out
    assert rc == 2 and "gate FAIL: failure_rate=1.000" in out and "n_failed" in out
    assert run_cli("gate", tmp_path / "d.json", "--fail-under", "context_recall=0.0",
                   "--max-failure-rate", "1") == 2  # n/a metric still fails  # fmt: skip
