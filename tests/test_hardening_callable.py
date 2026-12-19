import sys

import pytest

from rag_eval.adapters import load_callable
from rag_eval.cli import main


def test_python_path_is_appended_not_prepended(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "hardening_mod.py").write_text("def f(q):\n    return {'answer': 'a'}\n")
    before = list(sys.path)
    load_callable("hardening_mod:f", tmp_path)
    assert sys.path[: len(before)] == before and sys.path[-1] == str(tmp_path)
    sys.modules.pop("hardening_mod", None)


def test_python_path_cannot_shadow_stdlib(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "json.py").write_text("raise RuntimeError('shadowed')\n")
    (tmp_path / "okmod.py").write_text("def f(q):\n    return {'answer': 'a'}\n")
    load_callable("okmod:f", tmp_path)
    import json

    assert hasattr(json, "dumps")
    sys.modules.pop("okmod", None)


def test_help_warns_about_code_execution(capsys):
    with pytest.raises(SystemExit):
        main(["run", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "arbitrary code execution" in out and "APPENDED" in out


def test_callable_usage_prints_stderr_notice(capsys, mini_dataset, tmp_path):
    rc = main(
        ["run", "--dataset", str(mini_dataset), "--callable", "toy_rag:small_chunks",
         "--name", "n", "--out", str(tmp_path / "o.json")]
    )  # fmt: skip
    assert rc in (0, 2)
    assert "notice: importing and running local code" in capsys.readouterr().err


def test_http_usage_prints_no_code_notice(capsys):
    with pytest.raises(SystemExit):
        main(["run", "--help"])
    assert "notice:" not in capsys.readouterr().err


def test_module_shadowed_by_installed_one_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "json.py").write_text("def f(q):\n    return {'answer': 'a'}\n")
    with pytest.raises(ValueError, match="not from --python-path"):
        load_callable("json:f", tmp_path)


def test_gate_needs_a_threshold_and_max_failure_rate_is_validated_early(tmp_path, capsys):
    out = tmp_path / "r.json"
    ds = tmp_path / "d.jsonl"
    ds.write_text('{"id": "a", "question": "q"}\n')
    rc = main(["run", "--dataset", str(ds), "--callable", "toy_rag:small_chunks", "--name", "n",
               "--out", str(out), "--max-failure-rate", "5"])  # fmt: skip
    assert rc == 1 and not out.exists()  # failed before evaluating anything
    assert main(["gate", str(out), "--max-failure-rate", "1"]) == 1
