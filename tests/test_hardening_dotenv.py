from rag_eval.cli import main
from rag_eval.settings import load_settings


def test_cwd_dotenv_is_ignored_by_default(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("RAG_EVAL_SEED=99\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAG_EVAL_LOAD_DOTENV", raising=False)
    monkeypatch.delenv("RAG_EVAL_SEED", raising=False)
    assert load_settings().seed == 0


def test_opt_in_env_var_loads_cwd_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("RAG_EVAL_SEED=99\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAG_EVAL_SEED", raising=False)
    monkeypatch.setenv("RAG_EVAL_LOAD_DOTENV", "1")
    assert load_settings().seed == 99


def test_explicit_env_file(tmp_path, monkeypatch):
    f = tmp_path / "custom.env"
    f.write_text("RAG_EVAL_SEED=7\n")
    monkeypatch.delenv("RAG_EVAL_SEED", raising=False)
    assert load_settings(str(f)).seed == 7


def test_cli_missing_env_file_is_clean_error(tmp_path, capsys, mini_dataset):
    rc = main(["--env-file", str(tmp_path / "nope.env"), "validate", str(mini_dataset)])
    assert rc == 1 and "env file not found" in capsys.readouterr().err


def test_cli_ignores_cwd_dotenv_with_bad_values(tmp_path, monkeypatch, mini_dataset):
    (tmp_path / ".env").write_text("RAG_EVAL_SEED=not-an-int\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAG_EVAL_LOAD_DOTENV", raising=False)
    assert main(["validate", str(mini_dataset)]) == 0


def test_shipped_env_example_loads(monkeypatch):
    from pathlib import Path

    for k in list(__import__("os").environ):
        if k.startswith("RAG_EVAL_"):
            monkeypatch.delenv(k)
    example = Path(__file__).resolve().parent.parent / ".env.example"
    s = load_settings(str(example))
    assert s.run_deadline_s is None and s.judge_provider == "fake"
