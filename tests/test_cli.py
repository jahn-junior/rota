"""CLI tests: `rota run` end-to-end against the fake harness."""

from __future__ import annotations

import rota
import yaml
from rota.cli import main

from conftest import DOC_REFINE, PROMPTS


def _setup_project(tmp_path, harness="fake"):
    (tmp_path / "rota.yaml").write_text(
        yaml.safe_dump(
            {
                **DOC_REFINE,
                "harness": harness,
                "prompts": "prompts/",
                "input": "docs/",
                "output": "dist/",
            }
        ),
        encoding="utf-8",
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text("# Page\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name, text in PROMPTS.items():
        (prompts / name).write_text(text, encoding="utf-8")


def test_run_completes_with_fake_harness(tmp_path, monkeypatch, capsys, fake_harness_name):
    _setup_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    code = main(["run"])
    captured = capsys.readouterr()
    assert code == 0
    assert "doc-refine: completed" in captured.out
    assert (tmp_path / "dist" / "page.md").exists()


def test_run_flags_override_yaml(tmp_path, monkeypatch, capsys, fake_harness_name):
    _setup_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    code = main(["run", "--output", "flag_out"])
    assert code == 0
    assert (tmp_path / "flag_out" / "page.md").exists()
    assert not (tmp_path / "dist").exists()  # YAML's output was overridden


def test_run_missing_config_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code = main(["run"])
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_run_config_error_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rota.yaml").write_text("agents: {}\n", encoding="utf-8")
    code = main(["run"])
    assert code == 2
    assert "error" in capsys.readouterr().err


def test_run_failed_exits_1(tmp_path, monkeypatch, capsys):
    class FailingHarness:
        def run_session(self, request):
            raise RuntimeError("boom")

        def decide(self, request):
            raise NotImplementedError

    _setup_project(tmp_path, harness="failing")
    monkeypatch.setitem(rota.harnesses.HARNESSES, "failing", FailingHarness)
    monkeypatch.chdir(tmp_path)
    code = main(["run"])
    assert code == 1
    assert "failed" in capsys.readouterr().err


def test_run_harness_startup_error_exits_2(tmp_path, monkeypatch, capsys):
    from rota.harnesses.base import HarnessError

    class BrokenHarness(rota.Harness):
        def validate_models(self, models, location=None):
            raise HarnessError("service unreachable")

        def run_session(self, request):
            raise NotImplementedError

        def decide(self, request):
            raise NotImplementedError

    _setup_project(tmp_path, harness="broken")
    monkeypatch.setitem(rota.harnesses.HARNESSES, "broken", BrokenHarness)
    monkeypatch.chdir(tmp_path)
    code = main(["run"])
    assert code == 2
    assert "service unreachable" in capsys.readouterr().err
