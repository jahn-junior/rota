"""Live tests against the real OpenCode service. Opt-in only:

    ROTA_LIVE=1 uv run pytest tests/test_live.py

Never runs in the default suite. $ROTA_LIVE_MODEL picks the model (default:
the project's own). These tests spend real (small) money.

Note: OpenCode resolves models per location, walking config from the
filesystem root down to the session's directory - so workspaces under /tmp see
no models. The session test therefore runs inside the project directory.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
import rota

live = pytest.mark.skipif(
    os.environ.get("ROTA_LIVE") != "1",
    reason="live tests are opt-in: set ROTA_LIVE=1 (and optionally ROTA_LIVE_MODEL)",
)

LIVE_MODEL = os.environ.get("ROTA_LIVE_MODEL", "openrouter/z-ai/glm-5.3-flash")


@live
def test_service_discovery_and_password():
    from rota.harnesses.opencode import discover_password, discover_url

    url = discover_url(None)
    assert url.startswith("http://")
    password = discover_password(None)
    assert password, "no service password found (service-prod.json or env var)"


@live
def test_model_validation_live():
    h = rota.OpenCodeHarness()
    h.validate_models([LIVE_MODEL], location=str(Path.cwd()))


@live
def test_decide_live():
    h = rota.OpenCodeHarness()
    result = h.decide(
        rota.DecisionRequest(
            agent="reviewer",
            model=LIVE_MODEL,
            report=(
                "Review report: the page 'getting-started.md' still references "
                "the old command name, which the plan changed. All other plan "
                "items are applied and links resolve."
            ),
            vocabulary=["valid", "invalid"],
            location=str(Path.cwd()),
        )
    )
    assert result.decision in ("valid", "invalid")


@live
def test_minimal_session_live():
    # OpenCode resolves models per location, and a workspace's sessions run at
    # the common parent of input/ and output/. For the models to resolve, that
    # parent must be a location OpenCode already serves with config - so the
    # smoke workspace sits directly inside the project directory.
    root = Path.cwd()
    docs = root / "live-smoke-input"
    out = root / "live-smoke-output"
    prompts = root / "live-smoke-prompts"
    for p in (docs, out, prompts):
        if p.exists():
            shutil.rmtree(p)
    docs.mkdir()
    (docs / "page.md").write_text("# Page\n\nThe quick brown fox.\n", encoding="utf-8")

    try:
        net = rota.load(
            {
                "name": "live-smoke",
                "agents": {
                    "editor": {
                        "model": LIVE_MODEL,
                        "prompt": "editor.md",
                        "to": [{"agent": "checker", "when": {"contains": "EDITED"}}],
                    },
                    "checker": {
                        "model": LIVE_MODEL,
                        "prompt": "checker.md",
                        "decision": ["valid", "invalid"],
                        "from": [{"agent": "editor"}],
                    },
                },
            }
        )
        prompts.mkdir()
        (prompts / "editor.md").write_text(
            "Read `page.md` in the input workspace. Rewrite it as a polished paragraph and "
            "write it to `page.md` in the output workspace. Then output exactly: EDITED\n",
            encoding="utf-8",
        )
        (prompts / "checker.md").write_text(
            "Read `page.md` in the output workspace. Report whether the page is a polished "
            "paragraph. Output a short report.\n",
            encoding="utf-8",
        )

        result = net.run(
            input=str(docs),
            output=str(out),
            prompts=str(prompts),
            harness=rota.OpenCodeHarness(timeout=300.0),
        )
        assert result.status == "completed", result.error
        assert (out / "page.md").exists()
        assert (out / "page.md").read_text(encoding="utf-8") != "# Page\n\nThe quick brown fox.\n"
        assert result.context["checker"].decision in ("valid", "invalid")
    finally:
        for p in (docs, out, prompts):
            shutil.rmtree(p, ignore_errors=True)
