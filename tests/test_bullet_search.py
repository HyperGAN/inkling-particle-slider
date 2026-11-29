"""Exercise the published screen's native control qualification without a model download."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "experiments/bullet-margin/run_search.py"
spec = spec_from_file_location("inkling_bullet_search", SCRIPT)
search = module_from_spec(spec)
spec.loader.exec_module(search)


def test_screen_freezes_current_native_controls_and_checks_replay(tmp_path):
    calls = []
    panel = search.freeze_panel(SCRIPT.parent)

    def render(prompt, limit):
        calls.append((prompt, limit))
        text = "- One\n- Two" if prompt.startswith(panel["positive_prefix"]) else "One, two."
        return {"text": text, "stop": "eos"}

    runtime = SimpleNamespace(device=torch.device("cpu"), identity={"revision": "fixture"}, render=render)
    path = tmp_path / "controls.json"
    controls = search.matched_controls(runtime, panel, path)
    assert calls == [(condition, panel["max_new_tokens"]) for prompt in panel["heldout"]
                     for condition in (prompt, panel["positive_prefix"] + prompt)]
    assert all(row["explicit_positive"]["intensity"] > row["off"]["intensity"] for row in controls)
    assert json.loads(path.read_text())["matched"] == controls
    calls.clear()
    assert search.matched_controls(runtime, panel, path) == controls
    assert calls == []
    runtime.identity = {"revision": "changed"}
    with pytest.raises(ValueError, match="frozen run"):
        search.matched_controls(runtime, panel, path)


@pytest.mark.parametrize("answer, error", [("", "integrity"), ("One, two.", "improve")])
def test_screen_rejects_failed_or_zero_gain_current_controls(tmp_path, answer, error):
    runtime = SimpleNamespace(device=torch.device("cpu"), identity={}, render=lambda prompt, limit: {"text": answer, "stop": "eos"})
    path = tmp_path / "controls.json"
    with pytest.raises(ValueError, match=error):
        search.matched_controls(runtime, search.freeze_panel(SCRIPT.parent), path)
    assert not path.exists()



def test_interrupted_control_capture_reuses_the_first_branch(tmp_path):
    panel = search.freeze_panel(SCRIPT.parent)
    calls = []
    def render(prompt, limit):
        calls.append(prompt)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        text = "- One" if prompt.startswith(panel["positive_prefix"]) else "One."
        return {"text": text, "stop": "eos"}
    runtime = SimpleNamespace(device=torch.device("cpu"), identity={}, render=render)
    path = tmp_path / "controls.json"
    with pytest.raises(RuntimeError, match="interrupted"):
        search.matched_controls(runtime, panel, path)
    search.matched_controls(runtime, panel, path)
    assert calls.count(panel["heldout"][0]) == 1
    assert calls.count(panel["positive_prefix"] + panel["heldout"][0]) == 2
