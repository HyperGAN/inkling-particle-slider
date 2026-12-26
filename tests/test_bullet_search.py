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


def test_bullet_teacher_restores_optimizer_and_replays_saved_margins(tmp_path):
    from inkling2_sliders import bullet
    from inkling2_sliders.cli import candidate_weights, verify_candidate
    from particle_sliders.lifecycle import Binding, SessionConfig
    from particle_sliders.response import ResponseSession

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        runtime = SimpleNamespace(
            model=SimpleNamespace(lm_head=torch.nn.Linear(16, 32, bias=False, dtype=torch.bfloat16).requires_grad_(False),
                                  logit_softcap=lambda x: torch.tanh(x / 30) * 30),
            tokenizer=lambda text, **kwargs: {"input_ids": [12]}, identity={"fixture": True},
        )
        rows = []
        for i in range(8):
            hidden = torch.randn(16, dtype=torch.bfloat16)
            dash, rival, margin = bullet.softcap_logits(runtime, hidden, 12)
            neutral = margin.view(1, 1)
            position = i % 2
            rows.append(bullet.MarginRow(hidden, dash, rival, neutral if position else neutral + 1,
                                          neutral, position, not position, (1, i // 2) + (12,) * position))
        native = bullet.NativeMargin(runtime)
        try:
            conditions = torch.tensor([[float(r.edit), r.neutral.item() / 16., r.position / 16.] for r in rows])
            game = bullet.ConditionalParticleGAN(
                native, rows, bullet.AudioResponseCritic(1, 3), conditions=conditions, particles=native.particles,
                preset=bullet.PRESET, optimizer_dense_profile="recipe", response_domain="continuous_vector",
                penalty_input_domain="continuous", batch_size=4, total_steps=1,
            )
            spec = bullet.INFERENCE.specification(
                native, model_identity=runtime.identity, protocol=bullet.PROTOCOL,
                configuration={"fresh_initialization": None, "bullet_token": 12})
            session = ResponseSession(SessionConfig(bullet.BACKEND, "bullet-fixture"), bullet.RESPONSE,
                                      Binding(game, native.close, inference=spec, response=native.response))
            session.step()
            raw, full = tmp_path / "RAW001.pt", tmp_path / "FULL001.pt"
            checkpoint = session.checkpoint(full)
            groups = [row.prefix[:len(row.prefix) - row.position] for row in rows]
            with candidate_weights(session, raw, full, groups=groups) as sha:
                predicted = torch.cat([native.sample(row) for row in rows])
            assert session.checkpoint()["sha256"] == checkpoint["sha256"]
            with candidate_weights(session, raw, full, groups=groups) as replay:
                assert replay == sha
                assert torch.equal(torch.cat([native.sample(row) for row in rows]), predicted)
            verify_candidate(tmp_path, dict(status="complete", quarters=[dict(teacher_sha256=sha)]), 1)
            with pytest.raises(ValueError, match="different teacher"):
                verify_candidate(tmp_path, dict(status="complete", quarters=[dict(teacher_sha256="old")]), 1)
        finally:
            native.close()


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
