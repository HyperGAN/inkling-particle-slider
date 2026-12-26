"""A profile identifies both the optimizer and sampling from the saved text slider."""
import hashlib
import json
from pathlib import Path

import pytest

MODELS = ["inkling-2-mini", "inkling-2-mini-base"]
ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    payload = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


@pytest.mark.parametrize("model", MODELS)
def test_paired_text_measurement(model):
    record = json.loads((ROOT / "docs/modal-boxes.json").read_text())
    assert record["schema"] == "particle-slider-modal-boxes-v1"
    assert set(record["profiles"]) == set(MODELS)
    entry = record["profiles"][model]
    job, box, measured = (entry[k] for k in ("workload", "box", "measurement"))
    panel = json.loads((ROOT / "docs/modal-prompts.json").read_text())[model]
    assert job["panel_sha256"] == digest(panel)
    assert len(panel["train"]) == job["training_prompts"] == 4
    assert not set(panel["train"]).intersection(panel["held"])
    assert job["formulation"] == "particle-joint2-r16-v1"
    assert job["batch_size"] == 2
    assert box == {"gpu": "A10", "cpu": 1, "memory": 3072}
    assert measured["schema"] == "particle-slider-paired-measurement-v1"
    assert measured["profile_sha256"] == digest(dict(model=model, box=box, workload=job))
    assert len(bytes.fromhex(measured["adapter_sha256"])) == 32
    assert 0 < measured["first_update_seconds"] < measured["worker_seconds"]
    assert measured["launcher_to_first_seconds"] == pytest.approx(
        measured["app_setup_seconds"] + measured["first_update_seconds"], abs=.0011
    )
    assert 0 < measured["app_usd"] < 1
    assert measured["backprop_timer"] == "optimizer"
    assert measured["worker_hour_usd"] == 1.0613
    replay = job["sampling"]
    assert len(panel["held"]) == replay["pairs"] == 3
    assert replay["adapter"] == "particle" and replay["strength"] == 2.0
    assert replay["max_new_tokens"] == job["sampling_steps"] == 20
    assert replay["unloaded_controls"] == 1
    phases = measured["phases"]
    assert set(phases) == {"training", "setup", "control", "attached"}
    assert 0 < measured["backprop_seconds"] < phases["training"]["seconds"]
    assert all(p["seconds"] > 0 and p["device_peak_mib"] > 0 for p in phases.values())
    assert sum(p["seconds"] for p in phases.values()) <= measured["worker_seconds"] + .01
    name = "model-lock-base.json" if model.endswith("-base") else "model-lock.json"
    lock = json.loads((ROOT / "src/inkling2_sliders" / name).read_text())
    assert job["checkpoint_sha256"] == lock["model-00001-of-00001.safetensors"]
    assert job["storage"] == "resident" and job["targets"] == 96
    assert job["updates"] == 16 and job["horizon"] == 1024
    evidence = entry["evidence"]
    assert evidence["changed"] == 0 and evidence["screen"] == "text_fail"
    assert evidence["neutral_checks"] == 1 and evidence["attached_samples"] == 3
    replay_s = sum(phases[k]["seconds"] for k in ("control", "attached"))
    charge = (measured["backprop_seconds"] + replay_s) * measured["worker_hour_usd"] / 3600
    assert charge == pytest.approx(evidence["fit_replay_worker_usd"], abs=1e-6)
    assert 0 < charge <= measured["app_usd"]


@pytest.mark.parametrize("model", MODELS)
def test_dashes_are_distinct_from_complete_three_line_answers(model):
    import re

    record = json.loads((ROOT / "docs/modal-dash-checks.json").read_text())[model]
    entry, panel = record["profile"], record["panel"]
    job = entry["workload"]
    assert entry["measurement"]["profile_sha256"] == digest(dict(model=model, box=entry["box"], workload=job))
    assert job["updates"] == 32 and job["training_prompts"] == len(panel["training"]) == 8
    assert job["sampling"]["strength"] == 8
    assert panel["doses"][panel["train_dash_probability"].index(max(panel["train_dash_probability"]))] == 8
    assert 0 < panel["second_app_usd"] < .1

    def counts(rows, arm):
        replies = [pair[arm]["text"] for pair in rows]
        dashes = sum(bool(re.match(r"^-\s+\S", text)) for text in replies)
        lines = [text.strip().splitlines() for text in replies]
        three = sum(len(group) == 3 and all(re.fullmatch(r"- [^\s-].*", line) for line in group)
                    for group in lines)
        return dashes, three

    first, second = panel["fit_checks"], panel["replay_checks"]
    assert len(first) == len(second) == 6
    assert len(set(panel["training"] + [pair["prompt"] for pair in first + second])) == 20
    assert all(pair["control"]["strength"] == 0 and pair["active"]["strength"] == 8 for pair in first + second)
    assert counts(first, "control") == counts(second, "control") == (0, 0)
    base = model.endswith("-base")
    assert counts(first, "active") == ((6, 0) if base else (6, 2))
    assert counts(second, "active") == ((6, 0) if base else (5, 1))
    assert counts(second, "moderate") == ((6, 0) if base else (3, 3))
