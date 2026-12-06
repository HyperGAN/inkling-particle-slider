"""Qualify Studio comparison receipts after strength selection rejects a trained RAW."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

FILE = Path(__file__).resolve().parents[1] / "experiments/paired-form-transfer/compare_refit.py"
SPEC = importlib.util.spec_from_file_location("compare_refit", FILE)
app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(app)


def save(directory, name, value):
    (directory / name).write_text(json.dumps(value))


def panel(alpha, gains):
    pairs = [dict(prompt=f"prompt {i}", gain=gain, intact=gain is not None) for i, gain in enumerate(gains)]
    score = None if None in gains else sum(gains) / len(gains)
    return dict(alpha=alpha, schedule="constant", gain=score, intact=score is not None, pairs=pairs)


@pytest.fixture
def refit(tmp_path):
    old, new = (tmp_path / name for name in ("old", "new"))
    for directory in (old, new):
        directory.mkdir()
        save(directory, "frozen-source.json", dict(vibe="test phrase", targets_sha256="targets", teachers_sha256="teachers"))
    budget = dict(seed=7, schedule_horizon=64, updates=32, rates=dict(g=.00075, d=.009, particle=.03))
    old_rank, new_rank = panel(1.25, [.1, .3]), panel(2., [.75, .5])
    save(old, "result.json", dict(budget, alpha=1.25, preset="empf", ranking=old_rank, confirmation=panel(1.25, [.2, .4])))
    save(old, "strengths.json", [panel(1., [.2, .1]), old_rank])
    raw = b"fixture adapter bytes"
    raw_sha = hashlib.sha256(raw).hexdigest()
    (new / "trained.safetensors").write_bytes(raw)
    meta = dict(budget, preset="unified_v17", particlegan="0.16.2", formulation="anima-2b-v2")
    receipt = dict(fit=meta, raw_sha256=raw_sha)
    fit_sha = app.canonical_digest(receipt)
    save(new, "fit-complete.json", receipt)
    save(new, "strengths.json", [panel(1., [.3, .25]), new_rank])
    save(new, "confirmation-selection.json", dict(alpha=2., schedule="constant", raw_sha256=raw_sha,
                                                   fit_sha256=fit_sha, ranking=new_rank))
    save(new, "confirmation.json", dict(panel(2., [.8, None]), fit_sha256=fit_sha, status="failed"))
    return old, new


def test_rejected_fit_keeps_selected_and_fixed_strength_readings(refit):
    report = app.compare_fits(*refit)
    assert report["status"] == "no_published_result" and report["confirmation_status"] == "failed"
    assert report["fixed_strength_one"]["challenger_arm_mean"] == pytest.approx(.275)
    assert (report["incumbent_alpha"], report["challenger_alpha"]) == (1.25, 2.)
    assert report["selected_ranking"]["challenger_intact_count"] == 2
    heldout = report["selected_confirmation"]
    assert heldout == report["confirmation"] and heldout["challenger_arm_mean"] is None
    assert (heldout["incumbent_intact_count"], heldout["challenger_intact_count"]) == (2, 1)
    assert heldout["challenger_prompt_count"] == 2 and heldout["matched_gains_count"] == 1
    assert heldout["matched_effect_gain_difference"] == pytest.approx(.6)


def test_stale_receipt_cannot_report_another_models_panel(refit):
    old, new = refit
    evidence = app.read(new, "confirmation.json")
    save(new, "confirmation.json", dict(evidence, fit_sha256="different"))
    with pytest.raises(ValueError, match="another completed fit"):
        app.compare_fits(old, new)


def test_partial_sweep_only_reports_available_rates(refit):
    old, new = refit
    (new / "confirmation-selection.json").unlink()
    (new / "confirmation.json").unlink()
    r = app.compare_fits(old, new)
    assert r["complete_training"] and not r["completed_ranking"]
    assert r["fixed_strength_one"]["matched_count"] == 2
    assert "challenger_alpha" not in r and "selected_confirmation" not in r


def test_published_results_use_the_same_saved_measurements(refit):
    old, new = refit
    selection = app.read(new, "confirmation-selection.json")
    success = dict(panel(2., [.8, .6]), status="measured", fit_sha256=selection["fit_sha256"])
    save(new, "confirmation.json", success)
    receipt = app.read(new, "fit-complete.json")
    save(new, "result.json", dict(receipt["fit"], alpha=2., raw_sha256=receipt["raw_sha256"],
                                  ranking=selection["ranking"], confirmation=success))
    result = app.compare_fits(old, new)
    assert result["fixed_strength_one"]["incumbent_strength"] == 1.
    assert result["selected_confirmation"]["challenger_arm_mean"] == .7
