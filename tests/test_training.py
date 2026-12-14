"""Current product entry points must leave the fingerprinted inference factories alone."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock
import tomllib

import pytest
from particle_sliders.lifecycle import SessionConfig

from inkling2_sliders import bullet, paired, slider, training


def config(tmp_path, factory):
    prompts = tmp_path / "inputs.json"
    prompts.write_bytes(b"[]")
    options = dict(
        model_dir=str(tmp_path), device="cuda:1", training_file=str(prompts),
        training_sha256=sha256(prompts.read_bytes()).hexdigest(), steps=1, seed=1, batch=2,
        rates=dict(lr=1e-4, d_lr_mult=1, prior_lr_mult=1), storage="resident",
    )
    if factory is training.BULLET:
        options["response_scale"] = 1
    return SessionConfig(factory.name, "test-cohort", **options)


@pytest.mark.parametrize("factory, original", [
    (training.PAIRED, paired), (training.ATTENTION, slider), (training.BULLET, bullet),
])
def test_current_factories_validate_before_allocating(tmp_path, monkeypatch, factory, original):
    entry = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]["entry-points"]
    module, name = entry["particle_sliders.response_backends"][factory.name].split(":")
    assert module == training.__name__ and getattr(training, name) is factory
    assert factory.prepare is original.TRAINING.prepare
    assert entry["particle_sliders.inference_backends"][factory.name] == original.__name__ + ":INFERENCE"
    cfg = config(tmp_path, factory)
    factory.validate(cfg.options)
    factory._check_pg(cfg.options, factory.capabilities)
    assert factory.capabilities.pg_version == "0.18.1"
    with pytest.raises(ValueError, match="prompt file"):
        factory.validate(dict(cfg.options, training_sha256="0" * 64))
    if factory is training.BULLET:
        with pytest.raises(ValueError, match="response scale"):
            factory.validate(dict(cfg.options, response_scale=float("nan")))
    for stale in ("particle-sliders-core", "particlegan"):
        monkeypatch.setattr(training, "version", lambda pkg: "0.18.0" if pkg == stale else "0.18.1")
        with pytest.raises(ValueError, match=stale):
            factory.validate(cfg.options)
    factory._check_pg(cfg.options, factory.capabilities)


def test_formulation_is_checked_and_forwarded(tmp_path, monkeypatch):
    cfg = config(tmp_path, training.PAIRED)

    def open_factory(self, config, *, operation, **staged):
        assert operation == "train"
        self.validate(config.options)
        self.preflight(config.options, {"native": {}}, staged)
        return staged["formulation"]

    monkeypatch.setattr(type(training.PAIRED), "open", open_factory)
    assert training.open_training(cfg) == paired.PROFILE
    assert training.open_training(cfg, formulation=paired.CYCLE28_PROFILE) == paired.CYCLE28_PROFILE
    with pytest.raises(ValueError, match="formulation"):
        training.open_training(cfg, formulation="unknown")


def test_resume_checks_initialization_and_closes_failed_restore(tmp_path, monkeypatch):
    cfg = config(tmp_path, training.PAIRED)
    receipt = dict(cohort_id=cfg.cohort, completed_steps=0,
                   source_identity=dict(implementation=paired.source_sha(), formulation=paired.CYCLE28_PROFILE))
    packet = dict(schema=training.FULL_SCHEMA, manifest=dict(config=cfg.as_dict()),
                  payload=dict(game=dict(config=dict(backend=dict(fresh_initialization=receipt)))))
    check = Mock()
    monkeypatch.setattr(training, "_check_packet", check)
    monkeypatch.setattr(training, "read_packet", lambda _: packet)
    session = Mock()
    session.restore.side_effect = ValueError("restore failed")
    factory = Mock(return_value=session)
    monkeypatch.setattr(type(training.PAIRED), "open", factory)
    checkpoint = tmp_path / "FULL.pt"
    with pytest.raises(ValueError, match="formulation differs"):
        training.open_training(cfg, resume=checkpoint, formulation=paired.PROFILE)
    factory.assert_not_called()
    with pytest.raises(ValueError, match="restore failed"):
        training.open_training(cfg, resume=checkpoint)
    check.assert_called_with(packet)
    assert factory.call_args.kwargs["formulation"] == paired.CYCLE28_PROFILE
    session.close.assert_called_once()
    receipt["source_identity"]["implementation"] = "other"
    with pytest.raises(ValueError, match="initialization identity"):
        training.open_training(cfg, resume=checkpoint)
    factory.assert_called_once()
