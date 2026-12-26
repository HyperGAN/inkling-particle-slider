"""The Base entry point must never inherit an assistant template or chat adapter."""
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from inkling2_native import base_runtime
from inkling2_native.paired_runtime import attention_targets
from inkling_base import (BACKEND, BASE_SOURCE_017, BASE_SOURCE_018, BASE_SOURCE_0181, BASE_SOURCE_LONG,
                          BASE_SOURCE_LONG_0181, BASE_SOURCE_LONG_0191, BASE_SOURCE_LONG_0200,
                          BASE_SOURCE_LONG_0201, MODEL, InklingBaseModel)
from inkling_vibe import InklingVibeModel
from particle_sliders_vibe.text_model import PROFILE, PROFILE_FORMATS, geometry


def test_base_encodes_the_exact_prefix_without_chat_or_special_tokens():
    calls = []

    def tokenize(text, **options):
        calls.append((text, options))
        return {"input_ids": list(range(len(text)))}

    runtime = SimpleNamespace(tokenizer=tokenize)
    prefix = "Q: What is that sound?\nA: "
    ids = base_runtime.BaseRuntime.encode(runtime, prefix)
    assert ids == tuple(range(len(prefix)))
    assert calls == [(prefix, {"add_special_tokens": False})]
    assert base_runtime.MAX_PROMPT == BACKEND.reply_tokens == InklingBaseModel.max_tokens == 16384
    assert len(base_runtime.BaseRuntime.encode(runtime, "." * 16384)) == 16384
    for bad in ("", "  ", None, "." * (base_runtime.MAX_PROMPT + 1)):
        with pytest.raises(ValueError):
            base_runtime.BaseRuntime.encode(runtime, bad)


def test_base_checksum_and_revision_isolation(tmp_path, monkeypatch):
    lock = json.loads(base_runtime.LOCK.read_text())
    assert "chat_template.jinja" not in lock
    assert len(lock[base_runtime.native.SHARD]) == 64
    monkeypatch.setattr(base_runtime.native, "file_sha", lambda path: lock[path.name])
    identity = base_runtime.verify_snapshot(tmp_path)
    assert identity["implementation_sha256"] == BASE_SOURCE_LONG_0201
    assert identity["model"] == "thinkingmachines/Inkling-2-Mini-Base"
    assert identity["revision"] == "b733a3f3232b24bf3f8015d80ca16705d972d40a"
    for changed in lock:
        monkeypatch.setattr(base_runtime.native, "file_sha",
                            lambda path: "changed" if path.name == changed else lock[path.name])
        with pytest.raises(ValueError, match=changed):
            base_runtime.verify_snapshot(tmp_path)


def test_base_uses_the_same_96_native_targets_and_rejects_chat_weights(tmp_path):
    assert tuple(attention_targets(SimpleNamespace(layers=range(24)))) == BACKEND.formulation_targets
    assert len(BACKEND.formulation_targets) == 96
    model = nn.Module()
    model.model = nn.Linear(4, 4)
    runtime = SimpleNamespace(model=model, tokenizer=None, identity={"model": "same-fixture"})
    base = InklingBaseModel(runtime)
    chat = InklingVibeModel(runtime)
    assert base.identity["model"] == MODEL
    assert chat.identity["model"] == "inkling-2-mini"
    assert not base.matches_frozen_identity(chat.identity)
    path = tmp_path / "chat.safetensors"
    meta = dict(identity=chat.identity, weights="raw", ema_decay=None, particlegan="0.17.0",
                format=PROFILE_FORMATS[PROFILE], formulation=PROFILE, geometry=geometry(pg_version="0.17.0"))
    save_file({"a": torch.zeros(1)}, path, metadata={"text_vibe": json.dumps(meta)})
    with pytest.raises(ValueError, match="base model"):
        base.load_adapter("wrong", path, calibrated=False)
    assert not base.mixer.adapters


@pytest.mark.parametrize("current,earlier", [
    (BASE_SOURCE_018, BASE_SOURCE_017), (BASE_SOURCE_LONG, BASE_SOURCE_018),
    (BASE_SOURCE_LONG, BASE_SOURCE_017), (BASE_SOURCE_0181, BASE_SOURCE_017),
    (BASE_SOURCE_0181, BASE_SOURCE_018), (BASE_SOURCE_LONG_0181, BASE_SOURCE_017),
    (BASE_SOURCE_LONG_0181, BASE_SOURCE_018), (BASE_SOURCE_LONG_0181, BASE_SOURCE_0181),
    (BASE_SOURCE_LONG_0181, BASE_SOURCE_LONG),
    (BASE_SOURCE_LONG_0191, BASE_SOURCE_LONG_0181), (BASE_SOURCE_LONG_0191, BASE_SOURCE_LONG),
    (BASE_SOURCE_LONG_0191, BASE_SOURCE_0181), (BASE_SOURCE_LONG_0191, BASE_SOURCE_018),
    (BASE_SOURCE_LONG_0191, BASE_SOURCE_017),
    (BASE_SOURCE_LONG_0200, BASE_SOURCE_LONG_0191), (BASE_SOURCE_LONG_0200, BASE_SOURCE_LONG_0181),
    (BASE_SOURCE_LONG_0200, BASE_SOURCE_LONG), (BASE_SOURCE_LONG_0200, BASE_SOURCE_0181),
    (BASE_SOURCE_LONG_0200, BASE_SOURCE_018), (BASE_SOURCE_LONG_0200, BASE_SOURCE_017),
    (BASE_SOURCE_LONG_0201, BASE_SOURCE_LONG_0200), (BASE_SOURCE_LONG_0201, BASE_SOURCE_LONG_0191),
    (BASE_SOURCE_LONG_0201, BASE_SOURCE_LONG_0181), (BASE_SOURCE_LONG_0201, BASE_SOURCE_LONG),
    (BASE_SOURCE_LONG_0201, BASE_SOURCE_0181), (BASE_SOURCE_LONG_0201, BASE_SOURCE_018),
    (BASE_SOURCE_LONG_0201, BASE_SOURCE_017),
])
def test_base_replays_only_the_reviewed_earlier_native_implementation(current, earlier):
    model = nn.Module()
    model.model = nn.Linear(4, 4)
    native = dict(implementation_sha256=current, files={"weights": "same"}, storage="mmap")
    host = InklingBaseModel(SimpleNamespace(model=model, tokenizer=None, identity=native))
    old = dict(native, implementation_sha256=earlier)
    previous = dict(host.identity, native=old)
    meta = dict(identity=previous, targets=list(BACKEND.formulation_targets), formulation=PROFILE)
    assert host.matches_frozen_identity(previous)
    assert host.accepts_raw_identity(meta)
    for change in (dict(storage="resident"), dict(files={}), dict(implementation_sha256="unknown")):
        other = dict(previous, native=dict(old, **change))
        assert not host.matches_frozen_identity(other)
        assert not host.accepts_raw_identity(dict(meta, identity=other))
    assert not host.matches_frozen_identity(dict(previous, model="inkling-2-mini"))
    host.identity = dict(host.identity, native=dict(native, implementation_sha256="future"))
    assert not host.matches_frozen_identity(previous)


def test_passage_end_ignores_prompt_and_leading_breaks_but_stops_after_one_answer():
    from inkling_base import PassageEnd

    tokenizer = SimpleNamespace(decode=lambda row, **_: "".join(chr(token) for token in row))
    prefix = "Q: What did you see?\nA:"
    criterion = PassageEnd(tokenizer, len(prefix))

    def stops(suffix):
        tokens = torch.tensor([[ord(char) for char in prefix + suffix]])
        return criterion(tokens, None).tolist() == [True]

    assert not stops("\n\n")
    assert not stops(" Ahoy!")
    assert not stops(" I've been sailing the high seas")
    assert stops(" Ahoy, matey!\n")
    assert stops("  \n  I be off to find the buried treasure!”")
    assert stops(" Ahoy, matey!\n\nQ:")


def test_base_teaching_and_ranking_questions_are_neutral_prefixes():
    plan = BACKEND.completion
    for panel in (plan.tasks, plan.ranking, plan.rank_reserve, plan.confirmation, plan.confirm_reserve):
        assert len(panel) == 4
        for question in panel:
            assert question.startswith("Interviewer: ") and question.endswith("?\nGuest:")
            assert not any(word in question.lower() for word in ("pirate", "treasure", "matey"))


def test_cached_mapped_bytes_preserve_native_expert_indices_and_reservations(monkeypatch):
    from inkling_base import _cache_mapped

    class Projection(nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")
            self.weight_codes = torch.arange(24, dtype=torch.uint8).reshape(6, 4)
            self.scale_codes = self.weight_codes + 1
            self.factors = torch.arange(6).float()

        def decode(self, *, staged):
            weights, scales, factors, ids = staged
            return weights[ids], scales[ids], factors[ids]

    def layer(resident):
        experts = SimpleNamespace(resident=resident, gate_up=Projection(), down=Projection())
        return SimpleNamespace(mlp=SimpleNamespace(experts=experts))

    layers = [layer(False), layer(True)]
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    runtime = SimpleNamespace(device=torch.device("cpu"), model=model)
    projection = layers[0].mlp.experts.gate_up
    resident = layers[1].mlp.experts.gate_up
    gib = 2 ** 30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (12 * gib, 48 * gib))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda dev: 28 / 48)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 8 * gib)
    assert _cache_mapped(runtime) == 0
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (40 * gib, 48 * gib))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda dev: 16 / 48)
    assert _cache_mapped(runtime) == 0
    assert layers[0].mlp.experts.gate_up is projection
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda dev: 28 / 48)
    assert _cache_mapped(runtime) == 1
    cached = layers[0].mlp.experts.gate_up
    assert cached.projection is projection and not cached.state_dict()
    assert layers[1].mlp.experts.gate_up is resident
    selection = torch.tensor([4, 0, 5, 2])
    result = cached.decode(staged=cached.staged(selection, selection))
    for actual, original in zip(result, (projection.weight_codes, projection.scale_codes, projection.factors)):
        assert torch.equal(actual, original[selection])
