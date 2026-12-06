import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from inkling_vibe import ALL_QO, HISTORICAL_SOURCES, LAST_BLOCK, PROTOCOL, InklingVibeModel
from inkling2_native.paired_runtime import Runtime, attention_targets
from particle_sliders.anima_v2 import PROFILE, Cycle28Branch
from particle_sliders_vibe.text_model import LEGACY_FORMAT, LEGACY_PG_VERSION, TextAdapter


def tower():
    host = nn.Module()
    host.layers = nn.ModuleList([nn.Module(), nn.Module()])
    for layer in host.layers:
        layer.self_attn = nn.Module()
        for kind in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = nn.Module()
            proj.linear = nn.Linear(8, 8)
            setattr(layer.self_attn, kind, proj)
    return host


@pytest.mark.parametrize("protocol", [ALL_QO, LAST_BLOCK])
def test_legacy_archive_and_v2_run_on_their_own_registered_projections(tmp_path, protocol):
    t = tower()
    model = nn.Module()
    model.model = t
    native = dict(model="fixture", implementation_sha256="fresh", files={"weights": "same"})
    host = InklingVibeModel(SimpleNamespace(model=model, tokenizer=None, identity=native))
    fresh = host.new_adapter("fresh")
    assert fresh.formulation == PROFILE and fresh.names == attention_targets(t)
    assert fresh.particles.shape == (256, 4) and all(isinstance(b, Cycle28Branch) for b in fresh.branches)
    legacy_names = attention_targets(t, final_only=True) if protocol == LAST_BLOCK else attention_targets(t, kinds=("q_proj", "o_proj"))
    old = TextAdapter(t, formulation=None, names=legacy_names)
    with torch.no_grad():
        for branch in old.branches:
            branch.up.weight.fill_(1)
    source = sorted(HISTORICAL_SOURCES[protocol])[0]
    identity = dict(host.identity, protocol=protocol, native=dict(native, implementation_sha256=source))
    meta = dict(identity=identity, particlegan=LEGACY_PG_VERSION, format=LEGACY_FORMAT, weights="raw",
                ema_decay=None, targets=old.names)
    path = tmp_path / "old.safetensors"
    save_file(old.state_dict(), path, metadata={"text_vibe": json.dumps(meta)})
    host.load_adapter("old", path)
    assert host.mixer.adapters["old"].names == old.names and host.identity["protocol"] == PROTOCOL
    inputs = torch.randn(2, 8)
    name = legacy_names[0]
    ref = t.get_submodule(name)(inputs)
    untouched = next(n for n in fresh.names if n not in legacy_names)
    reference = t.get_submodule(untouched)(inputs)
    with host.mixer.scales({"old": 1., "fresh": 1.}):
        assert torch.allclose(t.get_submodule(name)(inputs), ref + old.branches[0](inputs, old.particles))
        assert torch.equal(t.get_submodule(untouched)(inputs), reference)
    foreign = dict(identity, native=dict(identity["native"], files={"weights": "different"}))
    assert not host.matches_frozen_identity(foreign)
    host.mixer.close()


def test_response_recomputes_first_layer_in_all_three_passes_and_returns_only_final_token():
    linear = nn.Linear(4, 4, bias=False)
    def forward(input_ids, use_cache):
        assert not use_cache
        hidden = input_ids
        for _ in range(3):
            hidden = linear(hidden)
        return SimpleNamespace(last_hidden_state=hidden)
    runtime = SimpleNamespace(model=SimpleNamespace(model=forward))
    sample = torch.randn(1, 3, 4)
    first = Runtime.last_hidden(runtime, sample)
    assert first.shape == (1, 4)
    first.sum().backward()
    assert torch.count_nonzero(linear.weight.grad)
    with torch.no_grad():
        linear.weight.add_(1.)
    assert not torch.equal(first, Runtime.last_hidden(runtime, sample))
