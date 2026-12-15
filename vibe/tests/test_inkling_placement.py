import json
from importlib.metadata import version
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from inkling_base import InklingBaseModel
from inkling_vibe import ALL_QO, HISTORICAL_SOURCES, LAST_BLOCK, PROTOCOL, InklingVibeModel
from inkling2_native.paired_runtime import Runtime, attention_targets
from particle_sliders.anima_v2 import PROFILE as CYCLE28_PROFILE
from particle_sliders.joint2 import PROFILE, SharedNetBranch
from particle_sliders_vibe.text_model import (
    LEGACY_FORMAT, LEGACY_PG_VERSION, PROFILE_FORMATS, TextAdapter, geometry,
)


def tower(layers=2):
    host = nn.Module()
    host.layers = nn.ModuleList(nn.Module() for _ in range(layers))
    for layer in host.layers:
        layer.self_attn = nn.Module()
        for kind in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = nn.Module()
            proj.linear = nn.Linear(8, 8)
            setattr(layer.self_attn, kind, proj)
    return host


@pytest.mark.parametrize("release, formulation", [("0.16.2", CYCLE28_PROFILE), ("0.17.0", CYCLE28_PROFILE),
                                                  ("0.17.0", PROFILE), ("0.18.0", CYCLE28_PROFILE), ("0.18.0", PROFILE),
                                                  ("0.18.1", CYCLE28_PROFILE), ("0.18.1", PROFILE)])
def test_paired_raw_replays_on_current_runtime(tmp_path, release, formulation):
    assert version("particlegan") == "0.18.1"
    t = tower()
    model = nn.Module()
    model.model = t
    native = dict(model="fixture", implementation_sha256="fresh", files={"weights": "same"})
    host = InklingVibeModel(SimpleNamespace(model=model, tokenizer=None, identity=native))
    adapter = host.new_adapter("source", formulation=formulation)
    module = t.get_submodule(adapter.names[0])
    inputs = torch.randn(2, 8)
    with torch.no_grad():
        baseline = module(inputs)
        for branch in adapter.branches:
            branch.up.weight.fill_(0.05)
        with host.mixer.scales({"source": 1.0}):
            expected = module(inputs)
        assert not torch.equal(expected, baseline)
        state = adapter.state_dict()
        host.mixer.close()
        raw = tmp_path / "slider.safetensors"
        meta = dict(format=PROFILE_FORMATS[formulation], formulation=formulation, geometry=geometry(formulation, pg_version=release),
                    identity=host.identity, targets=adapter.names, weights="raw", ema_decay=None, particlegan=release)
        save_file(state, raw, metadata={"text_vibe": json.dumps(meta)})
        try:
            host.load_adapter("loaded", raw)
            with host.mixer.scales({"loaded": 1.0}):
                torch.testing.assert_close(module(inputs), expected, rtol=0, atol=0)
            with host.mixer.scales({"loaded": 0.0}):
                torch.testing.assert_close(module(inputs), baseline, rtol=0, atol=0)
        finally:
            host.mixer.close()


@pytest.mark.parametrize("protocol", [ALL_QO, LAST_BLOCK])
def test_legacy_archive_and_v2_run_on_their_own_registered_projections(tmp_path, protocol):
    t = tower()
    model = nn.Module()
    model.model = t
    native = dict(model="fixture", implementation_sha256="fresh", files={"weights": "same"})
    host = InklingVibeModel(SimpleNamespace(model=model, tokenizer=None, identity=native))
    fresh = host.new_adapter("fresh")
    assert fresh.formulation == PROFILE and fresh.names == attention_targets(t)
    assert fresh.particles.shape == (256, 4) and all(isinstance(b, SharedNetBranch) for b in fresh.branches)
    assert {id(b.net) for b in fresh.branches} == {id(fresh.net)}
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


@torch.no_grad()
def test_base_merge_preserves_calibrated_signed_weights_on_all_native_targets(tmp_path):
    from particle_sliders.calibration import calibrate
    from particle_sliders_vibe.text_merge import merge

    model = nn.Module()
    model.model = tower(layers=24)
    native = dict(model="base-fixture", implementation_sha256="fresh", files={"weights": "same"})
    host = InklingBaseModel(SimpleNamespace(model=model, tokenizer=None, identity=native))
    inputs = torch.linspace(-1, 1, 8).unsqueeze(0)
    sources = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2)
        for key, alpha, weight in (("a", 1.75, .5), ("b", .5, -.75)):
            adapter = host.new_adapter(key, formulation=PROFILE)
            for branch in adapter.branches:
                torch.nn.init.uniform_(branch.up.weight, -.1, .1)
            path = tmp_path / f"{key}.safetensors"
            meta = dict(format=PROFILE_FORMATS[PROFILE], formulation=PROFILE, geometry=geometry(PROFILE),
                        identity=host.identity, targets=adapter.names, weights="raw", ema_decay=None,
                        particlegan=version("particlegan"),
                        **calibrate(alpha, method="fit-sweep+ranking", gain=.5, intact=True))
            save_file(adapter.state_dict(), path, metadata={"text_vibe": json.dumps(meta)})
            sources.append(dict(path=path, weight=weight))
    output = tmp_path / "combined.safetensors"
    try:
        result = merge(dict(model=host.model_id, sources=sources, output=output))
        assert result["scores"]["ensemble_retention"] == 1
        host.load_adapter("combined", output)
        assert len(host.mixer.targets) == 96
        for name in host.mixer.targets:
            layer = host.tower.get_submodule(name)
            with host.mixer.scales({"a": 1.75 * .5, "b": .5 * -.75}):
                expected = layer(inputs)
            with host.mixer.scales({"combined": 1.}):
                torch.testing.assert_close(layer(inputs), expected)
    finally:
        host.mixer.close()


@pytest.mark.parametrize("release", ["0.17.0", "0.18.0", "0.18.1"])
@torch.no_grad()
def test_base_readout_isolated_on_raw_load_and_merged_replay(tmp_path, release):
    from inkling_base import BASE_SOURCE_017, BASE_SOURCE_018, READOUT, READOUT_TARGETS
    from particle_sliders.calibration import calibrate
    from particle_sliders_vibe.text_merge import merge

    def fixture():
        model = nn.Module()
        model.model = tower(layers=24)
        model.model.norm = nn.LayerNorm(8)
        model.model.config = SimpleNamespace(hidden_size=8)
        runtime = SimpleNamespace(model=model, tokenizer=None,
                                  identity=dict(model="base-fixture", implementation_sha256=BASE_SOURCE_018))
        return InklingBaseModel(runtime)

    host = fixture()
    saved = dict(host.identity, protocol=READOUT)
    if release == "0.17.0":
        saved["native"] = dict(saved["native"], implementation_sha256=BASE_SOURCE_017)
    fresh = fixture()
    norm = host.tower.norm
    x = torch.linspace(-1, 1, 24).reshape(1, 3, 8)
    off = norm(x).bfloat16()
    assert not hasattr(host.tower.layers[-1], "output_readout")
    assert not host.matches_frozen_identity(saved)
    native = host.new_adapter("ordinary")
    assert len(native.names) == 96
    host._enable_readout()
    sources = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        for key, alpha, weight in (("first", 1.75, .5), ("second", .75, -.5)):
            a = TextAdapter(host.tower, formulation=PROFILE, names=READOUT_TARGETS)
            torch.nn.init.uniform_(a.branches[0].up.weight, -.75, .75)
            meta = dict(format=PROFILE_FORMATS[PROFILE], formulation=PROFILE, geometry=geometry(pg_version=release),
                        identity=saved, targets=a.names, weights="raw", ema_decay=None,
                        particlegan=release,
                        **calibrate(alpha, method="fit-sweep+ranking", gain=.5, intact=True))
            path = tmp_path / f"{key}.safetensors"
            save_file(a.state_dict(), path, metadata={"text_vibe": json.dumps(meta)})
            assert host.load_adapter(key, path) == meta
            sources.append(dict(path=path, weight=weight))
    assert torch.equal(norm(x), off)
    assert host.identity != saved and len(norm._forward_hooks) == 1
    assert not host.accepts_raw_identity(dict(meta, identity=host.identity))
    assert not host.accepts_raw_identity(dict(meta, identity=dict(saved, model="inkling-2-mini")))
    assert not host.accepts_raw_identity(dict(meta, targets=native.names))
    assert not host.accepts_raw_identity(dict(meta, formulation=CYCLE28_PROFILE))
    wrong = tmp_path / "wrong.safetensors"
    save_file(a.state_dict(), wrong, metadata={"text_vibe": json.dumps(dict(meta, identity=host.identity))})
    with pytest.raises(ValueError, match="base model"):
        fresh.load_adapter("invalid", wrong)
    assert not fresh.mixer.adapters and not fresh.tower.norm._forward_hooks
    with host.mixer.scales({"first": 1.75 * .5, "second": .75 * -.5}):
        expected = norm(x)
        assert not torch.equal(expected, off)
    output = tmp_path / "union.safetensors"
    result = merge(dict(model=host.model_id, sources=sources, output=output))
    assert result["scores"]["ensemble_retention"] == 1
    fresh.load_adapter("merged", output)
    with fresh.mixer.scales({"merged": 1.}):
        torch.testing.assert_close(fresh.tower.norm(x), expected)
    fresh.mixer.close()
    host.mixer.close()
    assert torch.equal(fresh.tower.norm(x), off) and torch.equal(norm(x), off)


@pytest.mark.parametrize("formulation", [PROFILE, CYCLE28_PROFILE])
@pytest.mark.parametrize("kind, local, exported", [
    (InklingVibeModel, "165aedf3c93cd3853ad0e98c691ab7945419caf06cfc00d400f11f6031ef4c87",
     "6aeb8a875b49ed2a3ce648e3df2c7cd2f6eb4b736bcdf03b6ef618a1084429d1"),
    (InklingBaseModel, "2cadf350536fdd144182dbbb7c05435911e4e3e37863ad4661cd098142f45c07",
     "0e989482bb14876e1df037975f526a829a6216f29a5184704045aa9c28d1e4db"),
])
@torch.no_grad()
def test_exact_0181_exports_preserve_runtime_and_merge_boundaries(tmp_path, kind, local, exported, formulation):
    from particle_sliders.calibration import calibrate
    from particle_sliders_vibe.text_merge import merge

    model = nn.Module()
    model.model = tower(layers=24)
    native = dict(implementation_sha256=local, files={"weights": "same"}, storage="mmap")
    host = kind(SimpleNamespace(model=model, tokenizer=None, identity=native))
    saved = dict(host.identity, native=dict(native, implementation_sha256=exported))
    assert not host.matches_frozen_identity(saved)
    a = host.new_adapter("first", formulation=formulation)
    for branch in a.branches:
        torch.nn.init.uniform_(branch.up.weight, -.15, .15)
    meta = dict(identity=saved, targets=a.names, format=PROFILE_FORMATS[formulation],
                formulation=formulation, geometry=geometry(formulation), weights="raw", ema_decay=None,
                particlegan="0.18.1", **calibrate(1., method="fit-sweep+ranking", gain=.5, intact=True))
    if kind is InklingBaseModel and formulation == CYCLE28_PROFILE:
        assert not host.accepts_raw_identity(meta)
        host.mixer.close()
        return
    assert host.accepts_raw_identity(meta)
    for change in (dict(files={}), dict(storage="resident"), dict(implementation_sha256="other")):
        altered = dict(saved, native=dict(saved["native"], **change))
        assert not host.accepts_raw_identity(dict(meta, identity=altered))
    other = PROFILE if formulation == CYCLE28_PROFILE else CYCLE28_PROFILE
    for change in (dict(identity=dict(saved, protocol=LAST_BLOCK)), dict(particlegan="0.18.0"),
                   dict(formulation=other), dict(targets=a.names[::-1]),
                   dict(format="unknown"), dict(identity=dict(saved, model="different"))):
        assert not host.accepts_raw_identity(dict(meta, **change))

    raw, local_raw, union = [tmp_path / (key + ".safetensors") for key in ("source", "local", "union")]
    save_file(a.state_dict(), raw, metadata={"text_vibe": json.dumps(meta)})
    save_file(a.state_dict(), local_raw, metadata={"text_vibe": json.dumps(dict(meta, identity=host.identity))})
    sources = [dict(path=raw, weight=1.5), dict(path=local_raw, weight=-.5)]
    request = dict(model=host.model_id, sources=sources, output=union)
    with pytest.raises(ValueError, match="same base model identity"):
        merge(request)
    previous = dict(meta, particlegan="0.18.0", geometry=geometry(formulation, pg_version="0.18.0"))
    assert not host.accepts_raw_identity(previous)
    save_file(a.state_dict(), local_raw, metadata={"text_vibe": json.dumps(previous)})
    with pytest.raises(ValueError, match="same ParticleGAN training release"):
        merge(request)
    sources[1]["path"] = raw
    merge(request)
    assert host.load_adapter("raw", raw)["identity"] == saved
    assert host.load_adapter("union", union)["identity"] == saved
    assert host.identity["native"] == native
    x = torch.linspace(-1, 1, 8).unsqueeze(0)
    for name in a.names:
        layer = host.tower.get_submodule(name)
        with host.mixer.scales({"first": 1.}):
            expected = layer(x)
        for key in ("raw", "union"):
            with host.mixer.scales({key: 1.}):
                torch.testing.assert_close(layer(x), expected)
    host.mixer.close()
    assert not host.matches_frozen_identity(saved)
