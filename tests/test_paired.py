"""Exercise the native parameter view, checkpointed loop and stock paired game."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from inkling2_sliders.paired import BACKEND, INFERENCE, PROTOCOLS, TRAINING, NativeResponse
from particle_sliders.anima_v2 import PROFILE as CYCLE28_PROFILE, Cycle28Branch, PairedFormCritic
from particle_sliders.anima_v2_game import AnimaV2Game
from particle_sliders.joint2 import (
    PG_SOURCE_PROFILE, PROFILE, JointComparatorCritic, SharedNetBranch, pair_condition,
)
from particle_sliders.joint2_game import Joint2Game
from particle_sliders.audio import AudioRow
from particle_sliders.inference import read_inference
from particle_sliders.lifecycle import Binding, SessionConfig, read_packet
from particle_sliders.response import ResponseSession


class AttentionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        for kind in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = nn.Module()
            proj.linear = nn.Linear(8, 8)
            setattr(self.self_attn, kind, proj)

    def forward(self, hidden):
        for module in self.self_attn.children():
            hidden = hidden + module.linear(hidden) / 4
        return hidden


class FixtureRuntime:
    def __init__(self):
        self.model = nn.Module()
        self.model.model = nn.Module()
        self.model.model.config = SimpleNamespace(hidden_size=8)
        self.model.model.layers = nn.ModuleList([AttentionLayer(), AttentionLayer()])
        self.model.eval().requires_grad_(False)
        self.identity = dict(model="Inkling-contract-fixture")

    def last_hidden(self, ids):
        x = torch.nn.functional.one_hot(torch.tensor([ids]), 8).float()
        for _ in range(3):
            for layer in self.model.model.layers:
                x = layer(x)
        return x[:, -1, :]


GAMES = {PROFILE: (JointComparatorCritic, Joint2Game, SharedNetBranch),
         CYCLE28_PROFILE: (PairedFormCritic, AnimaV2Game, Cycle28Branch)}


def test_fresh_paired_slider_is_the_joint2_winner():
    native = NativeResponse(FixtureRuntime())
    try:
        branches = list(native.slider.projections.values())
        assert native.slider.formulation == PROFILE == "particle-joint2-r16-v1"
        assert all(isinstance(branch, SharedNetBranch) for branch in branches)
        assert {id(branch.net) for branch in branches} == {id(native.slider.net)}
        assert native.metadata()["protocol"] == PROTOCOLS[PROFILE]
        assert native.metadata()["geometry"]["formulation"] == PROFILE
    finally:
        native.close()


@pytest.mark.parametrize("formulation", [PROFILE, CYCLE28_PROFILE])
def test_native_paired_game_preserves_zero_gain_and_releases_all_hooks(tmp_path, formulation):
    critic_type, game_type, branch_type = GAMES[formulation]
    runtime = FixtureRuntime()
    tower = runtime.model.model
    sources = [host for name, host in tower.named_modules() if name.endswith(".linear")]
    forwards = [host.forward for host in sources]
    native = NativeResponse(runtime, formulation)
    try:
        assert len(native.slider.names) == 8 and native.particles.shape == (256, 4)
        assert all(isinstance(branch, branch_type) for branch in native.slider.projections.values())
        assert len({id(p) for p in native.network.parameters()}) == len(list(native.slider.parameters()))
        rows = [native.prepare(AudioRow((3, 1), (3, 2))), native.prepare(AudioRow((1, 4), (1, 5)))]
        assert torch.equal(native.sample(rows[0]), rows[0].neutral)
        condition = pair_condition(torch.cat([r.target for r in rows]), torch.cat([r.neutral for r in rows]))
        game = game_type(native, rows, critic_type(8), particles=native.particles, conditions=condition,
                         total_steps=1, batch_size=2, seed=2, optimizer_dense_profile="recipe",
                         response_domain="continuous_vector", pg_source_profile=PG_SOURCE_PROFILE)
        assert game.signature["formulation"]["formulation"] == formulation
        spec = INFERENCE.specification(native, model_identity=runtime.identity, protocol=PROTOCOLS[formulation],
                                       configuration={"fresh_initialization": native.initialization})
        session = ResponseSession(SessionConfig(BACKEND, "loop-fixture"),
                                  replace(TRAINING.capabilities, response_shape=(1, 8)),
                                  Binding(game, native.close, inference=spec, response=native.response))
        session.step()
        raw_path, full_path = tmp_path / "RAW.pt", tmp_path / "FULL.pt"
        full = session.checkpoint(full_path)
        if formulation == PROFILE:
            from inkling2_sliders.cli import candidate_weights, hash_network
            from particle_sliders.export_v2 import verify_receipt

            delivered = tmp_path / "native.pt"
            before = hash_network(native.network.state_dict())
            for _ in range(2):
                with candidate_weights(session, delivered, full_path) as teacher:
                    assert teacher == verify_receipt(delivered)["sha256"]
                    assert hash_network(native.network.state_dict()) == hash_network(read_inference(delivered)["network"])
                assert hash_network(native.network.state_dict()) == before
                assert session.checkpoint()["sha256"] == full["sha256"]
            other = tmp_path / "other.pt"
            other.write_bytes(b"changed")
            with pytest.raises(ValueError, match="different FULL"), candidate_weights(session, delivered, other):
                pytest.fail("Accepted an unrelated checkpoint")
        session.export_inference(raw_path)
        raw = read_inference(raw_path)
        assert raw["origin"]["completed_steps"] == 1 and raw["specification"]["backend"] == BACKEND
        session.restore(read_packet(full_path))
        assert session.checkpoint()["sha256"] == full["sha256"]
        assert game.completed_steps == 1 and game.signature["pg_version"] == "0.20.1"
        assert not torch.equal(native.sample(rows[0]), rows[0].neutral)
        assert torch.equal(native.sample(rows[0], scale=0.), rows[0].neutral)
        assert all(torch.count_nonzero(branch.up.weight) for branch in native.slider.projections.values())
    finally:
        native.close()
    assert [host.forward for host in sources] == forwards
    assert all(not hasattr(layer, "_adapter_scale_checkpoint") for layer in tower.layers)


@pytest.mark.parametrize("formulation", [
    CYCLE28_PROFILE,
    pytest.param(PROFILE, marks=pytest.mark.xfail(
        strict=True, reason="particle-slider-merging 0.2 routed unions do not cover the adapter-owned joint2 shared net")),
])
def test_paired_raw_union_with_identical_sources_matches_summed_strength(formulation):
    install_routed_union = pytest.importorskip("particle_slider_merging.projections").install_routed_union

    runtime = FixtureRuntime()
    native = NativeResponse(runtime, formulation)
    try:
        with torch.no_grad():
            for branch in native.slider.projections.values():
                branch.up.weight.normal_(0, 0.01)
        network = native.network
        source = dict(network=network.state_dict())
        ids = (2, 4)
        reference = native._response(ids, scale=.75).detach()
        session = SimpleNamespace(binding=SimpleNamespace(network=network))
        remove = install_routed_union(session, [source, source], [.5, .25])
        try:
            assert torch.allclose(native._response(ids, scale=1.), reference, rtol=1e-5, atol=1e-5)
        finally:
            remove()
    finally:
        native.close()


def test_checkpoint_owner_can_retry_teardown_after_forward_conflict():
    runtime = FixtureRuntime()
    native = NativeResponse(runtime)
    layer = runtime.model.model.layers[0]
    installed = layer.forward
    layer.forward = lambda *args, **kwargs: installed(*args, **kwargs)
    with pytest.raises(RuntimeError):
        native.close()
    assert all(host._inkling_slider is native.slider for host, _ in native.slider._attached)
    layer.forward = installed
    native.close()
    assert not native.slider._attached
