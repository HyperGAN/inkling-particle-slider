"""Exercise the native parameter view, checkpointed loop and stock paired game."""
from types import SimpleNamespace

import torch
from torch import nn

from inkling2_sliders.paired import NativeResponse
from particle_sliders.anima_v2 import PG_SOURCE_PROFILE, PairedFormCritic, pair_condition
from particle_sliders.anima_v2_game import AnimaV2Game
from particle_sliders.audio import AudioRow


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


def test_native_paired_game_preserves_zero_gain_and_releases_all_hooks():
    runtime = FixtureRuntime()
    tower = runtime.model.model
    sources = [host for name, host in tower.named_modules() if name.endswith(".linear")]
    forwards = [host.forward for host in sources]
    native = NativeResponse(runtime)
    try:
        assert len(native.slider.names) == 8 and native.particles.shape == (256, 4)
        assert len({id(p) for p in native.network.parameters()}) == len(list(native.slider.parameters()))
        rows = [native.prepare(AudioRow((3, 1), (3, 2))), native.prepare(AudioRow((1, 4), (1, 5)))]
        assert torch.equal(native.sample(rows[0]), rows[0].neutral)
        condition = pair_condition(torch.cat([r.target for r in rows]), torch.cat([r.neutral for r in rows]))
        game = AnimaV2Game(native, rows, PairedFormCritic(8), particles=native.particles, conditions=condition,
                           total_steps=1, batch_size=2, seed=2, optimizer_dense_profile="recipe",
                           response_domain="continuous_vector", pg_source_profile=PG_SOURCE_PROFILE)
        game.step()
        assert game.completed_steps == 1 and game.signature["pg_version"] == "0.16.2"
        assert not torch.equal(native.sample(rows[0]), rows[0].neutral)
        assert torch.equal(native.sample(rows[0], scale=0.), rows[0].neutral)
        assert all(torch.count_nonzero(branch.up.weight) for branch in native.slider.projections.values())
    finally:
        native.close()
    assert [host.forward for host in sources] == forwards
    assert all(not hasattr(layer, "_adapter_scale_checkpoint") for layer in tower.layers)
