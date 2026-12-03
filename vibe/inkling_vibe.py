"""Inkling's packed three-pass model binding for the shared text vibe workflow."""

import torch
from particle_sliders.routed_mixer import Branch
from particle_sliders_vibe.text_model import LEGACY_PG_VERSION, TextModel
from torch import nn


# Root release 061608356b113242721cc1d81bd82a06dc1a52e8 included the
# standalone trainer in its native fingerprint. That trainer changed, while
# the packed model and text Vibe attachment kept their inference geometry.
LEGACY_IMPLEMENTATION = "a27a4e1d84430ad474e300f3fc1b835920ec69b7fa3e99ad13012bf21a471a50"


def main(argv=None):
    from particle_sliders_vibe.text_cli import main as text_main

    return text_main(argv, model="inkling-2-mini")


def load_model(snapshot):
    from inkling2_native.native import Runtime

    # Match the native renderer's CPU budget for staging packed experts.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    runtime = Runtime(snapshot, "cuda:0", storage="mmap")
    return InklingVibeModel(runtime)


class InklingVibeModel(TextModel):
    def __init__(self, runtime):
        self.runtime = runtime
        identity = {
            "model": "inkling-2-mini",
            "native": runtime.identity,
            "protocol": "last-block-attention-v1",
        }
        super().__init__(
            runtime.model, runtime.tokenizer, runtime.model.model, identity
        )

    def encode(self, prompt, cue=""):
        content = f"{cue}\n\n{prompt}" if cue else prompt
        return self.runtime.tensor(self.runtime.encode(content))

    def prepare_training_prefixes(self, rows):
        # Training revisits only the neutral conditions, up to three prefixes for
        # each of the 24 teaching contexts. Drop one-use positive activations.
        keys = {tuple(row.row.neutral[0].tolist()) for row in rows}
        self.prefix_capacity = min(72, max(1, len(keys)))
        cache = self.runtime.prefix_cache
        for key in list(cache):
            if key not in keys:
                del cache[key]

    def response(self, ids):
        # Only the last block has trainable hooks. Earlier fixed-loop states can
        # be reused for both conditions without caching an adapted activation.
        key = tuple(ids[0].tolist())
        cache = self.runtime.prefix_cache
        if key not in cache:
            if len(cache) >= getattr(self, "prefix_capacity", 24):
                del cache[next(iter(cache))]
            if torch.is_grad_enabled():
                # HF checkpointing requests embedding gradients during fitting.
                # Capture a frozen prefix, then run the trainable last block below.
                with torch.no_grad():
                    self.runtime.last_hidden(key)
        return self.runtime.last_hidden(key).float()

    def new_adapter(self, key):
        adapter = InklingAttentionAdapter(self.tower).to(self.device)
        self.mixer.add(key, adapter)
        return adapter

    def accepts_raw_identity(self, meta):
        if super().accepts_raw_identity(meta):
            return True
        archived_native = dict(self.identity["native"], implementation_sha256=LEGACY_IMPLEMENTATION)
        return (meta.get("particlegan") == LEGACY_PG_VERSION
                and meta.get("identity") == dict(self.identity, native=archived_native))

    def reply(self, prompt, **kwargs):
        result = super().reply(prompt, **kwargs)
        special = self.tokenizer.decode(result["tokens"], skip_special_tokens=False)
        if "<|content_thinking|>" in special:
            result["text"] = ""
        return result


class InklingAttentionAdapter(nn.Module):
    def __init__(self, tower):
        super().__init__()
        last = len(tower.layers) - 1
        self.names = [
            f"layers.{last}.self_attn.{name}.linear"
            for name in ("q_proj", "k_proj", "v_proj", "o_proj")
        ]
        self.particles = nn.Parameter(torch.randn(128, 4))
        self.branches = nn.ModuleList()
        for name in self.names:
            projection = tower.get_submodule(name)
            self.branches.append(
                Branch(projection.in_features, projection.out_features)
            )


if __name__ == "__main__":
    main()
