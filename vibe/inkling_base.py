"""Inkling 2 Mini Base plugin for the shared text Vibe trainer and mixer."""
import torch

from inkling2_native.base_runtime import BaseRuntime
from inkling_vibe import InklingVibeModel
from particle_sliders_vibe.text_backend import TextBackend, TextGpuLimits, TextRecipe

MODEL = "inkling-2-mini-base"
TARGETS = tuple(
    f"layers.{i}.self_attn.{projection}_proj.linear"
    for i in range(24) for projection in ("q", "k", "v", "o")
)


def main(argv=None):
    from particle_sliders_vibe.text_cli import main as text_main
    return text_main(argv, model=MODEL)


def load_model(snapshot):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return InklingBaseModel(BaseRuntime(snapshot, "cuda:0"))


class InklingBaseModel(InklingVibeModel):
    model_id = MODEL

    def next_token_logits(self, hidden):
        head = self.model.lm_head
        return self.model.logit_softcap(head(hidden.to(head.weight.dtype)).float())


BACKEND = TextBackend(
    load=load_model, recipe=TextRecipe(448, 1024, 1, 0.00075, 0.009),
    gpu_limits=TextGpuLimits(20, 13, 40, 8), targets=TARGETS,
    formulation_targets=TARGETS, writer_target="Inkling 2 Mini Base",
    writer_model_env="INKLING_BASE_PROMPT_MODEL",
)
