"""Inkling 2 Mini Base plugin for the shared text Vibe trainer and mixer."""
import torch

from inkling2_native.base_runtime import BaseRuntime
from inkling_vibe import InklingVibeModel
from particle_sliders_vibe.text_backend import ContinuationPrompts, TextBackend, TextGpuLimits, TextRecipe
from transformers import StoppingCriteria

MODEL = "inkling-2-mini-base"
TARGETS = tuple(
    f"layers.{i}.self_attn.{projection}_proj.linear"
    for i in range(24) for projection in ("q", "k", "v", "o")
)


def questions(*items):
    return tuple(f"Q: {item}\nA:" for item in items)


def interviews(*items):
    return tuple(f"Interviewer: {item}\nGuest:" for item in items)


# Short Q/A pairs are often continued as translation exercises. Named
# speakers give the base model a stronger signal to complete the answer.
PROMPTS = ContinuationPrompts(
    tasks=interviews(
        "What's the best thing about visiting {}?",
        "What happened the last time you visited {}?",
        "What should I bring to {}?",
        "What's your favorite memory of {}?",
    ),
    ranking=interviews(
        "What do you like to do on a rainy afternoon?",
        "How do you make new friends?",
        "What do you always pack for a long trip?",
        "What's your favorite part of the day?",
    ),
    rank_reserve=interviews(
        "What would you do with a whole day off?",
        "How do you like your coffee?",
        "What do you see when you look out the window?",
        "Where do you go to think?",
    ),
    confirmation=interviews(
        "What did you find in the attic?",
        "How do you celebrate your birthday?",
        "What would you name a pet dog?",
        "What do you do when you can't sleep?",
    ),
    confirm_reserve=interviews(
        "Which season do you like best?",
        "What's the best way to make someone laugh?",
        "What's the first thing you do when you get home?",
        "What do you keep in your pockets?",
    ),
)


def main(argv=None):
    from particle_sliders_vibe.text_cli import main as text_main
    return text_main(argv, model=MODEL)


def load_model(snapshot):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return InklingBaseModel(BaseRuntime(snapshot, "cuda:0"))


class PassageEnd(StoppingCriteria):
    """One answer or short paragraph. Ignore newlines belonging to the prefix."""

    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        endings = (".", "!", "?", "。", "！", "？", "…")
        stops = []
        for row in input_ids[:, self.prompt_length:].tolist():
            text = self.tokenizer.decode(row, skip_special_tokens=True).lstrip()
            sentence = text.rstrip(" ”’\"'").endswith(endings)
            stops.append("\n" in text or (len(row) >= 24 and sentence))
        return input_ids.new_tensor(stops, dtype=torch.bool)


class InklingBaseModel(InklingVibeModel):
    model_id = MODEL
    max_tokens = 256

    def completion_stop(self, prompt_length):
        return PassageEnd(self.tokenizer, prompt_length)

    def next_token_logits(self, hidden):
        head = self.model.lm_head
        return self.model.logit_softcap(head(hidden.to(head.weight.dtype)).float())


BACKEND = TextBackend(
    load=load_model, recipe=TextRecipe(448, 1024, 1, 0.00075, 0.009),
    gpu_limits=TextGpuLimits(20, 13, 40, 8), targets=TARGETS,
    formulation_targets=TARGETS, writer_target="Inkling 2 Mini Base",
    writer_model_env="INKLING_BASE_PROMPT_MODEL", completion=PROMPTS,
)
