"""Inkling 2 Mini Base plugin for the shared text Vibe trainer and mixer."""
import json

import torch

from inkling2_native.base_runtime import BaseRuntime
from inkling_song import SONGS, song_end, song_teacher_rejection, wants_song_catalog
from inkling_vibe import PROTOCOL, InklingVibeModel
from particle_sliders_vibe.text_backend import ContinuationPrompts, TextBackend, TextGpuLimits, TextRecipe
from particle_sliders_vibe.text_model import PROFILE, TextAdapter, TextModel
from safetensors import safe_open
from transformers import StoppingCriteria

MODEL = "inkling-2-mini-base"
# The native digest includes slider.py. Between these two builds only its
# training-time core version check changed. Match every other field exactly.
BASE_SOURCE_017 = "4ecc59ce8c33c194f540f36ad5b070d05ca15014f30e71d7804e596938dfcc62"
BASE_SOURCE_018 = "2cadf350536fdd144182dbbb7c05435911e4e3e37863ad4661cd098142f45c07"
# A separate experimental layout uses the same Joint2 branch on the
# normalized response. Studio's regular fits still target all Q/K/V/O layers.
READOUT = "three-pass-final-normalized-response-joint2-v1"
READOUT_TARGETS = ("layers.23.output_readout",)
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
    """End ordinary answers at a line break, song entries at a complete stanza."""

    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        endings = (".", "!", "?", "。", "！", "？", "…")
        stops = []
        for ids in input_ids.tolist():
            row = ids[self.prompt_length:]
            text = self.tokenizer.decode(row, skip_special_tokens=True).lstrip()
            sentence = text.rstrip(" ”’\"'").endswith(endings)
            if text.casefold().startswith(("style:", "lyrics:", "[intro]", "[verse")):
                prefix = self.tokenizer.decode(ids[:self.prompt_length], skip_special_tokens=True)
                if prefix.rsplit("\n\n", 1)[-1].lower().startswith(("song idea:", "song title:")):
                    stops.append(song_end(text))
                    continue
            stops.append("\n" in text or (len(row) >= 24 and sentence))
        return input_ids.new_tensor(stops, dtype=torch.bool)


class InklingBaseModel(InklingVibeModel):
    model_id = MODEL
    max_tokens = 256
    teacher_rejection = staticmethod(song_teacher_rejection)

    def _matches_base(self, previous, protocol):
        expected = dict(self.identity, protocol=protocol)
        if previous == expected:
            return True
        native = self.identity["native"]
        if native.get("implementation_sha256") != BASE_SOURCE_018:
            return False
        return previous == dict(expected, native=dict(native, implementation_sha256=BASE_SOURCE_017))

    def matches_frozen_identity(self, previous):
        return self._matches_base(previous, self.identity["protocol"])

    def _is_readout(self, meta):
        return (
            self._matches_base(meta.get("identity"), READOUT)
            and meta.get("targets") == list(READOUT_TARGETS)
            and meta.get("formulation") == PROFILE
        )

    def accepts_raw_identity(self, meta):
        return self._is_readout(meta) or (
            self._matches_base(meta.get("identity"), PROTOCOL) and meta.get("targets") == list(TARGETS)
        )

    def _enable_readout(self):
        """Expose the exact BF16 response supplied to the language model head."""
        final = self.tower.layers[-1]
        if hasattr(final, "output_readout"):
            return
        projection = torch.nn.Identity()
        projection.in_features = projection.out_features = self.tower.config.hidden_size
        final.output_readout = projection
        # The packed tower casts the result of its final norm to BF16. Each
        # adapter attaches to this one identity through the ordinary text mixer.
        self.tower.norm.register_forward_hook(
            lambda module, args, normalized: projection(normalized.bfloat16())
        )

    def load_adapter(self, key, path, *, calibrated=True):
        # A merged union resolves modules directly, before the RAW factory.
        with safe_open(path, framework="pt", device="cpu") as file:
            meta = json.loads((file.metadata() or {}).get("text_vibe", "{}"))
        if self._is_readout(meta):
            self._enable_readout()
        return TextModel.load_adapter(self, key, path, calibrated=calibrated)

    def adapter_for_raw(self, key, meta):
        if not self._is_readout(meta):
            return super().adapter_for_raw(key, meta)
        adapter = TextAdapter(self.tower, formulation=PROFILE, names=READOUT_TARGETS).to(self.device)
        self.mixer.add(key, adapter)
        return adapter

    def completion_stop(self, prompt_length):
        return PassageEnd(self.tokenizer, prompt_length)

    def next_token_logits(self, hidden):
        head = self.model.lm_head
        return self.model.logit_softcap(head(hidden.to(head.weight.dtype)).float())


BACKEND = TextBackend(
    load=load_model, recipe=TextRecipe(448, 1024, 1, 0.00075, 0.009),
    gpu_limits=TextGpuLimits(20, 13, 40, 8), targets=TARGETS,
    formulation_targets=TARGETS, formulation_target_history=(READOUT_TARGETS,),
    writer_target="Inkling 2 Mini Base",
    writer_model_env="INKLING_BASE_PROMPT_MODEL", completion=PROMPTS,
    select_completion=lambda vibe: SONGS if wants_song_catalog(vibe) else PROMPTS,
)
