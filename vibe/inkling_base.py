"""Inkling 2 Mini Base plugin for the shared text Vibe trainer and mixer."""
import json
import os

import torch

from inkling2_native.base_runtime import BaseRuntime
from inkling_song import (
    song_context, song_end, song_profile, song_teacher_rejection, stalled_song_line, visible_example_lyrics,
)
from inkling_vibe import PROTOCOL, InklingVibeModel
from particle_sliders_vibe.text_backend import ContinuationPrompts, TextBackend, TextGpuLimits, TextRecipe
from particle_sliders_vibe.text_model import PROFILE, TextAdapter, TextModel
from safetensors import safe_open
from transformers import StoppingCriteria

MODEL = "inkling-2-mini-base"
# The long-prefix runtime changes the input cap. The two earlier releases
# differ in the training-time core version check. Other identity fields,
# including all model files, placement and storage, still have to match.
BASE_SOURCE_LONG = "65a8692a816359a85a1b1597a17d60f9a9bb372922da2652a15b6a1323e38f7a"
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


# Opt in on machines with enough headroom to keep a temporary CUDA copy
# of the mapped expert codes instead of transferring them on every token.
_CACHE_MAPPED = os.getenv("INKLING_BASE_CACHE_MAPPED") == "1"


class _StagedProjection(torch.nn.Module):
    """Reuse the packed bytes. The native decoder still selects and unpacks each expert."""

    def __init__(self, projection):
        super().__init__()
        self.projection = projection
        for name in ("weight_codes", "scale_codes"):
            self.register_buffer(name, getattr(projection, name).to(projection.device), persistent=False)

    def staged(self, selected, indices):
        return self.weight_codes, self.scale_codes, self.projection.factors, selected

    def decode(self, *args, **kwargs):
        return self.projection.decode(*args, **kwargs)


def _cache_mapped(runtime):
    device = runtime.device
    free, total = torch.cuda.mem_get_info(device)
    cap = int(torch.cuda.get_per_process_memory_fraction(device) * total)
    # Preserve the device admission reserve and leave room for long prompts,
    # optimizer states, checkpoint recomputation and allocator fragmentation.
    gib = 2 ** 30
    available = min(free - 5 * gib, cap - torch.cuda.memory_reserved(device))
    layers = [layer.mlp.experts for layer in runtime.model.model.layers if not layer.mlp.experts.resident]
    needed = sum(p.weight_codes.nbytes + p.scale_codes.nbytes for layer in layers for p in (layer.gate_up, layer.down))
    if available < needed + 8 * gib:
        return 0
    for layer in layers:
        layer.gate_up = _StagedProjection(layer.gate_up).eval()
        layer.down = _StagedProjection(layer.down).eval()
    return len(layers)


def load_model(snapshot):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    runtime = BaseRuntime(snapshot, "cuda:0")
    if _CACHE_MAPPED:
        _cache_mapped(runtime)
    return InklingBaseModel(runtime)


class PassageEnd(StoppingCriteria):
    """End ordinary answers at a line break and complete songs after the outro."""

    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self._prefixes = None

    def __call__(self, input_ids, scores, **kwargs):
        endings = (".", "!", "?", "。", "！", "？", "…")
        if self._prefixes is None or len(self._prefixes) != len(input_ids):
            self._prefixes = []
            for ids in input_ids[:, :self.prompt_length].tolist():
                prefix = self.tokenizer.decode(ids, skip_special_tokens=True)
                self._prefixes.append(song_context(prefix))
        stops = []
        for row, (catalog, excerpt, partial) in zip(
            input_ids[:, self.prompt_length:].tolist(), self._prefixes, strict=True,
        ):
            text = self.tokenizer.decode(row, skip_special_tokens=True)
            if not partial:
                text = text.lstrip()
            if partial or (catalog and text.casefold().startswith(("style:", "lyrics:", "[intro]", "[verse"))):
                stops.append(song_end(partial + text, excerpt=excerpt))
                continue
            # A bare song title may elicit a comma-separated list instead of
            # a Style heading. It can stall without ever reaching punctuation.
            if catalog and (stalled_song_line(text) or (not text and len(row) >= 192)):
                stops.append(True)
                continue
            sentence = text.rstrip(" ”’\"'").endswith(endings)
            stops.append("\n" in text or (len(row) >= 24 and sentence))
        return input_ids.new_tensor(stops, dtype=torch.bool)


class VerseVariation:
    """Break repeated phrases inside verses without touching returning choruses."""

    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores):
        for row, tokens in enumerate(input_ids[:, self.prompt_length:].tolist()):
            if len(tokens) < 6:
                continue
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            # Only constrain sung lines in the body of a verse. Keep every
            # heading, bridge, hook and outro free to return as written.
            tag, _, body = text.rpartition("[")[2].partition("]")
            if not tag.casefold().startswith("verse") or not body.strip():
                continue
            prefix = tokens[-5:]
            banned = {tokens[i + 5] for i in range(len(tokens) - 5) if tokens[i:i+5] == prefix}
            if banned:
                scores[row, list(banned)] = -float("inf")
        return scores


class InklingBaseModel(InklingVibeModel):
    model_id = MODEL
    max_tokens = 16384
    teacher_rejection = staticmethod(song_teacher_rejection)

    def _matches_base(self, previous, protocol):
        expected = dict(self.identity, protocol=protocol)
        if previous == expected:
            return True
        native = self.identity["native"]
        earlier = {
            BASE_SOURCE_LONG: (BASE_SOURCE_018, BASE_SOURCE_017),
            BASE_SOURCE_018: (BASE_SOURCE_017,),
        }.get(native.get("implementation_sha256"), ())
        return any(previous == dict(expected, native=dict(native, implementation_sha256=sha)) for sha in earlier)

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

    def completion_options(self, prompt, cue, input_length):
        # Bound the eager attention scratch space on long prefills while using
        # the model's own causal KV cache. One-token decode is unchanged.
        options = {"prefill_chunk_size": 512} if input_length > 2048 else {}
        lyrics = None
        if (cue.startswith('Song idea: "') and prompt.startswith('Song idea: "')
                and "[outro" in cue.casefold() and "Lyrics:" in cue):
            lyrics = cue.partition("Lyrics:")[2]
        elif not cue:
            lyrics = visible_example_lyrics(prompt)
        if lyrics:
            from transformers import EncoderNoRepeatNGramLogitsProcessor

            # Only block phrases from the example lyrics. An original chorus
            # can still return, verbatim, later in this song.
            tokens = self.tokenizer(lyrics, add_special_tokens=False, return_tensors="pt")["input_ids"]
            options["logits_processor"] = [
                EncoderNoRepeatNGramLogitsProcessor(8, tokens),
                VerseVariation(self.tokenizer, input_length),
            ]
        return options

    def completion_stop(self, prompt_length):
        return PassageEnd(self.tokenizer, prompt_length)

    def next_token_logits(self, hidden):
        head = self.model.lm_head
        return self.model.logit_softcap(head(hidden.to(head.weight.dtype)).float())


BACKEND = TextBackend(
    load=load_model, recipe=TextRecipe(448, 1024, 1, 0.00075, 0.009),
    gpu_limits=TextGpuLimits(28 if _CACHE_MAPPED else 20, 13, 40, 8), targets=TARGETS,
    formulation_targets=TARGETS, formulation_target_history=(READOUT_TARGETS,),
    writer_target="Inkling 2 Mini Base",
    writer_model_env="INKLING_BASE_PROMPT_MODEL", completion=PROMPTS,
    select_completion=lambda vibe: song_profile(vibe) or PROMPTS, reply_tokens=InklingBaseModel.max_tokens,
)
