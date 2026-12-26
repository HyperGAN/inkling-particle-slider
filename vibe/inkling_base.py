"""Inkling 2 Mini Base plugin for the shared text Vibe trainer and mixer."""
from copy import copy
import json
import os
import re

import torch

from inkling2_native.base_runtime import BaseRuntime
from inkling_song import (
    repeated_lyric_tail, song_context, song_end, song_profile, song_teacher_rejection,
    stalled_song_line, visible_example_lyrics,
)
from inkling_vibe import PROTOCOL, InklingVibeModel
from particle_sliders_vibe.text_backend import ContinuationPrompts, TextBackend, TextGpuLimits, TextRecipe
from particle_sliders_vibe.text_model import PROFILE, TextAdapter, TextModel
from safetensors import safe_open
from transformers import StoppingCriteria

MODEL = "inkling-2-mini-base"
# The long-prefix runtime changes the input cap. Updating the fresh trainer
# changes only the version check in slider.py. Other identity fields,
# including all model files, placement and storage, still have to match.
BASE_SOURCE_LONG_0201 = "c20ccfb873c34144054e2ee939b128e9321e07ad51296f09a66544a43c315b13"
BASE_SOURCE_LONG_0200 = "67715382b0d679d7cce034b23fa487a766ab0a550d8ad9965c53187a1a001197"
BASE_SOURCE_LONG_0191 = "67ce7fe5fe6aad4db162c32b0ee2938acc70e98671699c1643ea9159acc5e0a8"
BASE_SOURCE_LONG_0181 = "4c89f35bade9f3b002280de3909f877de1b12bb4d66f5c2e154ed00ecc875ad6"
BASE_SOURCE_LONG = "65a8692a816359a85a1b1597a17d60f9a9bb372922da2652a15b6a1323e38f7a"
BASE_SOURCE_017 = "4ecc59ce8c33c194f540f36ad5b070d05ca15014f30e71d7804e596938dfcc62"
BASE_SOURCE_018 = "2cadf350536fdd144182dbbb7c05435911e4e3e37863ad4661cd098142f45c07"
BASE_SOURCE_0181 = "0e989482bb14876e1df037975f526a829a6216f29a5184704045aa9c28d1e4db"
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


def _passage_end(text, count):
    endings = (".", "!", "?", "。", "！", "？", "…")
    return "\n" in text or (count >= 24 and text.rstrip(" ”’\"'").endswith(endings))


class PassageEnd(StoppingCriteria):
    """End ordinary answers at a line break and complete songs after the outro."""

    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self._prefixes = None

    def __call__(self, input_ids, scores, **kwargs):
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
            stops.append(_passage_end(text, len(row)))
        return input_ids.new_tensor(stops, dtype=torch.bool)


_OPEN_TITLE = re.compile(r"song (?:idea|title):[ \t]*\S[^\r\n]*\r?\n[ \t]*description:", re.I)
_SONG_FIELD = re.compile(
    r"^[ \t]*(?:(?:style|lyrics|intro|verse(?:[ \t]+\d+)?|chorus)[ \t]*:|\[(?:intro|verse|chorus)\b)",
    re.M | re.I,
)
_NEXT_ENTRY = re.compile(r"\n[ \t]*(?:song (?:idea|title)|title|description)[ \t]*:", re.I)
_OUTRO = re.compile(r"^[ \t]*(?:\[outro\b[^\]\n]*\]|outro[ \t]*:)", re.M | re.I)
_NOTES = re.compile(
    r"\n[ \t]*(?:musical (?:elements|style|notes|analysis)|lyrical (?:themes|devices|structure|analysis)"
    r"|production notes|song (?:analysis|structure|meaning)|instrumentation|arrangement|notes|tempo|key)[ \t]*:",
    re.I,
)


def _after_lyrics(text):
    """Find a new postscript only after a sung outro, including plain 'Outro:'."""
    if outro := _OUTRO.search(text):
        notes = _NOTES.search(text, outro.end())
        if notes and text[outro.end():notes.start()].strip():
            return notes
    return None


def _interactive_end(text):
    # A tokenizer can emit the colon and the next line break together.
    if ":" in text[-32:] and (_NEXT_ENTRY.search(text) or _after_lyrics(text)):
        return True
    if text.endswith("\n") and (outro := _OUTRO.search(text)):
        body = text[outro.end():]
        return bool(body.strip() and re.search(r"\r?\n[ \t]*\r?\n\Z", body))
    return False


class SongIdeaEnd(StoppingCriteria):
    """Look past an unlabelled description in one interactive completion."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.first_break = None
        self.in_song = False

    def for_prompt(self, prompt_length):
        self.prompt_length = prompt_length
        return self

    def __call__(self, input_ids, scores, **kwargs):
        # TextModel.reply generates exactly one sequence. Keep the old prose
        # answer in case the extra text never turns into a song.
        tokens = input_ids[0, self.prompt_length:].tolist()
        text = self.tokenizer.decode(tokens, skip_special_tokens=True).lstrip()
        stop = song_end(text) or _interactive_end(text) or (not text and len(tokens) >= 192)
        if not self.in_song:
            self.in_song = bool(_SONG_FIELD.search(text))
            if self.first_break is None and _passage_end(text, len(tokens)):
                self.first_break = len(tokens)
            # Enough room for a multi-sentence arrangement and several
            # metadata lines. Once a song starts it has the full reply budget.
            if not self.in_song and self.first_break and len(tokens) - self.first_break >= 384:
                stop = True
        return input_ids.new_tensor([stop], dtype=torch.bool)

    def finish(self, reply):
        # Never decode an answer that the host suppressed.
        if not reply["text"]:
            return reply
        tokens = reply["tokens"]
        if not self.in_song and self.first_break:
            tokens = tokens[:self.first_break]
        text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        extra = _after_lyrics(text) or _NEXT_ENTRY.search(text)
        cut = extra.start() if extra else None
        if outro := _OUTRO.search(text):
            # Only the interactive answer can discard duplicate outro lines.
            # Teacher selection must see the stalled reply and reject it.
            repeat = repeated_lyric_tail(text)
            if repeat is not None and repeat > outro.end() and (cut is None or repeat < cut):
                cut = repeat
        if cut is not None:
            # A delimiter can span several tokens or share one with a newline.
            while tokens and len(text) > cut:
                tokens = tokens[:-1]
                text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        if len(tokens) == len(reply["tokens"]):
            return reply
        return dict(reply, text=text, tokens=tokens, finish_reason="stop")


_COUNT = re.compile(
    r"\b(?:once|twice|thrice|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"(?:thir|four|fif|six|seven|eigh|nine)teen|(?:twen|thir|for|fif|six|seven|eigh|nine)ty"
    r"(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?)(?: times?)?)\b", re.I,
)


def _counting_line(body):
    """Catch a repeated line that only changes a count, even in a bridge."""
    if not body.endswith("\n"):
        return None
    lines = body.rsplit("\n", 6)[-6:-1]
    if len(lines) != 5 or len(set(lines)) < 3 or not _COUNT.search(lines[-1]):
        return None
    if len({line.split(" ", 1)[0] for line in lines}) != 1:
        return None
    if len({_COUNT.sub("#", line).strip().casefold() for line in lines}) == 1:
        return lines[-1]
    return None


class VerseVariation:
    """Break repeated phrases inside verses and allow the chorus to return."""

    def __init__(self, tokenizer, prompt_length, *, interactive=False):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.interactive = interactive

    def _repeated_hook(self, body):
        # Keep the opening hook twice. If a third line starts the same way,
        # leave the model room to take the phrase in a different direction.
        lines = body.lstrip("\n").split("\n")
        if len(lines) != 3 or not lines[0].strip() or lines[0] != lines[1]:
            return None
        hook, _, current = lines
        words = hook.split()
        opening = " ".join(words[:-2][:2])
        if current != opening or not hook.startswith(current):
            return None
        tokens = self.tokenizer(hook, add_special_tokens=False)["input_ids"]
        n = len(self.tokenizer(opening, add_special_tokens=False)["input_ids"]) if opening else 0
        if n < len(tokens) and self.tokenizer.decode(tokens[:n], skip_special_tokens=True) == current:
            return tokens[n]
        return None

    def __call__(self, input_ids, scores):
        for row, tokens in enumerate(input_ids[:, self.prompt_length:].tolist()):
            if len(tokens) < 6:
                continue
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            tag, _, body = text.rpartition("[")[2].partition("]")
            if self.interactive and (line := _counting_line(body)):
                # Vary the opening of the next line. Do not end the song or
                # constrain the words that follow the new opening.
                first = self.tokenizer(line, add_special_tokens=False)["input_ids"][0]
                scores[row, first] = -float("inf")
            # A role or tempo in [Chorus - Both - 84 BPM] still marks a chorus.
            if self.interactive and re.match(r"(?:final\s+)?chorus\b", tag.strip(), re.I):
                if (token := self._repeated_hook(body)) is not None:
                    scores[row, token] = -float("inf")
                continue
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

    def interactive_reply(self, prompt, **kwargs):
        """Allow a song after a prose description without changing training or replay."""
        if kwargs.get("cue") or not (_OPEN_TITLE.fullmatch(prompt.strip()) or visible_example_lyrics(prompt)):
            return self.reply(prompt, **kwargs)
        reader = copy(self)
        boundary = SongIdeaEnd(self.tokenizer)
        reader.completion_stop = boundary.for_prompt
        reader._song_sample = True
        return boundary.finish(reader.reply(prompt, **kwargs))

    def _matches_base(self, previous, protocol):
        expected = dict(self.identity, protocol=protocol)
        if previous == expected:
            return True
        native = self.identity["native"]
        earlier = {
            BASE_SOURCE_LONG_0201: (
                BASE_SOURCE_LONG_0200, BASE_SOURCE_LONG_0191, BASE_SOURCE_LONG_0181, BASE_SOURCE_LONG,
                BASE_SOURCE_0181, BASE_SOURCE_018, BASE_SOURCE_017,
            ),
            BASE_SOURCE_LONG_0200: (
                BASE_SOURCE_LONG_0191, BASE_SOURCE_LONG_0181, BASE_SOURCE_LONG,
                BASE_SOURCE_0181, BASE_SOURCE_018, BASE_SOURCE_017,
            ),
            BASE_SOURCE_LONG_0191: (
                BASE_SOURCE_LONG_0181, BASE_SOURCE_LONG, BASE_SOURCE_0181, BASE_SOURCE_018, BASE_SOURCE_017,
            ),
            BASE_SOURCE_LONG_0181: (BASE_SOURCE_LONG, BASE_SOURCE_0181, BASE_SOURCE_018, BASE_SOURCE_017),
            BASE_SOURCE_0181: (BASE_SOURCE_018, BASE_SOURCE_017),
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
        interactive = getattr(self, "_song_sample", False)
        if lyrics or interactive:
            options["logits_processor"] = [
                VerseVariation(self.tokenizer, input_length, interactive=interactive),
            ]
        if lyrics:
            from transformers import EncoderNoRepeatNGramLogitsProcessor

            # Only block phrases from the example lyrics. An original chorus
            # can still return, verbatim, later in this song.
            tokens = self.tokenizer(lyrics, add_special_tokens=False, return_tensors="pt")["input_ids"]
            options["logits_processor"].insert(0, EncoderNoRepeatNGramLogitsProcessor(8, tokens))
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
