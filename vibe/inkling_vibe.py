"""Inkling's packed three-pass model binding for the shared text vibe workflow."""
from copy import copy
import json

import torch
from inkling2_native.paired_runtime import Runtime, attention_targets
from particle_sliders.anima_v2 import PROFILE as CYCLE28_PROFILE
from particle_sliders.joint2 import PROFILE
from particle_sliders_vibe.text_merge import UNION_FORMAT
from particle_sliders_vibe.text_model import PROFILE_FORMATS, TextAdapter, TextModel
from safetensors import safe_open


# Placement identity for Q/K/V/O on every layer at the last token. Archived cycle28
# RAWs record this exact string, so fresh joint2 fits keep it; the RAW's own
# formulation and geometry say which generator it carries.
PROTOCOL = "three-pass-last-token-qkvo-cycle28-v1"
# Inkling 7d43491d changed the training version guard in the fingerprinted
# slider.py. Only these native source pairs can replay its exports.
_EXPORT_SOURCES = {
    ("inkling-2-mini", "165aedf3c93cd3853ad0e98c691ab7945419caf06cfc00d400f11f6031ef4c87"):
        "6aeb8a875b49ed2a3ce648e3df2c7cd2f6eb4b736bcdf03b6ef618a1084429d1",
    ("inkling-2-mini-base", "2cadf350536fdd144182dbbb7c05435911e4e3e37863ad4661cd098142f45c07"):
        "0e989482bb14876e1df037975f526a829a6216f29a5184704045aa9c28d1e4db",
}
LAST_BLOCK = "last-block-attention-v1"
ALL_QO = "all-layers-qo-v2"
# These digests correspond to deployed native loaders. Every model file, the
# transformers revision, and the storage placement must still match exactly.
HISTORICAL_SOURCES = {
    LAST_BLOCK: {
        "a27a4e1d84430ad474e300f3fc1b835920ec69b7fa3e99ad13012bf21a471a50",
        "75badb9550d6543c3729765363612e942643870fc1718185f076ab6535820446",
        "1bad409bc6e86c6475abafe0817939bab9ca18841b1ee399ea4c18a9eebf267a",
    },
    ALL_QO: {"282dbaf7e744143c3499eef1d4f3ddbc09331891cd0c822ad4f68c4acd42108f"},
}


def main(argv=None):
    from particle_sliders_vibe.text_cli import main as text_main
    return text_main(argv, model="inkling-2-mini")


def load_model(snapshot):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return InklingVibeModel(Runtime(snapshot, "cuda:0", storage="mmap"))


class InklingVibeModel(TextModel):
    model_id = "inkling-2-mini"
    training_formulation = PROFILE

    def __init__(self, runtime):
        self.runtime = runtime
        identity = {"model": self.model_id, "native": runtime.identity, "protocol": PROTOCOL}
        super().__init__(runtime.model, runtime.tokenizer, runtime.model.model, identity)

    def encode(self, prompt, cue=""):
        content = f"{cue}\n\n{prompt}" if cue else prompt
        return self.runtime.tensor(self.runtime.encode(content))

    def response(self, ids):
        return self.runtime.last_hidden(ids).float()

    def new_adapter(self, key, *, formulation=PROFILE):
        placement = self.identity["protocol"]
        if formulation in (PROFILE, CYCLE28_PROFILE) and placement == PROTOCOL:
            names = attention_targets(self.tower)
        elif formulation is None and placement == LAST_BLOCK:
            names = attention_targets(self.tower, final_only=True)
        elif formulation is None and placement == ALL_QO:
            names = attention_targets(self.tower, kinds=("q_proj", "o_proj"))
        else:
            raise ValueError("unsupported Inkling adapter formulation or placement")
        adapter = TextAdapter(self.tower, formulation=formulation, names=names).to(self.device)
        self.mixer.add(key, adapter)
        return adapter

    def matches_frozen_identity(self, previous):
        if previous == self.identity:
            return True
        if not isinstance(previous, dict) or not isinstance(previous.get("native"), dict):
            return False
        protocol = previous.get("protocol")
        source = previous["native"].get("implementation_sha256")
        return source in HISTORICAL_SOURCES.get(protocol, ()) and previous == dict(
            self.identity, protocol=protocol,
            native=dict(self.runtime.identity, implementation_sha256=source),
        )

    def _matches_0181_export(self, meta):
        # Keep the saved-fit and teacher checks in matches_frozen_identity unchanged.
        native = self.identity["native"]
        source = _EXPORT_SOURCES.get((self.model_id, native.get("implementation_sha256")))
        formulation = meta.get("formulation")
        # Studio trains Cycle28 on chat. The upstream backend also exports Joint2.
        allowed = (PROFILE, CYCLE28_PROFILE) if self.model_id == "inkling-2-mini" else (PROFILE,)
        return (
            source is not None
            and self.identity["protocol"] == PROTOCOL
            and meta.get("identity") == dict(self.identity, native=dict(native, implementation_sha256=source))
            and meta.get("particlegan") == "0.18.1"
            and formulation in allowed
            and meta.get("format") in (PROFILE_FORMATS[formulation], UNION_FORMAT)
            and len(self.tower.layers) == 24
            and meta.get("targets") == attention_targets(self.tower)
        )

    def accepts_raw_identity(self, meta):
        return super().accepts_raw_identity(meta) or self._matches_0181_export(meta)

    def load_adapter(self, key, path, *, calibrated=True):
        with safe_open(path, framework="pt", device="cpu") as source:
            meta = json.loads((source.metadata() or {}).get("text_vibe", "{}"))
        identity = meta.get("identity", {})
        if identity.get("protocol") not in HISTORICAL_SOURCES:
            return super().load_adapter(key, path, calibrated=calibrated)
        if not self.matches_frozen_identity(identity):
            raise ValueError("Inkling archive belongs to a different frozen model or runtime")
        reader = copy(self)
        reader.identity = identity
        return TextModel.load_adapter(reader, key, path, calibrated=calibrated)

    def reply(self, prompt, **kwargs):
        result = super().reply(prompt, **kwargs)
        if "<|content_thinking|>" in self.tokenizer.decode(result["tokens"], skip_special_tokens=False):
            result["text"] = ""
        return result
