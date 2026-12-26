"""Inkling's packed three-pass model binding for the shared text vibe workflow."""
from copy import copy
import json

import torch
from inkling2_native.paired_runtime import Runtime, attention_targets
from particle_sliders.anima_v2 import PROFILE as CYCLE28_PROFILE
from particle_sliders.joint2 import PROFILE
from particle_sliders_vibe.text_model import TextAdapter, TextModel
from safetensors import safe_open


# Placement identity for Q/K/V/O on every layer at the last token. Archived cycle28
# RAWs record this exact string, so fresh joint2 fits keep it; the RAW's own
# formulation and geometry say which generator it carries.
PROTOCOL = "three-pass-last-token-qkvo-cycle28-v1"
# The only change in the hashed native files is slider.py's training version check.
PAIRED_SOURCE_018 = "165aedf3c93cd3853ad0e98c691ab7945419caf06cfc00d400f11f6031ef4c87"
PAIRED_SOURCE_0181 = "6aeb8a875b49ed2a3ce648e3df2c7cd2f6eb4b736bcdf03b6ef618a1084429d1"
PAIRED_SOURCE_0191 = "d9d902120bf5f6eafa239b1d42d484d48ad4ff7c36f33f02cbbc5a65b689ad9e"
PAIRED_SOURCE_0200 = "ef86091d776d17e1a8844118ca25cb7ff12839f34ee1c2a97dfae684837268ab"
PAIRED_SOURCE_0201 = "137d58ddca1fc8e6e37a38f5967b8db693491ebea54590716d5810e30266ad33"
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
        earlier = {
            PAIRED_SOURCE_0201: (PAIRED_SOURCE_0200, PAIRED_SOURCE_0191, PAIRED_SOURCE_0181, PAIRED_SOURCE_018),
            PAIRED_SOURCE_0200: (PAIRED_SOURCE_0191, PAIRED_SOURCE_0181, PAIRED_SOURCE_018),
            PAIRED_SOURCE_0191: (PAIRED_SOURCE_0181, PAIRED_SOURCE_018),
            PAIRED_SOURCE_0181: (PAIRED_SOURCE_018,),
        }.get(self.identity["native"].get("implementation_sha256"), ())
        if protocol == PROTOCOL and source in earlier:
            return previous == dict(self.identity, native=dict(self.identity["native"], implementation_sha256=source))
        return source in HISTORICAL_SOURCES.get(protocol, ()) and previous == dict(
            self.identity, protocol=protocol,
            native=dict(self.runtime.identity, implementation_sha256=source),
        )

    def accepts_raw_identity(self, meta):
        identity = meta.get("identity")
        return (isinstance(identity, dict) and identity.get("protocol") == self.identity["protocol"]
                and self.matches_frozen_identity(identity))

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
