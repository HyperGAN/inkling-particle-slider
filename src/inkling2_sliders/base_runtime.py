"""Raw Inkling 2 Mini Base text completions using the packed three-pass tower.

Keep the fingerprinted chat and paired loaders intact for archived FULLs. The
base release has no chat template and a different tokenizer configuration, EOS
and shard. Only the files consumed by the text backend are required.
"""
from hashlib import sha256
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from . import native
from .paired_runtime import Runtime, source_sha

MODEL_ID = "thinkingmachines/Inkling-2-Mini-Base"
REVISION = "b733a3f3232b24bf3f8015d80ca16705d972d40a"
LOCK = Path(__file__).with_name("model-lock-base.json")
MAX_PROMPT = 16384


def verify_snapshot(path):
    files = json.loads(LOCK.read_text())
    for name, expected in files.items():
        if native.file_sha(path / name) != expected:
            raise ValueError(f"pinned Inkling 2 Mini Base checksum differs for {name}")
    digest = sha256(bytes.fromhex(source_sha()))
    digest.update(Path(__file__).read_bytes())
    digest.update(LOCK.read_bytes())
    return dict(model=MODEL_ID, revision=REVISION, files=files,
                transformers=native.TRANSFORMERS_REVISION, implementation_sha256=digest.hexdigest(),
                protocol="inkling2-mini-base-text-packed-bf16-three-pass-v1")


class BaseRuntime(Runtime):
    """Use the same projection modules, packed expert kernels and response path."""

    def __init__(self, model_dir, device, storage="mmap"):
        if storage not in native.STORAGE_PROFILES:
            raise ValueError("select resident or mmap checkpoint storage")
        self.storage = storage
        self.path = Path(model_dir).resolve(strict=True)
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("an explicit CUDA device is required")
        self.identity = dict(verify_snapshot(self.path), storage=storage)
        resident = native.MAPPED_PROFILES.get(storage)
        if resident is not None:
            self.identity["resident_expert_layers"] = sorted(resident)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        release = json.loads((self.path / "config.json").read_text())
        text = native.Inkling2LoopTextConfig.from_dict(release["text_config"])
        if (text.num_hidden_layers, text.hidden_size, text.loop_num_passes) != (24, 2304, 3):
            raise ValueError("unexpected fixed-loop Inkling 2 Mini Base text architecture")
        generation = json.loads((self.path / "generation_config.json").read_text())
        text.pad_token_id = generation["pad_token_id"]
        text.eos_token_id = generation["eos_token_id"]
        with safe_open(self.path / native.SHARD, framework="pt", device="cpu") as shard:
            dense = {
                name: shard.get_tensor(name) for name in shard.keys()
                if name.startswith("model.llm.") and not native.EXPERT_PREFIX.match(name)
            }
            self.model, report = native.Inkling2PackedText.from_pretrained(
                None, config=text, state_dict=dense, dtype=torch.bfloat16,
                device_map={"": str(self.device)}, attn_implementation="eager",
                output_loading_info=True,
            )
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
                if report.get(key):
                    raise ValueError(f"Inkling 2 Mini Base failed strict dense load ({key}): {report[key]}")
            del dense
            for index, layer in enumerate(self.model.model.layers):
                layer.mlp.experts.load_packed(
                    shard, f"model.llm.layers.{index}.mlp.experts", self.device,
                    resident=resident is None or index in resident,
                )
        for tensor in (*self.model.parameters(), *self.model.buffers()):
            if tensor.device != self.device:
                raise ValueError(f"model tensor resident on {tensor.device}, expected {self.device}")
        self.model.eval().requires_grad_(False)

    def encode(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("a nonempty text prefix is required")
        ids = tuple(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if not 1 <= len(ids) <= MAX_PROMPT:
            raise ValueError(f"Inkling 2 Mini Base accepts up to {MAX_PROMPT} prefix tokens")
        return ids
