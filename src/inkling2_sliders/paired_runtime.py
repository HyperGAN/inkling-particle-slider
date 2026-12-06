"""Native three-pass Inkling runtime for adapters that start in the first layer."""
from hashlib import sha256
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopTextConfig

from . import native
from .native import (
    EXPERT_PREFIX, MAPPED_PROFILES, SHARD, STORAGE_PROFILES, Inkling2PackedText, file_sha,
)


def source_sha():
    digest = sha256(bytes.fromhex(native.source_sha()))
    for name in ("paired_runtime.py", "model-lock-unbound-v3.json"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def verify_snapshot(path):
    release = json.loads(Path(__file__).with_name("model-lock.json").read_text())
    unbound = json.loads(Path(__file__).with_name("model-lock-unbound-v3.json").read_text())
    config = file_sha(path / "config.json")
    if config == release["config.json"]:
        lock, model, revision = release, native.MODEL_ID, native.REVISION
    elif config == unbound["config.json"]:
        lock, model, revision = unbound, "nokeepai/Inkling-2-Mini-Unbound", "v3:" + unbound[SHARD]
    else:
        raise ValueError("unrecognized Inkling config")
    for name, expected in lock.items():
        if name != "config.json" and file_sha(path / name) != expected:
            raise ValueError(f"pinned Inkling checksum differs for {name}")
    return dict(model=model, revision=revision, files=lock, transformers=native.TRANSFORMERS_REVISION,
                implementation_sha256=source_sha(), protocol=native.PROTOCOL)


def attention_targets(tower, *, kinds=("q_proj", "k_proj", "v_proj", "o_proj"), final_only=False):
    layers = (len(tower.layers) - 1,) if final_only else range(len(tower.layers))
    return [f"layers.{index}.self_attn.{kind}.linear" for index in layers for kind in kinds]


class Runtime(native.Runtime):
    # The released last-block backend fingerprints its loader source for exact FULL
    # resume. Keep that loader intact and select the pinned release before allocation.
    def __init__(self, model_dir, device, storage="resident"):
        if storage not in STORAGE_PROFILES:
            raise ValueError("select resident or mmap checkpoint storage")
        self.storage = storage
        self.path = Path(model_dir).resolve(strict=True)
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("an explicit CUDA device is required")
        self.identity = verify_snapshot(self.path)
        self.identity["storage"] = storage
        if storage in MAPPED_PROFILES:
            self.identity["resident_expert_layers"] = sorted(MAPPED_PROFILES[storage])
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        release = json.loads((self.path / "config.json").read_text())
        text = Inkling2LoopTextConfig.from_dict(release["text_config"])
        if (text.num_hidden_layers, text.hidden_size, text.loop_num_passes) != (24, 2304, 3):
            raise ValueError("unexpected fixed-loop Inkling 2 Mini text architecture")
        generation = json.loads((self.path / "generation_config.json").read_text())
        text.pad_token_id = generation["pad_token_id"]
        text.eos_token_id = generation["eos_token_id"]
        with safe_open(self.path / SHARD, framework="pt", device="cpu") as shard:
            dense = {
                name: shard.get_tensor(name) for name in shard.keys()
                if name.startswith("model.llm.") and not EXPERT_PREFIX.match(name)
            }
            self.model, report = Inkling2PackedText.from_pretrained(
                None, config=text, state_dict=dense, dtype=torch.bfloat16,
                device_map={"": str(self.device)}, attn_implementation="eager",
                output_loading_info=True,
            )
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
                if report.get(key):
                    raise ValueError(f"Inkling 2 Mini failed strict dense load ({key}): {report[key]}")
            del dense
            for index, layer in enumerate(self.model.model.layers):
                layer.mlp.experts.load_packed(
                    shard, f"model.llm.layers.{index}.mlp.experts", self.device,
                    resident=storage == "resident" or index in MAPPED_PROFILES[storage],
                )
        for tensor in (*self.model.parameters(), *self.model.buffers()):
            if tensor.device != self.device:
                raise ValueError(f"model tensor resident on {tensor.device}, expected {self.device}")
        self.model.eval().requires_grad_(False)

    def last_hidden(self, ids):
        inputs = ids if isinstance(ids, torch.Tensor) else self.tensor(ids)
        output = self.model.model(input_ids=inputs, use_cache=False)
        return output.last_hidden_state[:, -1, :]
