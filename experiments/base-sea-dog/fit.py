"""Freeze native targets with per-question recovery, then fit through shared Vibe."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import time

import torch

from collect import MODEL, PROMPTS, Screen, VIBE
from particle_sliders_vibe import digest, file_digest, read_json, write_json
from particle_sliders_vibe import text_workflow as flow
from particle_sliders_vibe.text_device import text_host


def progress(stage, step, total, message):
    print(time.strftime("%H:%M:%S"), stage, f"{step}/{total}", message,
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB peak", flush=True)


def freeze(host, source, root):
    """Use the standard matched histories. Persist a checksummed chunk after each pair."""
    binding = flow.teacher_search_binding(host, VIBE, Screen())
    data = flow.load_teacher_search(source, VIBE, binding, require_binding=True)
    pairs = data["qualified"]
    if len(pairs) != flow.TEACHER_TARGET:
        raise ValueError("Finish collecting and reviewing the 16 teaching pairs first")
    claimed = [flow.qualified_pair(row) for row in data["attempts"] if row["qualified"]]
    keys = {flow.prompt_key(pair["prompt"]) for pair in pairs}
    if (pairs != claimed or len(keys) != len(pairs)
            or not all(keys) or keys & flow.reserved_prompt_keys(True, PROMPTS)):
        raise ValueError("Teaching decisions differ or include held-out or duplicate prompts")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "frozen-source.json").is_file():
        flow.fit_inputs(root)
        if read_json(root / "teachers.json") != data:
            raise ValueError("Frozen inputs differ from the requested teaching pairs")
        return
    chunks = root / "chunks"
    chunks.mkdir(exist_ok=True)
    rows = []
    for i, pair in enumerate(pairs):
        key = digest({"binding": binding, "pair": pair})
        path = chunks / f"{key}.pt"
        receipt = path.with_suffix(".json")
        if receipt.is_file():
            if read_json(receipt) != {"sha256": file_digest(path)}:
                raise ValueError("Saved target chunk changed")
            chunk = torch.load(path, map_location="cpu", weights_only=True)
        else:
            progress("freeze", i, len(pairs), pair["prompt"].splitlines()[0])
            chunk = [asdict(row) for row in flow.freeze_rows(host, [pair])]
            tmp = path.with_suffix(".partial")
            torch.save(chunk, tmp)
            tmp.replace(path)
            write_json(receipt, {"sha256": file_digest(path)})
        rows.extend(chunk)
        progress("frozen", i + 1, len(pairs), f"{len(rows)} matched response rows")
    write_json(root / "teachers.json", data)
    tensors = root / "frozen-targets.pt"
    torch.save(rows, tensors)
    write_json(root / "frozen-source.json", {
        "format": "text-vibe-frozen-v1", "identity": host.identity, "vibe": VIBE,
        "teachers_sha256": file_digest(root / "teachers.json"),
        "targets_sha256": file_digest(tensors),
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("teachers", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--output", type=Path, help="Also train in this fresh run directory")
    parser.add_argument("--steps", type=int, default=128)
    args = parser.parse_args()
    with text_host(MODEL, args.snapshot) as host:
        freeze(host, args.teachers, args.frozen)
        if args.output:
            if (args.output / "fit-complete.json").exists():
                options = dict(resume_fit=True)
            else:
                options = dict(frozen_source=args.frozen, steps=args.steps)
            path, report = flow.train_vibe(
                host, VIBE, args.output, progress=progress, provider=Screen(), **options,
            )
            print("Verified export", path, file_digest(path), "alpha", report["alpha"], flush=True)


if __name__ == "__main__":
    main()
