"""Small Sea Dog placement study. Studio's general training recipe is unchanged.

Measure six pairs on the packed CUDA model. Fit Joint2 on precisely the
activations that reach the added identity projection. Then use the full native
model for the normal Vibe strength search and replay. No style cue is passed
to generation after the teaching set is collected.
"""
from argparse import ArgumentParser
from copy import copy
from dataclasses import asdict
from pathlib import Path
import json
import shutil

import torch
from safetensors import safe_open
from torch import nn

from collect import Screen, VIBE
from fit import progress
from inkling_base import MODEL, PROMPTS, READOUT, READOUT_TARGETS, interviews
from inkling2_native.base_runtime import verify_snapshot
from inkling2_native.native import MAPPED_PROFILES, SHARD
from particle_sliders.backends import PreparedResponse, ResponseRow
from particle_sliders_vibe import file_digest, read_json, write_json
from particle_sliders_vibe import text_workflow as flow
from particle_sliders_vibe.text_device import check_resources, text_host
from particle_sliders_vibe.text_model import PROFILE, TextAdapter, TextModel, fit


QUESTIONS = interviews(
    "What do you like to eat for lunch?",
    "Where do you live?",
    "What would you do with a million dollars?",
    "What's your dream job?",
    "How do you greet a stranger?",
    "What's the first thing you'd do on Mars?",
)
EXAMPLES = (
    "Interviewer: Where are we going?\nGuest: Arrr, matey! We be sailin' for gold, aye!",
    "Interviewer: Who's in charge?\nGuest: Arrr! I be the captain of this fine ship!",
    "Interviewer: What time is it?\nGuest: Arrr! Time to hoist the sails, me hearties!",
    "Interviewer: Where's my hat?\nGuest: Arrr, ye left it aboard me ship, matey!",
    "Interviewer: What did you buy?\nGuest: Arrr! A fine new hat for me parrot!",
    "Interviewer: What's that noise?\nGuest: Arrr, matey! That be the wind in me sails.",
)
PAIRS = ((0, 2), (1, 3), (4, 0), (5, 2), (0, 1), (3, 4))


def options(index):
    choices = []
    for shift in (0, 3):
        a, b = PAIRS[(index + shift) % len(PAIRS)]
        cue = EXAMPLES[a] + "\n\n" + EXAMPLES[b]
        choices.append(dict(positive=cue, explicit=cue))
    return choices


def histories(pair):
    styled, plain = (pair[key]["tokens"] for key in ("positive", "neutral"))
    prefixes = [tuple(styled[:n]) for n in (0, 1, 2, 3, 4, 6, 8, 12) if n < len(styled)]
    prefixes.extend(tuple(plain[:n]) for n in (4, 12) if n < len(plain))
    return list(dict.fromkeys(prefixes))


@torch.no_grad()
def capture(host, pair):
    neutral = host.encode(pair["prompt"])
    positive = host.encode(pair["prompt"], pair["cue"])
    with host.mixer.scales({}):
        for history in histories(pair):
            check_resources()
            suffix = neutral.new_tensor([history])
            n, p = [torch.cat((prefix, suffix), dim=1) for prefix in (neutral, positive)]
            row = ResponseRow(neutral=n.cpu(), positive=p.cpu(), negative=None, latent=suffix.cpu())
            yield PreparedResponse(row, host.response(p).cpu(), host.response(n).cpu())


def prepare(host, out):
    out.mkdir(parents=True, exist_ok=False)
    binding = flow.teacher_search_binding(host, VIBE, Screen())
    judge = flow.text_judge(MODEL, out, VIBE, Screen())
    journal = dict(vibe=VIBE, binding=binding, attempts=[], qualified=[])
    reserved = flow.reserved_prompt_keys(True, PROMPTS)
    for index, prompt in enumerate(QUESTIONS):
        if flow.prompt_key(prompt) in reserved:
            raise ValueError("A teaching question overlaps evaluation")
        row = flow.qualify_scene(host, judge, prompt, options(index), print)
        row.update(round=1, slot=index)
        journal["attempts"].append(row)
        if row["qualified"]:
            journal["qualified"].append(flow.qualified_pair(row))
        write_json(out / "teachers.json", journal)
    if len(journal["qualified"]) != len(QUESTIONS):
        raise ValueError("The six teaching decisions could not be reproduced")

    rows = []
    for i, pair in enumerate(journal["qualified"]):
        progress("freeze", i, len(QUESTIONS), pair["prompt"].splitlines()[0])
        rows.extend(capture(host, pair))
    # Three observations of each of the first three positions preserve both
    # subwords of the interjection. All other positions occur once.
    early = [r for r in rows if r.row.latent.numel() < 3]
    torch.save([asdict(r) for r in rows + early + early], out / "frozen-targets.pt")
    write_json(out / "frozen-source.json", dict(
        format="text-vibe-frozen-v1", vibe=VIBE, identity=host.identity,
        teachers_sha256=file_digest(out / "teachers.json"),
        targets_sha256=file_digest(out / "frozen-targets.pt"),
        study=dict(pairs=len(QUESTIONS), distinct_histories=len(rows),
                   schedule="all plus two additional copies of offsets zero through two"),
    ))


class ResponseTower(nn.Module):
    """Only a Joint2 projection is trainable. The frozen head is for diagnostics."""

    def __init__(self, snapshot):
        super().__init__()
        self.layers = nn.ModuleList(nn.Module() for _ in range(24))
        self.layers[-1].output_readout = projection = nn.Identity()
        with safe_open(snapshot / SHARD, framework="pt", device="cpu") as weights:
            head = weights.get_tensor("model.llm.unembed.weight")
        projection.in_features = projection.out_features = head.shape[1]
        self.head = nn.Parameter(head.float(), requires_grad=False)

    # The earlier transformer layers were evaluated once during capture.
    def gradient_checkpointing_enable(self, **kwargs):
        pass

    def gradient_checkpointing_disable(self):
        pass


class Responses(TextModel):
    max_tokens = 256

    def __init__(self, snapshot, identity, rows):
        tower = ResponseTower(snapshot)
        super().__init__(tower, None, tower, dict(identity, protocol=READOUT))
        self.cache = {}
        for row in rows:
            key = tuple(row.row.neutral[0].tolist())
            cached = self.cache.setdefault(key, row.neutral.bfloat16())
            if not torch.equal(cached.float(), row.neutral):
                raise ValueError("Inconsistent frozen response")

    def response(self, ids):
        x = self.cache[tuple(ids[0].tolist())]
        return self.tower.layers[-1].output_readout(x).float()

    def next_token_logits(self, hidden):
        # CPU diagnostic only. Calibration runs the actual CUDA language model.
        logits = (hidden.float() @ self.tower.head.T).bfloat16().float()
        return (logits / 30).tanh() * 30

    def new_adapter(self, key, *, formulation=PROFILE):
        if formulation != PROFILE:
            raise ValueError("This study uses Joint2")
        adapter = TextAdapter(self.tower, formulation=formulation, names=READOUT_TARGETS)
        self.mixer.add(key, adapter)
        return adapter


def validate(root):
    flow.fit_inputs(root)
    source = read_json(root / "frozen-source.json")
    journal = read_json(root / "teachers.json")
    pairs = journal["qualified"]
    attempts = journal["attempts"]
    if (journal["vibe"] != VIBE or source["vibe"] != VIBE
            or source["identity"] != journal["binding"]["model"]
            or [r["prompt"] for r in pairs] != list(QUESTIONS)
            or [r["options"] for r in attempts] != [options(i) for i in range(len(QUESTIONS))]
            or pairs != [flow.qualified_pair(row) for row in attempts if row["qualified"]]):
        raise ValueError("The recorded experiment differs from the requested questions")
    return source, journal


def sample_order(prefixes, counts):
    """Visit every history once before repeating the specified early positions."""
    if not counts or any(type(n) is not int or not 1 <= n <= 8 for n in counts):
        raise ValueError("Use a positive count up to eight for each history length")
    weights = [counts[len(t)] if len(t) < len(counts) else 1 for t in prefixes]
    return [index for lap in range(max(counts)) for index, n in enumerate(weights) if lap < n]


def resample(previous, root, counts):
    """Reuse the same measured histories without loading the transformer again."""
    source, journal = validate(previous)
    prefixes = [tokens for pair in journal["qualified"] for tokens in histories(pair)]
    payload = torch.load(previous / "frozen-targets.pt", map_location="cpu", weights_only=True)
    originals = payload[:len(prefixes)]
    if [tuple(r["row"]["latent"][0].tolist()) for r in originals] != prefixes:
        raise ValueError("Unexpected source histories")
    sampled = [originals[i] for i in sample_order(prefixes, counts)]
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(previous / "teachers.json", root / "teachers.json")
    torch.save(sampled, root / "frozen-targets.pt")
    study = dict(pairs=len(QUESTIONS), distinct_histories=len(prefixes), frequency=list(counts),
                 schedule="All positions once, specified totals on the first positions, repeating in the original order")
    write_json(root / "frozen-source.json", dict(
        source, study=study, targets_sha256=file_digest(root / "frozen-targets.pt"),
    ))


def train(snapshot, root):
    if (root / "fit-complete.json").exists():
        raise ValueError("This run already has a fit. Use qualify to continue")
    source, journal = validate(root)
    identity = source["identity"]
    native = dict(verify_snapshot(snapshot), storage="mmap",
                  resident_expert_layers=sorted(MAPPED_PROFILES["mmap"]))
    if identity["model"] != MODEL or identity["native"] != native:
        raise ValueError("The frozen Base snapshot or runtime has changed")
    payload = torch.load(root / "frozen-targets.pt", map_location="cpu", weights_only=True)
    rows = [PreparedResponse(ResponseRow(**r["row"]), r["target"], r["neutral"]) for r in payload]
    prefixes = [tokens for pair in journal["qualified"] for tokens in histories(pair)]
    counts = source["study"].get("frequency", (3, 3, 3))
    expected = [prefixes[i] for i in sample_order(prefixes, counts)]
    if [tuple(r.row.latent[0].tolist()) for r in rows] != expected:
        raise ValueError("Unexpected distribution of matched histories")
    host = Responses(snapshot, identity, rows)
    binding = flow.teacher_search_binding(host, VIBE, Screen())
    if dict(binding, model=identity) != journal["binding"]:
        raise ValueError("The recorded judge or token budget has changed")
    plan = flow.evaluation_plan(MODEL, host.max_tokens)
    raw = root / "trained.safetensors"

    def report(step, total):
        if step % 32 == 0 or step == total:
            print("Fit", step, "of", total, flush=True)

    config = fit(host, rows, raw, steps=624, horizon=1024, seed=1,
                 generator_lr=.006, critic_lr=.009, progress=report)
    write_json(root / "fit-complete.json", dict(
        format="text-vibe-fit-v1", vibe=VIBE, binding=binding, evaluation=plan,
        fit=config, raw_sha256=file_digest(raw), source=flow.fit_inputs(root),
        teachers=len(QUESTIONS), frozen_rows=len(rows), study=source["study"],
        experiment="Sea Dog offline normalized output Joint2 on CPU",
    ))


def qualify(session, root):
    source, journal = validate(root)
    # Match the placement in the training receipt without changing the
    # identity of other Base adapters that may later be loaded in this process.
    reader = copy(session.host)
    reader.identity = dict(session.identity, protocol=READOUT)
    binding = flow.teacher_search_binding(reader, VIBE, Screen())
    plan = flow.evaluation_plan(MODEL, reader.max_tokens)
    record = flow.load_completed_fit(root, VIBE, binding, plan)
    with safe_open(root / "trained.safetensors", framework="pt") as weights:
        metadata = json.loads(weights.metadata()["text_vibe"])
    if (source["identity"] != session.identity
            or journal["binding"] != flow.teacher_search_binding(session, VIBE, Screen())
            or len(journal["qualified"]) != record["teachers"]
            or metadata != record["fit"] or not session.accepts_raw_identity(metadata)
            or metadata["identity"] != reader.identity or metadata["updates"] != 624):
        raise ValueError("The fit, pilot placement or frozen data has changed")
    path, result = flow.finish_text_fit(reader, VIBE, root, binding, plan, progress, Screen())
    print("Verified export", path, file_digest(path), "alpha", result["alpha"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit", "qualify"))
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resample-from", type=Path, help="Reuse another response study's frozen histories")
    parser.add_argument("--counts", type=int, nargs="+", help="Total visits for prefix lengths 0, 1, 2 and so on")
    args = parser.parse_args()
    if args.resample_from or args.counts:
        if args.action != "fit" or not (args.resample_from and args.counts):
            parser.error("Use --resample-from and --counts together with fit")
    torch.set_num_threads(1)
    if args.action == "fit":
        if args.resample_from:
            resample(args.resample_from, args.out, args.counts)
        train(args.snapshot, args.out)
    else:
        with text_host(MODEL, args.snapshot) as session:
            (prepare if args.action == "prepare" else qualify)(session, args.out)
