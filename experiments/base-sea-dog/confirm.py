"""Compare actual, reloaded Sea Dog weights with the same bare prefixes at zero.

The four confirmation questions are fixed by the backend, including cases where
the unmodified completion goes off topic. No examples or style words are added.
"""
from argparse import ArgumentParser
from pathlib import Path
import time

import torch

from collect import MODEL, PROMPTS, Screen, VIBE
from inkling_base import interviews
from particle_sliders_vibe import file_digest, read_json, write_json
from particle_sliders_vibe import text_workflow as flow
from particle_sliders_vibe.text_device import text_host


# These examples were used during development. They are separate from the
# reserved confirmation and transfer panels.
STARTERS = interviews(
    "How did you get to work today?",
    "What's in the box you just opened?",
    "What is your idea of a perfect evening?",
)
TRANSFER = (
    "Interviewer: Where would you take a friend who was visiting your town?\nGuest:",
    "Interviewer: What did you get for your birthday?\nGuest:",
    "Q: What would you do if you found a strange key?\nA:",
    "Q: What should we name our new band?\nA:",
)


# Defined after inspecting the original confirmation failures, before generating
# any of these answers. Use the published unit strength without further tuning.
ADDITIONAL = interviews(
    "What is your favorite thing in your kitchen?",
    "What would you do with a magic pencil?",
    "Where would you put a time capsule?",
    "What would you call a newly discovered planet?",
    "What do you do when you're stuck in traffic?",
    "What is your favorite outdoor game?",
    "What is the best way to apologize?",
    "What did you see at the museum?",
)
PANELS = {
    "confirmation": (PROMPTS.confirmation, (0, 1, .5)),
    "starters": (STARTERS, (0, 1, .5)),
    "transfer": (TRANSFER, (0, 1, .5)),
    "additional": (ADDITIONAL, (0, 1)),
}


def compare(host, run, output, panel="confirmation"):
    adapter = run / "slider.safetensors"
    report = read_json(run / "result.json")
    publication = read_json(run / "publication.json")
    digest = file_digest(adapter)
    if digest != publication["adapter_sha256"] or report != publication["report"]:
        raise ValueError("Export or result differs from the verified token replay")
    plan = read_json(run / "fit-complete.json")["evaluation"]
    for key in ("ranking", "rank_reserve", "confirmation", "confirm_reserve"):
        if plan[key] != list(getattr(PROMPTS, key)):
            raise ValueError(f"Changed {key} panel")
    prompts, weights = PANELS[panel]
    questions = list(prompts)
    used = {flow.prompt_key(p["prompt"]) for p in read_json(run / "teachers.json")["attempts"]}
    used.update(map(flow.prompt_key, (*PROMPTS.ranking, *PROMPTS.rank_reserve)))
    if any(flow.prompt_key(item) in used for item in questions):
        raise ValueError("Training or strength selection saw a confirmation prefix")
    metadata = host.load_adapter("sea-dog", adapter)
    if report["alpha"] != metadata["alpha"] or not host.accepts_raw_identity(metadata):
        raise ValueError("The installed export does not match the fit or the model")
    output.mkdir(exist_ok=True, parents=True)
    judge = flow.text_judge(MODEL, output, VIBE, Screen())
    signature = dict(model=metadata["identity"], slider_sha256=digest, prompts=questions, alpha=metadata["alpha"])
    path = output / "comparisons.json"
    log = read_json(path) if path.exists() else dict(signature=signature, cases=[])
    if log["signature"] != signature:
        raise ValueError("Changed confirmation source")
    for i, prompt in enumerate(questions):
        if len(log["cases"]) == i:
            log["cases"].append(dict(prompt=prompt, replies={}))
        case = log["cases"][i]
        assert case["prompt"] == prompt
        for weight in weights:
            key = str(weight)
            if key in case["replies"]:
                continue
            print(time.strftime("%H:%M:%S"), repr(prompt), f"weight={weight}", flush=True)
            reply = host.reply(prompt, strengths={"sea-dog": weight} if weight else {})
            score = judge.measure(prompt, reply)
            case["replies"][key] = dict(**reply, lexical=score)
            write_json(path, log)
    print("Saved", path, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    panels = parser.add_mutually_exclusive_group()
    parser.set_defaults(panel="confirmation")
    for name in ("transfer", "starters", "additional"):
        panels.add_argument("--" + name, dest="panel", action="store_const", const=name)
    args = parser.parse_args()
    with text_host(MODEL, args.snapshot) as host:
        torch.set_num_threads(1)
        compare(host, args.fit, args.out, args.panel)
