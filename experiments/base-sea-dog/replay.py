"""Reproduce the three question batches used for the training collection."""
from argparse import ArgumentParser
from pathlib import Path
import time

import torch

from collect import EXAMPLES, MODEL, PROMPTS, Screen, TRAIN, VIBE, questions
from particle_sliders_vibe import read_json, write_json
from particle_sliders_vibe import text_workflow as flow
from particle_sliders_vibe.text_device import text_host


SCENES = questions(
    "What would you buy with your last dollar?",
    "What's the strangest thing you've ever eaten?",
    "What would you put on a flag of your own?",
    "What's the first thing you'd do on Mars?",
    "What would you do if you were invisible?",
    "How would you describe yourself in three words?",
    "What would you do if you won the lottery?",
    "What's the first rule of your club?",
    "Where would you hide a secret message?",
    "What would you do if you missed the last train?",
    "What's the best thing about being the boss?",
    "What would you name your very own island?",
    "How would you cheer up a friend who had a bad day?",
)


def as_interview(s):
    return s.replace("Q: ", "Interviewer: ").replace("\nA:", "\nGuest:")


def trials():
    # Batches 1 and 2 use one example. Retry six translated questions with
    # speaker labels; their *neutral* replies still see zero examples.
    for i, prompt in enumerate(TRAIN[:14]):
        yield 1, prompt, EXAMPLES[i % len(EXAMPLES)]
    for i, prompt in enumerate(SCENES):
        yield 2, prompt, EXAMPLES[(2, 0, 3, 2, 1, 0)[i % 6]]
    for i, prompt in enumerate((TRAIN[1], TRAIN[3], TRAIN[7], TRAIN[12], TRAIN[4], SCENES[3])):
        a, b = ((0, 2), (3, 0), (1, 2), (2, 3))[i % 4]
        yield 3, as_interview(prompt), as_interview(f"{EXAMPLES[a]}\n\n{EXAMPLES[b]}")


def validate(record, binding):
    if record["binding"] != binding or record["vibe"] != VIBE:
        raise ValueError("The model or reader changed")
    attempts = record["attempts"]
    planned = list(trials())
    if len(attempts) > len(planned):
        raise ValueError("Additional teaching attempts")
    for i, row in enumerate(attempts):
        batch, prompt, cue = planned[i]
        if ((row["round"], row["slot"], row["prompt"]) != (batch, i, prompt)
                or row["options"] != [dict(positive=cue, explicit=cue)]):
            raise ValueError(f"Changed teaching inputs at slot {i}")
    if record["qualified"] != [flow.qualified_pair(row) for row in attempts if row["qualified"]]:
        raise ValueError("Saved teaching decisions differ")


def run(host, output):
    judge = flow.text_judge(MODEL, output, VIBE, Screen())
    path = output / "teachers.json"
    binding = flow.teacher_search_binding(host, VIBE, Screen())
    data = read_json(path) if path.exists() else dict(vibe=VIBE, binding=binding, attempts=[], qualified=[])
    validate(data, binding)
    reserved = flow.reserved_prompt_keys(True, PROMPTS)
    for i, (batch, prompt, cue) in enumerate(trials()):
        if len(data["qualified"]) == flow.TEACHER_TARGET:
            break
        if i < len(data["attempts"]):
            continue
        if flow.prompt_key(prompt) in reserved:
            raise ValueError("Reserved question")
        print(time.strftime("%H:%M:%S"), i, repr(prompt), flush=True)
        trial = flow.qualify_scene(host, judge, prompt, [dict(positive=cue, explicit=cue)], print)
        trial.update(round=batch, slot=i)
        data["attempts"].append(trial)
        if trial["qualified"]:
            data["qualified"].append(flow.qualified_pair(trial))
        write_json(path, data)
    if len(data["qualified"]) != flow.TEACHER_TARGET:
        raise RuntimeError("The fixed question pool did not yield 16 kept pairs")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with text_host(MODEL, args.snapshot) as host:
        torch.set_num_threads(1)
        run(host, args.output)
