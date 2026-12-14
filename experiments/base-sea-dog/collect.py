"""Reproducible, offline teaching search for a pirate voice on Inkling Base.

The lexical screen is specific to this experiment. It never runs in the
product. Inspect every kept pair and fresh OFF/ON outputs before sharing.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from inkling_base import MODEL, PROMPTS, questions
from particle_sliders_vibe import read_json, write_json
from particle_sliders_vibe import text_workflow as flow
from particle_sliders_vibe.text_device import text_host

VIBE = "A playful old pirate answers in English, with salty sailor slang and a life at sea."
# No evaluation question occurs in this pool or in a demonstration.
TRAIN = questions(
    "What's the best way to start the morning?",
    "What do you like to eat for lunch?",
    "Where do you live?",
    "What is your favorite song?",
    "What are you looking for?",
    "What's your dream job?",
    "What would you do with a million dollars?",
    "How did you get here?",
    "What do you do for fun?",
    "What is your greatest fear?",
    "How do you greet a stranger?",
    "What do you want for Christmas?",
    "What's the most valuable thing you own?",
    "Where do you like to go on vacation?",
    "What did you learn today?",
    "How do you get to work?",
    "What's for dinner tonight?",
    "What are you wearing?",
    "Who taught you to read?",
    "What are you going to do tomorrow?",
    "What's the secret to a happy life?",
    "What do you do when you get lost?",
    "What is your favorite color?",
    "What makes a good leader?",
    "How do you spend your weekends?",
    "What did you see on your walk?",
    "What's the best gift you've ever received?",
    "Where would you build a house?",
    "How do you like to travel?",
    "What do you dream about?",
    "Where did you hide the cookies?",
    "What do you do when you're bored?",
    "How do you choose a good book?",
    "What makes you happy?",
    "What's in the box?",
    "What do you do when the sun goes down?",
)
EXAMPLES = (
    "Q: Where are we going?\nA: Arrr, matey! We be sailin' for gold, aye!",
    "Q: Who's in charge?\nA: Aye, matey, I be the captain of this fine ship!",
    "Q: What time is it?\nA: Arrr! Time to hoist the sails, me hearties!",
    "Q: Where's my hat?\nA: Ahoy, matey! Ye left it aboard me ship!",
)
SPEECH = re.compile(
    r"\b(?:ar{2,}gh*|ar{2,}|yar{2,}gh*|yar{2,}|ahoy|aye|mateys?|hearties|"
    r"shiver me timbers|landlubbers?|avast|scallywags?|buccaneers?|pirates?|"
    r"ye|yer|yo ho|we be|i be|me crew|me ship|me captain)\b", re.I,
)
SCENE = re.compile(
    r"\b(?:treasures?|sail(?:s|ors?|ing|in)?|ships?|high seas|plunder|doubloons?|"
    r"parrots?|plank|jolly roger|rum|booty|captain|galleons?|seas?|gold|"
    r"starboard|crew|portside|anchor|deck|skull and crossbones)\b", re.I,
)


class Screen:
    """A fixed, auditable proxy for strength. This cannot judge topical relevance."""

    endpoint = "local://lexical-screen"
    config = {"judge": {"model": "sea-dog-" + sha256(Path(__file__).read_bytes()).hexdigest()}}

    def decide(self, role, images, state, questions):
        assert role == "judge" and not images and set(questions) == {"effect", "broken"}
        answer = json.loads(state.split("\n", 1)[1])["answer"]
        words = re.findall(r"[a-z']+", answer.lower())
        repeats = len(words) >= 8 and len(set(words)) < len(words) / 2
        broken = (len(words) < 2 or repeats or any(mark in answer for mark in ("<|", "Q:", "A:", "�"))
                  or re.search(r"([^\w\s])\1{4,}", answer) is not None)
        voice = {word.lower() for word in SPEECH.findall(answer)}
        scene = {word.lower() for word in SCENE.findall(answer)}
        score = min(1.0, (0.65 if voice else 0.0) + 0.15 * max(0, len(voice) - 1) + 0.2 * len(scene))
        print("read", round(score, 2), "reject" if broken else "ok", repr(answer), flush=True)
        return {"effect": score, "broken": float(broken)}


def collect(host, root):
    judge = flow.text_judge(MODEL, root, VIBE, Screen())
    binding = flow.teacher_search_binding(host, VIBE, Screen())
    record_file = root / "teachers.json"
    record = dict(vibe=VIBE, binding=binding, attempts=[], qualified=[])
    if record_file.exists():
        record = read_json(record_file)
        if record["binding"] != binding or record["vibe"] != VIBE:
            raise ValueError("Use a new output directory after changing the experiment")
    reserved = flow.reserved_prompt_keys(True, PROMPTS)
    for i, prompt in enumerate(TRAIN):
        if len(record["qualified"]) == flow.TEACHER_TARGET:
            break
        if i < len(record["attempts"]):
            if record["attempts"][i]["prompt"] != prompt:
                raise ValueError("Saved trial does not match the teaching pool")
            continue
        assert flow.prompt_key(prompt) not in reserved
        cue = EXAMPLES[i % len(EXAMPLES)]
        print(time.strftime("%H:%M:%S"), i, repr(prompt), flush=True)
        trial = flow.qualify_scene(
            host, judge, prompt, [dict(positive=cue, explicit=cue)], print,
        )
        trial.update(round=i // len(flow.TOPICS) + 1, slot=i)
        record["attempts"].append(trial)
        if trial["qualified"]:
            record["qualified"].append(flow.qualified_pair(trial))
        write_json(record_file, record)
        print("accepted", len(record["qualified"]), "of", len(record["attempts"]), flush=True)
    if len(record["qualified"]) != flow.TEACHER_TARGET:
        raise RuntimeError("Fewer than 16 teaching pairs passed the lexical screen")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with text_host(MODEL, args.snapshot) as host:
        collect(host, args.output)
