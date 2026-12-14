"""Exercises real format selection without a writer credential or a GPU."""
from types import SimpleNamespace

import pytest
import torch

from inkling_base import BACKEND, PROMPTS, PassageEnd
from inkling_song import SONGS, prepare_song_scene, song_prefix, song_teacher_rejection

LAYOUT = "Songbook entry\nStyle: ...\nLyrics:\n[Intro]\n...\n[Verse 1]"
BODY = """Style: spare duet, quiet guitar
Lyrics:
[Intro]
Still here
[Verse 1]
I take a step
You turn away
I close the gate
And choose to stay"""


def row():
    return dict(
        id="0", neutral="Paper Birds",
        treatments=[
            dict(positive=f"Title: {t}\n{BODY}", explicit=f"Title: {t}\n" + BODY.replace("quiet", "muted"))
            for t in ("Doorway", "Wrong Turn", "Still Life")
        ],
    )


def test_catalog_uses_song_seeds_and_separate_neutral_panels():
    assert BACKEND.select_completion(LAYOUT.lower().replace("\n", "\r\n")) is SONGS
    for text in ("Interview about writing lyrics", "Talk like a pirate", "pop style: sparse", "Lyrics: in Spanish"):
        assert BACKEND.select_completion(text) is PROMPTS
    assert len(SONGS.topics) == 24
    for panel in (SONGS.ranking, SONGS.rank_reserve, SONGS.confirmation, SONGS.confirm_reserve):
        assert len(panel) == 4
        for prompt in panel:
            assert prompt.startswith("Song idea:") and prompt.endswith("Description:")
            assert "Style:" not in prompt and "Lyrics:" not in prompt
            assert "Interviewer" not in prompt


def test_catalog_rotates_distinct_paired_examples_only_in_cues():
    scene = prepare_song_scene(row())
    assert scene["neutral"] == song_prefix("Paper Birds")
    assert len({item["positive"] for item in scene["treatments"]}) == 3
    for pair in scene["treatments"]:
        for cue in pair.values():
            assert "Paper Birds" not in cue
            assert cue.count("Song idea:") == cue.count("[Verse 1]") == 2
            assert cue.count("Description: Style:") == 2
            assert song_teacher_rejection(scene["neutral"], cue, {"text": BODY})
            assert not song_teacher_rejection(scene["neutral"], cue, {"text": BODY.replace("gate", "door")})


@pytest.mark.parametrize("problem", ["reserved", "reserved-example", "target", "interview", "missing-verse", "empty"])
def test_catalog_rejects_bad_writer_examples(problem):
    scene = row()
    first = scene["treatments"][0]
    if problem == "reserved":
        scene["neutral"] = "window  SEAT"
    elif problem == "reserved-example":
        first["explicit"] = first["explicit"].replace("Doorway", "Five Missed Calls")
    elif problem == "target":
        first["positive"] = first["positive"].replace("Doorway", scene["neutral"])
    elif problem == "interview":
        scene["neutral"] = "Interviewer: Where?\nGuest:"
    elif problem == "missing-verse":
        first["explicit"] = first["explicit"].split("[Verse")[0]
    else:
        first["positive"] = first["positive"].replace("Still here", "...")
    with pytest.raises(ValueError):
        prepare_song_scene(scene)


def test_song_stops_after_a_verse_without_splitting_the_entry():
    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids)))

    def stops(prompt, continuation):
        boundary = PassageEnd(tokenizer, len(prompt))
        return boundary(torch.tensor([list(map(ord, prompt + continuation))]), None).item()

    prefix = song_prefix("Paper Birds")
    for prompt in (prefix, prepare_song_scene(row())["treatments"][0]["positive"] + "\n\n" + prefix):
        for partial in ("Style: spare duet, guitar.\n", BODY.split("[Verse")[0] + "\n",
                        BODY.rsplit("\n", 1)[0] + ".\n", BODY):
            assert not stops(prompt, partial)
        assert stops(prompt, BODY + "\n")
        assert stops(prompt, "A song about saying goodbye.\n")
    assert stops("Interviewer: What did you wear?\nGuest:", "Style: casual\n")
