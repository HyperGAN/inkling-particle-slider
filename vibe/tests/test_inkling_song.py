"""Exercises real format selection without a writer credential or a GPU."""
from types import SimpleNamespace

import pytest
import torch

from inkling_base import BACKEND, PROMPTS, PassageEnd
from inkling_song import (
    EXCERPTS, SONGS, full_song_rejection, prepare_excerpt_scene, prepare_song_scene,
    song_end, song_prefix, song_teacher_rejection,
)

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
    assert BACKEND.select_completion(LAYOUT + "\nOnly the first verse") is EXCERPTS
    assert BACKEND.select_completion(LAYOUT + "\nKeep going to [Outro]") is SONGS
    assert SONGS.writer.batch_size == 1
    assert "whole original song" in SONGS.writer.instructions
    assert len(SONGS.topics) == 24
    for panel in (SONGS.ranking, SONGS.rank_reserve, SONGS.confirmation, SONGS.confirm_reserve):
        assert len(panel) == 4
        for prompt in panel:
            assert prompt.startswith("Song idea:") and prompt.endswith("Description:")
            assert "Style:" not in prompt and "Lyrics:" not in prompt
            assert "Interviewer" not in prompt


def test_explicit_excerpts_rotate_distinct_paired_examples_only_in_cues():
    scene = prepare_excerpt_scene(row())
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
        prepare_excerpt_scene(scene)


def test_short_excerpt_boundary_is_opt_in():
    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids)))

    def stops(prompt, continuation):
        boundary = PassageEnd(tokenizer, len(prompt))
        return boundary(torch.tensor([list(map(ord, prompt + continuation))]), None).item()

    prefix = song_prefix("Paper Birds")
    for prompt in (prefix, prepare_excerpt_scene(row())["treatments"][0]["positive"] + "\n\n" + prefix):
        for partial in ("Style: spare duet, guitar.\n", BODY.split("[Verse")[0] + "\n",
                        BODY.rsplit("\n", 1)[0] + ".\n", BODY):
            assert not stops(prompt, partial)
        assert stops(prompt, BODY + "\n") is (prompt != prefix)
        assert stops(prompt, "A song about saying goodbye.\n")
    assert stops("Interviewer: What did you wear?\nGuest:", "Style: casual\n")


SONG = """Style: Breath and strings in the small hours, an intimate tenor and a warm alto trading lines over a quiet guitar and an electronic kick.
Lyrics:
[Intro]
The first boat leaves at seven
The last boat waits for me

[Verse 1]
I set a place beside the window
You carried in a yellow chair
We always had a view of water
Until they built the houses there
[Chorus]
Save me the last dance before the crossing
Hold me in the lantern light
Tell me something you remember
When the water turns to white
[Verse 2]
I counted all the people passing
You saw a woman with a rose
She stepped across the painted border
And disappeared among the coats
[Chorus]
Save me the last dance before the crossing
Hold me in the lantern light
Tell me something you remember
When the water turns to white
[Bridge]
A hand against the window
A bell across the bay
[Verse 3]
The captain took my empty ticket
I took your jacket from the rail
We walked a mile along the water
And turned to watch the boat set sail
[Outro]
The first boat leaves at seven
I have a little time"""


def full_row():
    scene = row()
    for i, pair in enumerate(scene["treatments"]):
        pair["positive"] = f"Title: Blue {i}\n" + SONG.replace("window", ("mirror", "curtain", "doorway")[i])
        pair["explicit"] = SONG.splitlines()[0].replace("strings", ("low cello", "looping bass", "glassy piano")[i])
    return scene


def test_full_song_writer_keeps_whole_demonstrations_and_revises_the_style_only():
    scene = prepare_song_scene(full_row())
    assert scene["neutral"] == song_prefix("Paper Birds")
    for pair in scene["treatments"]:
        a, b = pair["positive"], pair["explicit"]
        assert a.count("Song idea:") == b.count("Song idea:") == 1
        assert a.split("Lyrics:")[0] != b.split("Lyrics:")[0]
        assert a.split("Lyrics:")[1] == b.split("Lyrics:")[1]
        assert "Paper Birds" not in a + b
        assert all(s.count("[Verse ") == 3 and "[Outro]" in s for s in (a, b))
        assert "repeats a teaching example" in song_teacher_rejection(
            scene["neutral"], a, dict(text=SONG, finish_reason="stop"))


def test_complete_song_boundary_passes_the_first_verse_and_interior_blank_lines():
    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids)))
    cue = prepare_song_scene(full_row())["treatments"][0]["positive"]
    for prefix in (song_prefix("Another Title"), cue + "\n\n" + song_prefix("Another Title")):
        stop = PassageEnd(tokenizer, len(prefix))
        def finished(text):
            return stop(torch.tensor([list(map(ord, prefix + text))]), None).item()
        for i, character in enumerate(SONG):
            if character == "\n":
                assert not finished(SONG[:i+1])
        assert not finished(SONG + "\n")
        assert finished(SONG + "\n\n")
        assert finished(SONG + "\n[End]")
        assert finished("A song about the sea.\n")
    assert not full_song_rejection(SONG)
    assert not full_song_rejection(SONG + "\n[End]")
    assert song_end("Here we go\n" * 6)


@pytest.mark.parametrize("problem", ["excerpt", "empty-outro", "missing-verse", "repeat", "short-style", "truncated", "tiny", "copy"])
def test_full_songs_reject_incomplete_and_degenerate_teachers(problem):
    text = SONG
    if problem == "excerpt":
        text = BODY
    elif problem == "empty-outro":
        text = text.split("[Outro]")[0] + "[Outro]"
    elif problem == "missing-verse":
        text = text.replace("[Verse 3]", "[Break]")
    elif problem == "repeat":
        text = text.split("[Verse 3]")[0] + "[Verse 3]" + text.split("[Verse 1]")[1].split("[Chorus]")[0] + "[Outro]\nGoodbye"
    elif problem == "short-style":
        text = text.replace(SONG.splitlines()[0], "Style: Soft guitar")
    elif problem == "tiny":
        text = "\n".join(line if line.startswith(("Style:", "Lyrics:", "[")) else f"Line {i}" for i, line in enumerate(text.splitlines()))
    cue = song_prefix("Other Song") + (" " + SONG if problem == "copy" else " [Outro]")
    reply = dict(text=text, finish_reason="length" if problem == "truncated" else "stop")
    assert song_teacher_rejection(song_prefix("Paper Birds"), cue, reply)


def test_large_prefill_uses_a_bounded_chunk_without_changing_small_inputs():
    from inkling_base import InklingBaseModel
    for length in (256, 2048):
        assert not InklingBaseModel.completion_options(None, "prompt", "", length)
    assert InklingBaseModel.completion_options(None, "prompt", "", 16384) == {"prefill_chunk_size": 512}


def test_teacher_copy_guard_applies_only_to_hidden_lyrics_and_keeps_new_hooks():
    from inkling_base import InklingBaseModel

    def encode(text, **kwargs):
        assert text == "\n[Outro]\nTake the last train"
        assert kwargs == dict(add_special_tokens=False, return_tensors="pt")
        return {"input_ids": torch.arange(10).reshape(1, 10)}

    host = SimpleNamespace(tokenizer=encode)
    cue = song_prefix("The Last Train") + " Style: sparse\nLyrics:\n[Outro]\nTake the last train"
    target = song_prefix("Red Shoes")
    options = InklingBaseModel.completion_options(host, target, cue, 100)
    guard, variation = options["logits_processor"]
    scores = guard(torch.arange(7).reshape(1, 7), torch.zeros(1, 16))
    assert scores[0, 7].isneginf() and scores.isfinite().sum() == 15
    hook = torch.tensor([[11, 12, 13, 14] * 3])
    assert guard(hook, torch.zeros(1, 16)).isfinite().all()
    assert not InklingBaseModel.completion_options(host, target, "", 100)
    assert not InklingBaseModel.completion_options(host, "Interviewer: Hola\nGuest:", cue, 100)


def test_verse_variation_applies_after_the_prefix_and_only_inside_verses():
    from inkling_base import VerseVariation

    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids)))
    prefix = "Song idea: Old title\n[Verse 1]\nA light in the hallway"
    processor = VerseVariation(tokenizer, len(prefix))

    def allowed(body, char):
        ids = torch.tensor([list(map(ord, prefix + body))])
        scores = processor(ids, torch.zeros(1, 128))
        return scores[0, ord(char)].isfinite().item()

    assert allowed("[Verse 1]\nA light in the hallwa", "y")
    body = "[Verse 1]\nI was waiting by the door\n"
    assert not allowed(body + "[Verse 2]\nI was waiting by the doo", "r")
    for heading in ("[Chorus]", "[Final Chorus]", "[Outro]", "[Bridge]"):
        assert allowed(body + heading + "\nI was waiting by the doo", "r")
    assert allowed(body + "[Verse 2]\nSomething changed\n[Choru", "s")


@pytest.mark.parametrize("split", ["Style:", "Lyrics:", "[Verse 1]", "[Verse 2]", "[Outro]"])
def test_resume_partial_song_across_blank_lines_without_counting_its_title_as_a_new_entry(split):
    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids)))
    offset = SONG.index(split) + len(split)
    for prefill in (song_prefix("The Ferry") + " ", song_prefix("A") + " " + SONG + "\n\n" + song_prefix("B") + " "):
        prefix = prefill + SONG[:offset]
        stop = PassageEnd(tokenizer, len(prefix))
        def finished(suffix):
            return stop(torch.tensor([list(map(ord, prefix + suffix))]), None).item()

        continuation = SONG[offset:]
        for i, ch in enumerate(continuation):
            if ch == "\n":
                assert not finished(continuation[:i+1])
        assert finished(continuation + "\n\n")
        assert finished(continuation + "\nSong idea:")


def test_long_lyric_continuation_passes_old_budgets_and_ends_only_after_the_outro():
    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids)))
    prefix = "Style: A slow duet.\nLyrics:\n[Intro]\nA cold wave\n\n[Verse 1]\n"
    stop = PassageEnd(tokenizer, len(prefix))
    body = "".join(f"We found the number {i} on the door\n" for i in range(430))
    assert 12_000 < len(body) < 16_300
    def finished(suffix):
        return stop(torch.tensor([list(map(ord, prefix + suffix))]), None).item()

    assert not finished(body)
    assert not finished(body + "\n[Outro]\nI took the last one home\n")
    assert finished(body + "\n[Outro]\nI took the last one home\n\n")


def test_runaway_phrase_stops_in_one_line_even_before_the_first_lyric():
    prefix = song_prefix("Off the Pier")
    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids)))
    stop = PassageEnd(tokenizer, len(prefix))
    phrase = " A low whistle bends across the room while a distant drum keeps time."
    lead = " Style: The voice starts alone."
    loop = lead + phrase * 4

    def finished(text):
        return stop(torch.tensor([list(map(ord, prefix + text))]), None).item()

    assert not finished(lead + phrase * 2)
    assert finished(loop)
    assert finished(loop + "\n")
    assert finished(" Style: The keys" + " drift" * 70)
    assert not finished(" Style: " + ", ".join(f"bar {i} changes to a muted chord" for i in range(480)))
    assert not finished(" Style: One guitar.\nLyrics:\n[Chorus]\n" + (phrase + "\n") * 4)
    complete = SONG.replace("Style:", "Style:" + phrase * 4)
    assert "repeats" in full_song_rejection(complete)
    assert "repeats" in song_teacher_rejection(
        prefix, song_prefix("Another Boat") + " [Outro]", dict(text=complete, finish_reason="stop")
    )


def test_an_explicit_full_example_protects_a_new_title_only():
    from inkling_base import InklingBaseModel, VerseVariation

    seen = []

    def encode(text, **kwargs):
        seen.append(text)
        return {"input_ids": torch.arange(12).reshape(1, 12)}

    host = SimpleNamespace(tokenizer=encode)
    prefix = song_prefix("Clay Pot") + " " + SONG
    next_title = song_prefix("Loose Coins")
    prompt = prefix + "\n\n" + next_title
    visible = InklingBaseModel.completion_options(host, prompt, "", 2150)
    hidden = InklingBaseModel.completion_options(host, next_title, prefix, 2150)
    assert visible["prefill_chunk_size"] == 512
    assert seen == [SONG.partition("Lyrics:")[2]] * 2
    assert isinstance(visible["logits_processor"][1], VerseVariation)
    for options in (visible, hidden):
        guard, variation = options["logits_processor"]
        assert variation.prompt_length == 2150
        scores = guard(torch.arange(7).reshape(1, 7), torch.zeros(1, 16))
        assert scores[0, 7].isneginf() and scores.isfinite().sum() == 15
    for ordinary in (
        next_title, prefix, prefix + "\n\n" + song_prefix("Clay pot"),
        prompt + " Style: My second draft", prompt.replace("[Outro]", "[Instrumental]"),
        "Interview:\n" + prompt, prefix + "\n\nInterviewer: Where were you?",
    ):
        assert not InklingBaseModel.completion_options(host, ordinary, "", 440)
    assert not InklingBaseModel.completion_options(host, prompt, "unrelated", 440)
    assert len(seen) == 2


def test_stop_a_stalled_catalog_answer_before_any_style_heading():
    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids)))

    def stops(prompt, answer):
        stop = PassageEnd(tokenizer, len(prompt))
        return stop(torch.tensor([list(map(ord, prompt + answer))]), None).item()

    prompt = song_prefix("Carriage return")
    loop = "Acoustic folk, mellow, wistful" + ", introspective, melancholic" * 14
    assert stops(prompt, loop)
    assert stops(prompt, " " * 220)
    assert not stops(prompt, "  ")
    varied = ", ".join(f"room {k} gets a new instrument" for k in range(350))
    assert not stops(prompt, varied)
    assert not stops("Interviewer: What did you hear?\nGuest:", loop)
    # The same line can still return in different sections of a song.
    chorus = "Style: hushed duet\nLyrics:\n[Chorus]\n" + "Until the morning comes\n" * 4
    assert not stops(prompt, chorus + "[Verse 2]\nOutside the door\n" + chorus.split("Lyrics:\n")[1])


def _characters(ids, **kwargs):
    return "".join(map(chr, ids))


def _sample_boundary():
    from inkling_base import SongIdeaEnd
    tokenizer = SimpleNamespace(decode=_characters)
    return SongIdeaEnd(tokenizer).for_prompt(1)


def _stopped(end, text):
    return end(torch.tensor([[0, *map(ord, text)]]), None).item()


def _reply(text, reason="stop"):
    return dict(text=text.strip(), tokens=list(map(ord, text)), finish_reason=reason)


@pytest.mark.parametrize("heading", ["Lyrics:", "lyrics :", "[Intro]", "[Verse 1]", "[Chorus]"])
def test_title_can_lead_to_a_song_after_an_unlabelled_arrangement(heading):
    end = _sample_boundary()
    description = " Two voices crossing in a quiet room."
    fields = description + " A dry rim click enters late.\nTempo: 74 BPM\nKey: D minor\n\n"
    assert not _stopped(end, description)
    for i in range(len(description), len(fields + heading) + 1):
        assert not _stopped(end, (fields + heading)[:i])
    draft = fields + heading + "\n" + SONG.partition("[Intro]\n")[2]
    assert not _stopped(end, draft.split("[Verse 2]")[0])
    assert not _stopped(end, draft + "\n")
    assert _stopped(end, draft + "\n\n")
    reply = _reply(draft + "\n\n")
    assert end.finish(reply) == reply


def test_interactive_song_keeps_all_lyrics_past_a_long_prose_opening():
    end = _sample_boundary()
    first = " A close duet, bass and guitar."
    assert not _stopped(end, first)
    draft = first + "\nLyrics:\n[Intro]\nWe went back\n"
    assert not _stopped(end, draft)
    draft += "[Verse 1]\n" + "".join(f"We came across the door at number {i}\n" for i in range(390))
    assert 12000 < len(draft) < 16384
    assert not _stopped(end, draft)
    assert end.finish(_reply(draft, "length")) == _reply(draft, "length")
    assert _stopped(end, draft + "[Outro]\nWe waved goodbye\n\n")


def test_catalog_lookahead_is_bounded_and_restores_unstructured_prose():
    end = _sample_boundary()
    first = " A song about finding your way home."
    assert not _stopped(end, first)
    extended = first + "".join(f" Line {i}." for i in range(55))
    assert not _stopped(end, extended[:len(first)+383])
    assert _stopped(end, extended[:len(first)+384])
    assert end.finish(_reply(extended)) == _reply(first)
    hidden = dict(_reply(extended), text="")
    assert end.finish(hidden) == hidden


@pytest.mark.parametrize("next_title", ["Song idea:", "Song title:", "Title:", "  Description:"])
def test_interactive_catalog_stops_before_a_second_entry(next_title):
    for text in (" Soft drums and bass.\n", " " + SONG + "\n"):
        end = _sample_boundary()
        assert not _stopped(end, text)
        assert _stopped(end, text + next_title)
        reply = end.finish(_reply(text + next_title))
        assert reply["text"] == text.strip()
        assert _characters(reply["tokens"]).strip() == reply["text"]


def test_interactive_titles_retain_stall_checks_with_or_without_headers():
    for text in (" " * 192, "A muted trumpet" + ", very quiet" * 60, "Lyrics:\n[Chorus]\n" + "Same line\n" * 6):
        assert _stopped(_sample_boundary(), text)


@pytest.mark.parametrize("period", [8, 12, 17, 64])
def test_repeating_outro_stops_at_three_cycles_and_keeps_one_copy(period):
    end = _sample_boundary()
    start = SONG.rstrip() + "\n"
    cycle = "".join(f"Leave the light at number {i}\n" for i in range(period))
    assert not _stopped(end, start + cycle * 2)
    stalled = start + cycle * 3
    assert not _stopped(end, stalled[:-1])
    assert _stopped(end, stalled)
    kept = end.finish(_reply(stalled))
    assert kept == _reply(start + cycle)
    assert full_song_rejection(kept["text"]) is None
    assert "loop" in full_song_rejection(stalled)
    assert "loop" in full_song_rejection(stalled + "[End]")
    cue = prepare_song_scene(full_row())["treatments"][0]["positive"]
    assert "loop" in song_teacher_rejection(song_prefix("Last Stop"), cue, _reply(stalled))
    prefix = song_prefix("A street lamp")
    stop = PassageEnd(SimpleNamespace(decode=_characters), len(prefix))
    assert stop(torch.tensor([list(map(ord, prefix + stalled))]), None).item()


def test_cycle_check_keeps_normal_chorus_returns_and_long_unfinished_outros():
    chorus = "".join(f"The glimmer at street {i}\n" for i in range(8))
    for draft in (SONG + "\n" + chorus * 2,
                  SONG + "\n" + "".join(f"New line {i}\n" for i in range(500))):
        assert not song_end(draft)
        assert not _stopped(_sample_boundary(), draft)
        assert full_song_rejection(draft) is None
    separated = ("[Chorus]\n" + chorus) * 3
    assert not song_end(separated)
    assert not song_end("[Outro]\n" + chorus * 2 + "New words\n" + chorus)


def test_loop_guard_preserves_short_hooks_and_stops_repeated_punctuation():
    assert song_end("...\n" * 6)
    hook = "Lights below\nSails above\n"
    start = SONG.rstrip() + "\n"
    assert not song_end(start + hook * 11)
    end = _sample_boundary()
    loop = start + hook * 12
    assert _stopped(end, loop)
    assert end.finish(_reply(loop)) == _reply(start + hook)
    assert "loop" in full_song_rejection(loop)


def test_repeat_guard_handles_spacing_and_never_discloses_suppressed_tokens():
    start = " Quiet piano.\nVerse 1:\nThe air grows still\nOutro:\nWe can go now\n"
    cycle = "".join(f"Blue light number {i}\n" for i in range(10))
    stalled = start + cycle + cycle.upper().replace("\n", "!  \r\n") + cycle
    end = _sample_boundary()
    assert _stopped(end, stalled)
    reply = _reply(stalled)
    assert end.finish(reply) == _reply(start + cycle)
    suppressed = dict(reply, text="")
    assert end.finish(suppressed) == suppressed


def test_loop_in_one_section_cannot_qualify_even_if_the_file_continues():
    cycle = "".join(f"The tide rises {i}\n" for i in range(12))
    for lines in (cycle * 3, "Same line\n" * 6):
        assert "loop" in full_song_rejection(SONG.replace("[Verse 2]", lines + "[Verse 2]"))
        assert "loop" in full_song_rejection(SONG + "\n" + lines)


@pytest.mark.parametrize("outro", ["Outro:", "[Outro]", "  OUTRO :", "[Outro - fade]"])
@pytest.mark.parametrize("heading", ["Musical Elements:", "Lyrical Themes:\n", "Production Notes:\r\n"])
def test_interactive_song_stops_before_production_notes_and_keeps_the_whole_outro(outro, heading):
    end = _sample_boundary()
    draft = " A quiet tune.\nKey: D major\nMusical Elements: strings\nLyrics:\nVerse 1:\nAn orange kite\n"
    draft += f"Chorus:\nLet it rise\n{outro}\nWe let out the line\nAnd watched it fly\n"
    for i in range(1, len(draft) + 1):
        assert not _stopped(end, draft[:i])
    assert _stopped(end, draft + heading)
    reply = end.finish(_reply(draft + heading))
    assert reply["text"] == draft.strip()
    assert _characters(reply["tokens"]).strip() == reply["text"]
    assert reply["finish_reason"] == "stop"


def test_plain_outro_needs_lyrics_and_a_boundary():
    end = _sample_boundary()
    title = "A tune.\nVerse 1:\nThe string runs out\n\nOutro:\n"
    assert not _stopped(end, title + "\n")
    assert not _stopped(end, title + "Look up:\n")
    assert not _stopped(end, title + "The wind shifts\nKey to the door:\n")
    assert not _stopped(end, title + "The wind shifts\n")
    assert _stopped(end, title + "The wind shifts\nGoodbye\r\n\r\n")
    assert not _stopped(_sample_boundary(), "Style: quiet\nLyrics:\n[Intro]\nTempo: 64\n")


def test_interactive_stopping_is_request_local_and_preserves_the_prompt(monkeypatch):
    from inkling_base import InklingBaseModel, SongIdeaEnd, VerseVariation

    bare = song_prefix("Red Pen")
    tokenizer = SimpleNamespace(decode=_characters)
    host = object.__new__(InklingBaseModel)
    host.tokenizer = tokenizer
    calls = []

    def reply(reader, prompt, **kwargs):
        stop = reader.completion_stop(len(prompt))
        options = reader.completion_options(prompt, kwargs.get("cue", ""), len(prompt))
        calls.append((prompt, kwargs, type(stop), options))
        return _reply("Soft drums.")

    monkeypatch.setattr(InklingBaseModel, "reply", reply)
    strengths = {"acoustic": 0.5}
    for prefix in (bare, 'Song title: Blue Sky\r\nDescription:  '):
        assert host.interactive_reply(prefix, strengths=strengths) == _reply("Soft drums.")
        p, opts, end, generation = calls.pop()
        assert (p, opts, end) == (prefix, {"strengths": strengths}, SongIdeaEnd)
        variation, = generation["logits_processor"]
        assert isinstance(variation, VerseVariation)
    assert type(host.completion_stop(len(bare))) is PassageEnd
    host.reply(bare)
    host.interactive_reply(bare, cue="a separate example")
    host.interactive_reply(bare + " Style: So far")
    host.interactive_reply("Interviewer: Sing?\nGuest:")
    host.interactive_reply("Other notes\n\n" + bare)
    assert len(calls) == 5
    assert all(stop is PassageEnd and not options for _, _, stop, options in calls)


def test_visible_song_stops_before_an_unrequested_new_title(monkeypatch):
    from inkling_base import InklingBaseModel, SongIdeaEnd, VerseVariation

    class Tokenizer:
        decode = staticmethod(_characters)

        def __call__(self, text, **kwargs):
            assert text == SONG.partition("Lyrics:")[2]
            return {"input_ids": torch.tensor([list(map(ord, text))])}

    host = object.__new__(InklingBaseModel)
    host.tokenizer = Tokenizer()
    prompt = song_prefix("Crossing") + " " + SONG + "\n\n" + song_prefix("After the Storm")

    def reply(reader, prefix, **kwargs):
        assert prefix == prompt
        end = reader.completion_stop(len(prefix))
        assert isinstance(end, SongIdeaEnd)
        guard, variation = reader.completion_options(prefix, "", len(prefix))["logits_processor"]
        assert isinstance(variation, VerseVariation)
        answer = " Style: Guitar and bass.\nLyrics:\n[Verse 1]\nThe wind has died down\n\nSong idea:"
        assert end(torch.tensor([list(map(ord, prefix + answer))]), None).item()
        return _reply(answer)

    monkeypatch.setattr(InklingBaseModel, "reply", reply)
    result = host.interactive_reply(prompt)
    assert result["text"].endswith("The wind has died down")
    assert _characters(result["tokens"]).strip() == result["text"]
    assert type(host.completion_stop(1)) is PassageEnd


def test_variation_only_targets_a_third_matching_hook_in_the_current_chorus():
    from inkling_base import VerseVariation

    class Tokenizer:
        decode = staticmethod(_characters)

        def __call__(self, text, **kwargs):
            return {"input_ids": list(map(ord, text))}

    def allowed(body, token, *, vary=True):
        variation = VerseVariation(Tokenizer(), 0, interactive=vary)
        scores = variation(torch.tensor([list(map(ord, body))]), torch.zeros(1, 128))
        return scores[0, ord(token)].isfinite().item()

    hook = "Bring me the light\n"
    for header in (
        "[Chorus]\n", "[Final Chorus]\n", "[Chorus - Both]\n", "[Final Chorus - Both - 84 BPM]\n",
        "[CHORUS: Her]\n", "[ Final  Chorus (quietly) ]\n", "[Chorus 2]\n", "[Chorus — Whispered]\n",
    ):
        assert allowed(header + hook + "Bring me", " ")
        assert not allowed(header + hook * 2 + "Bring me", " ")
        assert allowed(header + hook * 2 + "Bring me", " ", vary=False)
        assert allowed(header + hook * 2 + "Follow the", " ")
        assert allowed(header + hook + "Show me the way\nBring me", " ")
        assert allowed(header + hook * 2 + "[Verse 2]\nOnce\n" + header + "Bring me", " ")
        assert not allowed(header + "Wait\nWait\n", "W")
    for header in (
        "[Intro]\n", "[Outro]\n", "[Bridge]\n", "[Final Verse]\n", "[Pre-Chorus]\n",
        "[Post Chorus - Both]\n", "[Chorusless]\n", "[Chorusline]\n", "[Final Chorusline]\n",
    ):
        assert allowed(header + hook * 2 + "Bring me", " ")


@pytest.mark.parametrize("counts", [
    ["once", "twice", "three times", "four times", "five times"],
    ["seven", "eight", "nine", "ten", "eleven"],
    ["eighteen", "nineteen", "twenty", "twenty-one", "twenty two"],
    ["73", "74", "75", "76", "77"],
])
def test_counting_loop_encourages_a_new_line_without_stopping_the_song(counts):
    from inkling_base import VerseVariation, _counting_line

    class Tokenizer:
        decode = staticmethod(_characters)

        def __call__(self, text, **kwargs):
            return {"input_ids": list(map(ord, text))}

    lines = [f"The bell rings {count} and I stay here\n" for count in counts]
    body = "".join(lines)
    assert _counting_line(body) == lines[-1].rstrip()
    assert not _counting_line("".join(lines[:-1]))
    assert not _counting_line(body.rstrip())
    assert not _counting_line(body.replace("stay here", "turn away", 1))
    assert not _counting_line(lines[0] * 5)
    assert not _counting_line("".join(lines[:3]) + "\n" + "".join(lines[3:]))
    assert not _stopped(_sample_boundary(), "Lyrics:\n[Bridge]\n" + body)

    def blocked(text, interactive):
        variation = VerseVariation(Tokenizer(), 0, interactive=interactive)
        ids = torch.tensor([list(map(ord, text))])
        row = variation(ids, torch.zeros(1, 128))[0]
        return torch.where(row.isneginf())[0].tolist()

    bridge = "[Bridge]\n" + body
    assert blocked(bridge, True) == [ord("T")]
    assert not blocked(bridge, False)
    assert not blocked(bridge + "And", True)
    assert not blocked(bridge + "[Outro]\n", True)
    assert not blocked("[Bridge]\n" + "".join(lines[:3]) + "[Outro]\n" + "".join(lines[3:]), True)
