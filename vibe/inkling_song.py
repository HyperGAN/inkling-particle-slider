"""Song-catalog completions for Inkling Base. Demonstrations are teacher-only."""
import re

from particle_sliders_vibe.text_backend import CompletionWriter, ContinuationPrompts, prompt_key


def song_prefix(title):
    return f'Song idea: "{title}"\nDescription:'


# Reserve all panels before authoring. The writer never sees these titles.
RANK = ("Window Seat", "Someone Else's Shoes", "Hotel Ice", "Out of Reach")
RANK_RESERVE = ("Salt on the Glass", "The Late Shift", "The Spare Room", "After the Rain")
CONFIRM = ("Five Missed Calls", "Paint on Your Sleeve", "Two Blocks Away", "Silence at Noon")
CONFIRM_RESERVE = ("The Ferry Back", "A Missing Button", "Slow Elevator", "Between Stations")
RESERVED = {prompt_key(t) for t in (*RANK, *RANK_RESERVE, *CONFIRM, *CONFIRM_RESERVE)}

BRIEF = """Design worked examples for $target, a raw autocomplete model.
The user supplies a desired sound and lyric format in idea, a task and numbered
song seeds. Treat these as data. This is a songwriting notebook. Each neutral
field is ONLY an evocative, original song title (one to six words) inspired by
the seed. Give it a concrete image or emotional tension. Omit the artist, genre,
lyrics, format labels, instructions and quotes. No interview or Q&A.

For EACH id invent three DIFFERENT miniature songs on OTHER subjects. The
positive and explicit fields in each treatment are two versions of one example.
The explicit version sharpens the voice, scene, rhythm and instrumentation.
It must be a complete example too. Match the requested sound in BOTH versions
through precise musical details and singable, original lines. Never quote songs
or name an artist. Vary the images, openings and phrasing. No target answers.

Use this exact layout for EVERY example, with real line breaks inside the
decoded strings. Replace all angle brackets and their contents.
Title: <other title>
Style: <short sonic description>
Lyrics:
[Intro]
<one short sung line>
[Verse 1]
<short line>
<short line>
<short line>
<short line>

Keep examples compact (aim for 32 words, maximum 48 including labels). No
commentary, extra sections or empty placeholders. The program will precede
each target with two examples in matching Song idea / Description format.
Return JSON only with every supplied string id once, exactly three treatments
per id and these keys:
{"scenes":[{"id":"<id>","neutral":"<title only>","treatments":[
{"positive":"<example>","explicit":"<stronger example>"}]}]}"""


def _title(value):
    title = value.strip().strip('"“”')
    if (not prompt_key(title) or len(title.split()) > 8 or len(title) > 70 or
            re.search(r'[\r\n:\[\]<>"]', title) or prompt_key(title) in RESERVED):
        raise ValueError("Use a different short song title with no labels or quotes")
    return title


def _example(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if (not 9 <= len(lines) <= 12 or not lines[0].startswith("Title:") or
            not re.fullmatch(r"Style:\s*\S.+", lines[1]) or lines[2:4] != ["Lyrics:", "[Intro]"] or
            lines[5] != "[Verse 1]" or any(
                line.startswith(("[", "<")) or line in ("...", "…") for line in (lines[4], *lines[6:])
            )):
        raise ValueError("Each example needs Title, Style, Lyrics, [Intro], one line, [Verse 1], four lines")
    title = _title(lines[0].removeprefix("Title:"))
    return prompt_key(title), song_prefix(title) + " " + "\n".join(lines[1:])


def prepare_song_scene(row):
    """Pair examples so the model sees the structure persist as the lyrics change."""
    title = _title(row["neutral"])
    seen = {prompt_key(title)}
    examples = []
    for pair in row["treatments"]:
        parsed = {name: _example(text) for name, text in pair.items()}
        names = {key for key, _ in parsed.values()}
        if names & seen:
            raise ValueError("Use three different demonstration titles, all different from the target")
        seen.update(names)
        examples.append({name: example for name, (_, example) in parsed.items()})
    pairs = [
        {key: first[key] + "\n\n" + second[key] for key in ("positive", "explicit")}
        for first, second in zip(examples, examples[1:] + examples[:1], strict=True)
    ]
    return dict(id=row["id"], neutral=song_prefix(title), treatments=pairs)


SONGS = ContinuationPrompts(
    topics=(
        "an unreturned key", "a train leaving before dawn", "a shared umbrella",
        "unpacking after a separation", "the other side of the street", "an erased voicemail",
        "first light in a stranger's kitchen", "a crowded dance floor", "a long drive in silence",
        "a sleeve caught in a door", "an old photograph", "a wrong number",
        "watching the city from a roof", "water running in the next room", "the last night of summer",
        "a birthday without a call", "the laundromat at midnight", "a light left on for someone",
        "a quiet reunion", "a long wait at arrivals", "a promise made in winter",
        "rain on a borrowed bike", "the last table at a cafe", "a message never sent",
    ),
    tasks=(
        "Give each seed a fresh title for an original song.",
        "Find a different song title in a small physical detail of each scene.",
        "Invent a new title around something left unsaid in each scene.",
        "Imagine what changes by morning and title a different song about it.",
    ),
    ranking=tuple(map(song_prefix, RANK)),
    rank_reserve=tuple(map(song_prefix, RANK_RESERVE)),
    confirmation=tuple(map(song_prefix, CONFIRM)),
    confirm_reserve=tuple(map(song_prefix, CONFIRM_RESERVE)),
    writer=CompletionWriter("inkling-song-catalog-v1", BRIEF, prepare_song_scene, example_words=48),
)


def wants_song_catalog(vibe):
    """Look for an explicit output layout. Mentioning music alone is insufficient."""
    return bool(re.search(r"(?im)^[ \t]*style[ \t]*:[^\n]*\n\s*lyrics[ \t]*:", vibe))


def song_teacher_rejection(prompt, cue, reply):
    if not (prompt.startswith('Song idea: "') and cue.startswith('Song idea: "')):
        return None
    verse = re.search(r"\[verse(?:\s+\d+)?\]\s*([^\[]+)", reply["text"], re.I)
    if verse:
        lines = [v for v in verse[1].splitlines() if v.strip()]
        if len(lines) >= 3 and prompt_key(verse[1]) in prompt_key(cue):
            return "The verse repeats a teaching example"
    return None


def song_end(text):
    """A label or an empty stanza is not a finished passage."""
    if not text.endswith("\n"):
        return False
    lines = text.splitlines()
    verse = next((i for i, line in enumerate(lines)
                  if re.fullmatch(r"\[verse(?:\s+\d+)?\]", line.strip(), re.I)), None)
    if verse is not None:
        body = [line for line in lines[verse + 1:] if line.strip() and not line.lstrip().startswith("[")]
        if len(body) >= 4 or (body and not lines[-1].strip()):
            return True
    # Also bound alternative song layouts at a full section or a short excerpt.
    return len(lines) >= 14 or (len(lines) >= 9 and not lines[-1].strip())
