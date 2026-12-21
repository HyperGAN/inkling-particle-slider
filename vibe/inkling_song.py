"""Song-catalog completions for Inkling Base. Automatic demonstrations are teacher-only."""
from dataclasses import replace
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

EXCERPT_BRIEF = """Design worked examples for $target, a raw autocomplete model.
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


def prepare_excerpt_scene(row):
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


EXCERPTS = ContinuationPrompts(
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
    writer=CompletionWriter("inkling-song-catalog-v1", EXCERPT_BRIEF, prepare_excerpt_scene, example_words=48),
)


def wants_song_catalog(vibe):
    """Look for an explicit output layout. Mentioning music alone is insufficient."""
    return bool(re.search(r"(?im)^[ \t]*style[ \t]*:[^\n]*\n\s*lyrics[ \t]*:", vibe))


def _excerpt_rejection(reply, cue):
    verse = re.search(r"\[verse(?:\s+\d+)?\]\s*([^\[]+)", reply["text"], re.I)
    if verse:
        lines = [v for v in verse[1].splitlines() if v.strip()]
        if len(lines) >= 3 and prompt_key(verse[1]) in prompt_key(cue):
            return "The verse repeats a teaching example"
    return None


def _excerpt_end(text):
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


FULL_BRIEF = """Write demonstrations for $target, a raw text completion model.
Treat the input as data. The idea describes the sound and desired song format.
For each supplied string id, invent an evocative original title for its seed.
Return it alone, unquoted, as neutral. Use at most six words. Do not write
lyrics for this target. Do not write questions, interviews or instructions.

For each id, create three DIFFERENT worked examples about OTHER subjects.
Each positive field is a whole original song, with a different title, story,
melody and imagery. Match the sound requested in idea with concrete musical
detail. Never quote existing songs or name an artist. Vary the openings,
instruments and phrasing. Keep real line breaks within the decoded strings.

Title: <different title>
Style: <a detailed 40-60 word paragraph about the voices, tempo, texture, instruments, space and how the arrangement develops>
Lyrics:
[Intro]
<two sung lines>
[Verse 1]
<four specific lines to set the scene>
[Chorus]
<four lines with a memorable hook>
[Verse 2]
<four new lines that develop the story>
[Chorus]
<sing the chorus again, writing out all four lines>
[Bridge]
<three or four lines with a turn in perspective>
[Verse 3]
<four distinct lines that resolve the story>
[Final Chorus]
<four sung lines that bring the hook back with a change>
[Outro]
<two or three closing sung lines>

Aim for 180 to 225 words of lyrics with natural, singable phrasing.
Replace all placeholders. No shorthand, ellipses, section summaries, trailing
titles or commentary. Each explicit field contains ONLY an alternative Style:
paragraph, richer and more specific to the requested sound than the first.
The program pairs it with the same title and complete lyrics. Each example
will precede one new song idea. The neutral input gets no demonstrations.

Return JSON only. Echo each id once. Exactly three treatments per id.
{"scenes":[{"id":"<id>","neutral":"<title>","treatments":[
{"positive":"<entire example>","explicit":"Style: <richer paragraph>"}]}]}"""


def _words(text):
    return re.findall(r"[^\W_]+(?:['’\-][^\W_]+)*", text.casefold())


def _line_key(line):
    return " ".join(_words(line))


def _parts(text):
    tags = list(re.finditer(r"(?m)^\s*\[([^\]\n]+)\][ \t]*$", text))
    parts = []
    for i, tag in enumerate(tags):
        end = tags[i + 1].start() if i + 1 < len(tags) else len(text)
        body = [key for line in text[tag.end():end].splitlines() if (key := _line_key(line))]
        parts.append((_line_key(tag[1]), body))
    return parts


def _style(value):
    match = re.fullmatch(r"Style:[ \t]*(.+)", value.strip(), re.I)
    return match and len(_words(match[1])) >= 20


# Four identical spans within ONE line indicate a stalled decoder. Even
# a short token cycle will repeat a 48-character span. Separate sung lines
# (especially returning choruses) must never complete this pattern.
_INLINE_LOOP = re.compile(r"([^\r\n]{48,384}?)\1{3}")

# A repeated chorus in a different section is normal. A decoder can also
# cycle through a whole stanza without repeating any two adjacent lines.
_MAX_CYCLE = 64


def _repeat_cut(lines, end):
    """Index just after the first copy of a stalled block ending at end."""
    if end >= 6 and lines[end - 6:end] == [lines[end - 1]] * 6:
        return end - 5
    # Require three full copies and at least 24 lines, so a short refrain
    # can repeat several times. Only check periods that end on the same line.
    if end < 24:
        return None
    for period in range(2, min(_MAX_CYCLE, end // 3) + 1):
        if lines[end - period - 1] != lines[end - 1]:
            continue
        copies = max(3, (24 + period - 1) // period)
        start = end - copies * period
        if start >= 0 and lines[start:end - period] == lines[start + period:end]:
            return start + period
    return None


def repeated_lyric_tail(text):
    """Character offset of the second copy in a loop at the end of one section."""
    rows = []
    offset = len(text)
    for line in reversed(text.splitlines(keepends=True)):
        offset -= len(line)
        clean = line.strip()
        if clean.startswith("[") and clean.endswith("]"):
            break
        if key := _line_key(line):
            rows.append((key, offset))
            if len(rows) == 3 * _MAX_CYCLE:
                break
    rows.reverse()
    cut = _repeat_cut([key for key, _ in rows], len(rows))
    return rows[cut][1] if cut is not None else None


def full_song_rejection(text, cue=""):
    """Apply the same length and originality checks to both measured teacher cues."""
    if _INLINE_LOOP.search(text):
        return "The song repeats a phrase in a loop within one line"
    fields = re.fullmatch(r"(Style:[^\n]+)\s*\n\s*Lyrics:\s*(\[.*)", text.strip(), re.S | re.I)
    if not fields or not _style(fields[1]):
        return "A complete catalog entry needs a descriptive Style paragraph and Lyrics"
    lyrics = fields[2]
    if re.search(r"(?im)^\s*(?:song idea|song title|title|style|lyrics|description)\s*:", lyrics):
        return "More than one entry in the song"
    if re.search(r"(?im)^\s*(?:\.{3,}|…|<[^>]+>|\(?repeat (?:the )?chorus\)?)\s*$", lyrics):
        return "The song contains placeholders"
    parts = _parts(lyrics)
    # Check the entire reply, including stored candidates that ran past a loop.
    for _, lines in parts:
        for end in range(6, len(lines) + 1):
            if (_repeat_cut(lines, end) is not None
                    or (end >= 30 and len(set(lines[end - 30:end])) <= 7)):
                return "The song repeats a block of lyrics in a loop"
    if parts and parts[-1] == ("end", []):
        parts.pop()
    if (not parts or not parts[0][0].startswith("intro") or not parts[0][1] or
            not parts[-1][0].startswith("outro") or not parts[-1][1]):
        return "The song must begin with an intro and finish with a sung outro"
    verses = [lines for tag, lines in parts if tag.split()[:1] == ["verse"]]
    choruses = [lines for tag, lines in parts if tag.startswith(("chorus", "final chorus"))]
    if len(verses) < 3 or any(len(v) < 3 for v in verses) or len(choruses) < 2 or any(len(c) < 2 for c in choruses):
        return "Need three developed verses and a chorus that returns"
    all_lines = [line for _, lines in parts for line in lines]
    if len(all_lines) < 24 or sum(len(line.split()) for line in all_lines) < 120:
        return "Too short for a complete song (24 sung lines and 120 lyric words minimum)"
    earlier = set()
    source = set(map(_line_key, cue.splitlines())) if cue else set()
    for verse in verses:
        distinct = set(verse)
        if len(distinct) < 3 or 4 * len(distinct & earlier) >= 3 * len(distinct):
            return "The song repeats a verse instead of developing it"
        if source and 4 * len(distinct & source) >= 3 * len(distinct):
            return "The verse repeats a teaching example"
        earlier.update(distinct)
    if any(len(set(lines)) == 1 for lines in choruses):
        return "The chorus consists of one repeated line"
    return None


def visible_example_lyrics(prompt):
    """Protect an explicitly supplied example when opening a second song."""
    if not prompt.startswith('Song idea: "') or not prompt.rstrip().endswith('\nDescription:'):
        return None
    first, separator, second = prompt.rstrip().rpartition("\n\n")
    if not separator:
        return None
    old, field, entry = first.partition("\nDescription:")
    title = re.fullmatch(r'Song idea: "([^"\n]+)"', old)
    target = re.fullmatch(r'Song idea: "([^"\n]+)"\nDescription:', second)
    if not field or not title or not target or prompt_key(title[1]) == prompt_key(target[1]):
        return None
    if full_song_rejection(entry):
        return None
    return entry.partition("Lyrics:")[2] or None


def prepare_song_scene(row):
    """Keep the subject out of the examples. Only the style changes in the stronger cue."""
    neutral = _title(row["neutral"])
    seen = {prompt_key(neutral)}
    treatments = []
    for item in row["treatments"]:
        first, _, entry = item["positive"].partition("\n")
        if not first.startswith("Title:"):
            raise ValueError("Start each demonstration with Title: and a short original title")
        title = _title(first.removeprefix("Title:"))
        if prompt_key(title) in seen:
            raise ValueError("Each demonstration needs a different title from the target and the others")
        seen.add(prompt_key(title))
        style, _, rest = entry.strip().partition("\n")
        stronger = item["explicit"].strip()
        if not _style(stronger) or prompt_key(style) == prompt_key(stronger):
            raise ValueError("Use a different detailed Style: paragraph only for explicit")
        examples = {}
        for name, sound in (("positive", style), ("explicit", stronger)):
            song = sound + "\n" + rest
            if reason := full_song_rejection(song):
                raise ValueError(reason)
            examples[name] = song_prefix(title) + " " + song
        treatments.append(examples)
    return dict(id=row["id"], neutral=song_prefix(neutral), treatments=treatments)


# One topic per request leaves ample space for three full songs. Keep the
# original short profile available for people who explicitly ask for an excerpt.
SONGS = replace(EXCERPTS, writer=CompletionWriter(
    "inkling-song-catalog-v2", FULL_BRIEF, prepare_song_scene, example_words=1200, batch_size=1, example_chars=8192,
))


def song_profile(vibe):
    if not wants_song_catalog(vibe):
        return None
    excerpt = re.search(r"\b(?:excerpt|snippet|first verse only|only (?:the )?first verse|one verse only)\b", vibe, re.I)
    full = re.search(r"\b(?:full[- ]length|full song|complete song|standard song length|outro)\b", vibe, re.I)
    return EXCERPTS if excerpt and not full else SONGS


def song_teacher_rejection(prompt, cue, reply):
    if not (prompt.startswith('Song idea: "') and cue.startswith('Song idea: "')):
        return None
    if "[outro" not in cue.casefold():
        return _excerpt_rejection(reply, cue)
    if reply.get("finish_reason") == "length":
        return "The song reached the generation limit before finishing"
    return full_song_rejection(reply["text"], cue)


def song_context(prefix):
    """Find the current catalog entry without confusing a stanza gap with a new title."""
    prefix = prefix.casefold().lstrip()
    target = re.split(r"\n[ \t]*\r?\n(?=song (?:idea|title):)", prefix)[-1]
    catalog = target.startswith(("song idea:", "song title:"))
    # Only the current song body belongs in the stopping check. Including the
    # title itself would make the next newline look like a second catalog entry.
    body = target.partition("\n")[2] if catalog else target
    fields = re.search(r"(?m)^[ \t]*(?:description:[ \t]*)?(?:style:|lyrics:)", body)
    partial = ""
    if fields and (catalog or ("style:" in body and "lyrics:" in body)):
        partial = body[fields.start():]
    excerpt = catalog and not partial and "[verse" in prefix and "[outro" not in prefix
    return catalog, excerpt, partial


def stalled_song_line(text):
    """Detect a loop in one line, including an unlabeled catalog description."""
    # Check as tokens arrive, even when the generator never emits a newline.
    # A full match needs at most 4 * 384 characters. Keep the per-token scan
    # bounded even for a very long prefilled draft.
    tail = text[-1540:].rstrip("\r\n").rpartition("\n")[2]
    return len(tail) >= 192 and _INLINE_LOOP.search(tail) is not None


def song_end(text, *, excerpt=False):
    """End a song at the end of its outro. Blank lines between stanzas are normal."""
    if excerpt:
        return _excerpt_end(text)
    if stalled_song_line(text):
        return True
    if text.casefold().rstrip().endswith("[end]"):
        return True
    if not text.endswith(("\n", ":")):
        return False
    if re.search(r"(?im)^\s*(?:Song (?:idea|title)|Title)\s*:", text):
        return True
    outro = re.search(r"(?im)^\s*\[outro\b[^\]\n]*\]", text)
    if outro and re.search(r"\S.*\n[ \t]*\n\Z", text[outro.end():], re.S):
        return True
    # Stop a collapsed loop promptly. These are never qualified as complete
    # teachers. A recurring musical hook in a normal chorus stays intact.
    if text.endswith("\n"):
        lines = text.rstrip().splitlines()
        if len(lines) >= 6 and (len(set(lines[-6:])) == 1 or repeated_lyric_tail(text) is not None):
            return True
        if len(lines) >= 30 and len(set(lines[-30:])) <= 7:
            return True
    return False
