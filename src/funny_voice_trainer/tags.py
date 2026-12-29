"""A small tag language for how a line is said. The exact rules are in docs/voice-api.md.

    <angry>...</angry>   a mood the voice was trained on
    <mood:slow>          a mood whose name is also a tag, or does not start with a letter
    <slow>, <fast>       pace, alone or with a mood: <sad slow>...</sad>
    <long>so</long>      draws a word out, by spelling it "sooooo"
    <pause>, <pause 2>   silence, in seconds
    <hmm>, <haha> ...    a sound; see SOUNDS

A tag lasts until it is closed, by its name or ``</>``, or the line ends. The line is cut
wherever mood or pace changes, each part is spoken separately, and the parts are joined.

``parse`` never speaks or loads anything. It is forgiving unless ``strict``, which also
reports tags that would otherwise be guessed at or ignored. When forgiving, a mood the voice
lacks is replaced by ``normal`` and listed in ``Line.notes``.
"""

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from .errors import InvalidInput
from .library import clean_mood

GRAMMAR_VERSION = "1.0"
"""Changes when text that is valid today would mean something else or stop being valid."""
FALLBACK_MOOD = "normal"
PACES = {"slow": 0.75, "fast": 1.3}
SOUNDS = {"hmm": "Hmmmm...", "haha": "Ha ha ha ha!", "ugh": "Uuuugh!", "sigh": "Haaaah..."}
PAUSE = 0.7
MAX_PAUSE = 10
TRANSITION_GAP = 0.2
"""Silence where mood or pace changes and there is no pause tag."""
_PREFIX = "mood:"
_TAG = re.compile(r"<(/?)((?:[^\W\d_][^<>]{0,60})?)>")
_LONG = re.compile(r"<long>([^<>]*)</(?:long)?>", re.IGNORECASE)
_BROKEN = re.compile(r"<(?=/|[^\W\d_])[^<>]*>?")
"""What looks like a tag but is not one. A < before a space or a number is ordinary text."""
_SPACED = re.compile(r"<\s+/?\s*([^\W\d_][^<>]*)>|</\s+([^\W\d_][^<>]*)>")


@dataclass(frozen=True)
class Problem:
    code: str
    """Stable name for programs. The message is for people and may be reworded."""
    message: str
    start: int | None = None
    """Where in the submitted text, in characters from 0, or None if it is not about one place."""
    end: int | None = None


class TagError(InvalidInput):
    """Tagged text that cannot be spoken. ``problems`` lists everything wrong with it."""

    def __init__(self, problems: Sequence[Problem]):
        super().__init__(problems[0].message)
        self.problems = tuple(problems)


@dataclass(frozen=True)
class Part:
    text: str
    mood: str
    speed: float = 1.0
    silence: float = 0.0
    """Seconds of silence before this part."""
    explicit_pause: bool = False
    """Whether that silence was asked for with a pause tag."""
    silence_after: float = 0.0
    """Seconds of silence after the last part."""


@dataclass(frozen=True)
class Line:
    parts: tuple[Part, ...]
    problems: tuple[Problem, ...]
    notes: tuple[str, ...] = ()
    """What was replaced so that the line could still be spoken, for people to read."""


@dataclass
class _Span:
    name: str
    mood: str
    speed: float
    start: int = 0
    end: int = 0
    known: bool = True
    named: bool = True
    """Whether the tag names a mood."""
    paced: bool = False
    spoken: bool = False


@dataclass(frozen=True)
class _Name:
    """What the words in a mood or pace tag mean."""

    mood: str | None
    known: bool
    paces: list[str] = field(default_factory=list)


def split_line(text: str, mood: str) -> list[Part]:
    """The parts of a line, without checking moods or pace against a voice."""
    line = parse(text, mood)
    if line.problems:
        raise TagError(line.problems)
    return list(line.parts)


def check_gap(seconds: float) -> float:
    if not (math.isfinite(seconds) and 0 <= seconds <= MAX_PAUSE):
        raise InvalidInput(f"The transition gap must be from 0 to {MAX_PAUSE} seconds.")
    return seconds


def parse(
    text: str,
    mood: str,
    moods: Sequence[str] | None = None,
    *,
    strict: bool = False,
    supports_speed: bool = True,
    transition_gap: float = TRANSITION_GAP,
    voice: str = "This voice",
    engine: str = "This voice's engine",
) -> Line:
    """Split a line into parts and list what is wrong with it.

    ``mood`` is used outside mood tags. ``moods`` are the voice's own labels; without them
    any name is accepted. ``voice`` and ``engine`` are only used in messages.
    """
    problems: dict[tuple, Problem] = {}
    parts: list[Part] = []
    notes: dict[str, str] = {}
    position, piece = 0, ""
    waiting, pause_start, joined = 0.0, 0, False

    def problem(code: str, message: str, start: int | None = None, end: int | None = None) -> None:
        problems.setdefault((code, start), Problem(code, message, start, end))

    def bad_mood(span: _Span) -> None:
        problem("unavailable_mood", f'{voice} was not trained for mood "{span.mood}". Available: {", ".join(moods or ()) or "none"}.',
                *((span.start, span.end) if span.end else ()))

    def bad_pace(span: _Span) -> None:
        problem("unsupported_pace", f"{engine} cannot change pace. Remove the {' and '.join(PACES)} tags.", span.start, span.end)

    def finish() -> None:
        nonlocal waiting, piece, joined
        spaced, words = piece[:1].isspace(), " ".join(unicodedata.normalize("NFC", piece).split())
        ends_spaced, piece = piece[-1:].isspace(), ""
        if any(character.isalnum() for character in words):
            span = spans[-1]
            for outer in spans:
                outer.spoken = True
            said_mood = span.mood
            if not span.known and (strict or not moods):
                bad_mood(span)
            elif not span.known:
                said_mood = fallback
                notes[span.mood] = f'{voice} has no mood "{span.mood}". Used "{fallback}" instead.'
            if span.speed != 1 and not supports_speed:
                bad_pace(next(s for s in reversed(spans) if s.paced))
            last = parts[-1] if parts else None
            if last and not waiting and (last.mood, last.speed) == (said_mood, span.speed):  # One phrase: no cut, no gap.
                space = " " if spaced or joined or words[0] not in ",.!?;:…)’”'\"" else ""
                parts[-1] = replace(last, text=last.text + space + words)
            else:
                parts.append(Part(words, said_mood, span.speed, waiting or (transition_gap if parts else 0.0), waiting > 0))
            waiting, joined = 0.0, ends_spaced
        elif words and parts and not waiting:  # Punctuation after a closing tag belongs to the words before it.
            parts[-1] = replace(parts[-1], text=parts[-1].text + words)
            joined = ends_spaced
        elif not words and spaced:
            joined = True

    default = _resolve(mood, moods, whole=True)
    spans = [_Span("", default.mood, 1.0, known=default.known)]
    # A voice trained without "normal" uses the mood chosen for the line, or else its first one.
    fallback = _resolve(FALLBACK_MOOD, moods, whole=True)
    fallback = fallback.mood if fallback.known else default.mood if default.known else next(iter(moods or ()), "")
    if strict and not default.known:
        bad_mood(spans[0])

    while tag := _TAG.search(text, position):
        start, end = tag.span()
        piece += text[position:start]
        position = end
        closing, name = tag[1], " ".join(unicodedata.normalize("NFC", tag[2]).lower().split())
        words = name.split()
        first = words[0] if words else ""
        if first in SOUNDS:
            piece += "" if closing else f" {SOUNDS[first]} "
            if strict and closing:
                problem("unexpected_closing_tag", f"<{first}> is a sound and has no closing tag.", start, end)
            elif strict and len(words) > 1:
                problem("unexpected_argument", f"Write <{first}> on its own. For a mood with this name, write <{_PREFIX}{name}>.", start, end)
        elif first == "pause":
            if closing:
                if strict:
                    problem("unexpected_closing_tag", "<pause> has no closing tag.", start, end)
                continue
            finish()
            seconds = _seconds(words[1:])
            if seconds is None:
                problem("invalid_pause", f"Write a pause like <pause> or <pause 1.5>, up to {MAX_PAUSE} seconds.", start, end)
                continue
            pause_start = pause_start if waiting else start
            waiting += seconds
            if waiting > MAX_PAUSE + 1e-9:
                problem("pause_too_long", f"Pauses next to each other add up. Together they can be at most {MAX_PAUSE} seconds.", pause_start, end)
        elif first == "long":
            if not closing and (long := _LONG.match(text, start)):
                inside = unicodedata.normalize("NFC", long[1])
                piece += re.sub(r"[^\W\d_][\w'’]*", _draw_out, inside)
                position = long.end()
                if strict and not any(character.isalnum() for character in inside):
                    problem("empty_tag", "There are no words inside this tag.", start, end)
            else:
                problem("invalid_long", "Put <long> and </long> around the words to draw out, with no other tags between them.", start, end)
        elif closing or not words:
            finish()
            if strict:
                _check_closing(closing, name, spans, moods, problem, start, end)
            if len(spans) > 1:
                spans.pop()
        else:
            finish()
            found, outer = _resolve(name, moods), spans[-1]
            span = _Span(
                name, outer.mood if found.mood is None else found.mood, PACES[found.paces[-1]] if found.paces else outer.speed, start, end,
                outer.known if found.mood is None else found.known, found.mood is not None, bool(found.paces),
            )
            spans.append(span)
            if strict:
                if span.named and not span.known:
                    bad_mood(span)
                if span.paced and not supports_speed:
                    bad_pace(span)
                if len(found.paces) > 1:
                    problem("conflicting_pace", f"Use one of {' and '.join(PACES)} in a tag, not several.", start, end)
    piece += text[position:]
    finish()

    if strict:
        for span in spans[1:]:
            problem("unclosed_tag", f"Close this tag with </{span.name}> or </>.", span.start, span.end)
        _check_leftovers(text, moods, problem)
    if parts:
        parts[-1] = replace(parts[-1], silence_after=waiting)
    else:
        problem("no_words", "There are no words to say.")
    ordered = sorted(problems.values(), key=lambda p: (p.start is None, p.start or 0))
    return Line(tuple(parts), tuple(ordered), tuple(notes.values()))


def mood_tag(label: str, moods: Sequence[str]) -> str | None:
    """The words to put in a tag for this mood, or None if no tag can reach it."""
    for name in (label, _PREFIX + label):
        line = parse(f"<{name}>a</{name}>", label, moods, strict=True)
        if not line.problems and [(part.text, part.mood, part.speed) for part in line.parts] == [("a", label, 1.0)]:
            return name
    return None


def _resolve(name: str, moods: Sequence[str] | None, whole: bool = False) -> _Name:
    """Match a tag's words to one of the voice's labels. ``whole`` means they can only be a label."""

    def find(wanted: str) -> str | None:
        wanted = clean_mood(wanted) if wanted.strip() else ""
        if moods is None:
            return wanted or None
        return next((label for label in moods if clean_mood(label) == wanted), None)

    if whole:
        found = find(name)
        return _Name(found or clean_mood(name), found is not None)
    if name.startswith(_PREFIX):
        wanted = name.removeprefix(_PREFIX).strip()
        found = find(wanted) or (find(name) if moods is not None else None)
        return _Name(found or wanted, found is not None)
    words = name.split()
    paces, rest = [word for word in words if word in PACES], " ".join(word for word in words if word not in PACES)
    if not rest:
        return _Name(None, True, paces)
    if found := find(rest):
        return _Name(found, True, paces)
    if paces and moods is not None and (found := find(name)):  # A label such as "slow burn".
        return _Name(found, True)
    return _Name(clean_mood(rest), False, paces)


def _check_closing(closing: str, name: str, spans: list[_Span], moods, problem, start: int, end: int) -> None:
    if not closing:
        problem("malformed_tag", "A tag needs a name between < and >.", start, end)
        return
    if len(spans) == 1:
        problem("orphan_closing_tag", "There is no open tag to close here.", start, end)
        return
    span = spans[-1]
    if name:
        found = _resolve(name, moods)
        same_mood = found.mood == (span.mood if span.named else None)
        same_pace = PACES[found.paces[-1]] == span.speed if span.paced and found.paces else not found.paces and (span.named or not span.paced)
        if name != span.name and not (same_mood and same_pace):
            problem("mismatched_closing_tag", f"This closes <{name}>, but the open tag is <{span.name}>.", start, end)
    if not span.spoken:
        problem("empty_tag", "There are no words inside this tag.", span.start, span.end)


def _check_leftovers(text: str, moods, problem) -> None:
    """Find text that was read aloud but was probably meant as a tag."""
    message = "This looks like a tag but is not one. Write tags like <angry>, and put spaces around < when it means less than."
    kept = _TAG.sub(lambda match: " " * len(match[0]), text)  # Same length, so that locations still fit.
    for match in _BROKEN.finditer(kept):
        problem("malformed_tag", message, match.start(), match.start() + len(match[0].rstrip()))
    for match in _SPACED.finditer(kept):
        name = " ".join((match[1] or match[2]).lower().split())
        found = _resolve(name, moods)
        if name.split()[0] in (*SOUNDS, "pause", "long") or found.known and (moods is not None or found.mood is None):
            problem("malformed_tag", message, *match.span())


def _draw_out(word: re.Match) -> str:
    """so -> sooooo, stupid -> stuuuuupid, my -> myyyyy, shh -> shhhhhh"""
    vowel = re.search(r"[aeiouà-öø-ÿ]", word[0], re.IGNORECASE) or re.search(r"(?!^)y", word[0], re.IGNORECASE)
    end = vowel.end() if vowel else len(word[0])
    return word[0][:end] + word[0][end - 1].lower() * 4 + word[0][end:]


def _seconds(words: list[str]) -> float | None:
    if not words:
        return PAUSE
    try:
        seconds = float(words[0].removesuffix("s"))
    except ValueError:
        return None
    return seconds if len(words) == 1 and "_" not in words[0] and 0 < seconds <= MAX_PAUSE else None
