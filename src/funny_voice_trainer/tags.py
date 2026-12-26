"""A small tag language for how a line is said.

    <angry>...</angry>   a mood the voice was trained on
    <slow>, <fast>       pace, alone or with a mood: <sad slow>...</sad>
    <long>so</long>      draws a word out, by spelling it "sooooo"
    <pause>, <pause 2>   silence, in seconds
    <hmm>, <haha> ...    a sound; see SOUNDS

A tag lasts until it is closed, by its name or ``</>``, or the line ends. The line is cut
wherever mood or pace changes, each part is spoken separately, and the parts are joined.
"""

import re
from dataclasses import dataclass

from .errors import InvalidInput
from .library import clean_mood

PACES = {"slow": 0.75, "fast": 1.3}
SOUNDS = {"hmm": "Hmmmm...", "haha": "Ha ha ha ha!", "ugh": "Uuuugh!", "sigh": "Haaaah..."}
PAUSE = 0.7
MAX_PAUSE = 10
_GAP = 0.2
"""Silence between parts that have no pause tag."""
_TAG = re.compile(r"<(/?)((?:[^\W\d_][^<>]{0,60})?)>")
_LONG = re.compile(r"<long>([^<>]*)</(?:long)?>", re.IGNORECASE)


@dataclass(frozen=True)
class Part:
    text: str
    mood: str
    speed: float = 1.0
    silence: float = 0.0
    """Seconds of silence before this part."""


def split_line(text: str, mood: str) -> list[Part]:
    text = _LONG.sub(lambda match: re.sub(r"[^\W\d_][\w'’]*", _draw_out, match[1]), text)
    parts, open_tags, position = [], [(mood, 1.0)], 0
    waiting, piece = 0.0, ""

    def finish() -> None:
        nonlocal waiting, piece
        words, piece = " ".join(piece.split()), ""
        if any(character.isalnum() for character in words):
            silence = waiting or (_GAP if parts else 0.0)
            parts.append(Part(words, *open_tags[-1], silence))
            waiting = 0.0
        elif words and parts and not waiting:  # Punctuation after a closing tag belongs to the words before it.
            last = parts[-1]
            parts[-1] = Part(last.text + words, last.mood, last.speed, last.silence)

    for tag in _TAG.finditer(text):
        piece += text[position:tag.start()]
        position = tag.end()
        closing, words = tag[1], tag[2].lower().split()
        if words and words[0] in SOUNDS:
            piece += "" if closing else f" {SOUNDS[words[0]]} "
        elif words and words[0] == "pause":
            if not closing:
                finish()
                waiting += _seconds(words[1:])
        elif words and words[0] == "long":
            raise InvalidInput("Put <long> and </long> around the words to draw out, with no other tags between them.")
        elif closing or not words:
            finish()
            if len(open_tags) > 1:
                open_tags.pop()
        else:
            finish()
            paces = [word for word in words if word in PACES]
            name = " ".join(word for word in words if word not in PACES)
            current_mood, speed = open_tags[-1]
            open_tags.append((clean_mood(name) if name else current_mood, PACES[paces[-1]] if paces else speed))
    piece += text[position:]
    finish()
    if not parts:
        raise InvalidInput("There are no words to say.")
    return parts


def _draw_out(word: re.Match) -> str:
    """so -> sooooo, stupid -> stuuuuupid, my -> myyyyy, shh -> shhhhhh"""
    vowel = re.search(r"[aeiouà-öø-ÿ]", word[0], re.IGNORECASE) or re.search(r"(?!^)y", word[0], re.IGNORECASE)
    end = vowel.end() if vowel else len(word[0])
    return word[0][:end] + word[0][end - 1].lower() * 4 + word[0][end:]


def _seconds(words: list[str]) -> float:
    if not words:
        return PAUSE
    try:
        seconds = float(words[0].removesuffix("s"))
    except ValueError:
        seconds = -1
    if len(words) > 1 or not 0 < seconds <= MAX_PAUSE:
        raise InvalidInput(f"Write a pause like <pause> or <pause 1.5>, up to {MAX_PAUSE} seconds.")
    return seconds
