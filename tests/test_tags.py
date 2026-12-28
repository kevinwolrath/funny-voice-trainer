"""Ticket #6, frozen: tag grammar, mood resolution and capability checks. Synthetic data only."""

import pytest

from funny_voice_trainer import InvalidInput, TagError, VoiceService
from funny_voice_trainer.tags import mood_tag, parse, split_line

from test_service import RecordingBackend, backend, service  # noqa: F401

MOODS = ("angry", "sad", "calm")


def check(text, moods=MOODS, mood="calm", strict=True, speed=True):
    return parse(text, mood, moods, strict=strict, supports_speed=speed)


def codes(text, **options):
    return [p.code for p in check(text, **options).problems]


def said(text, **options):
    result = check(text, **options)
    assert result.problems == ()
    return [(p.text, p.mood, p.speed) for p in result.parts]


# REQ-01: strict validation


@pytest.mark.parametrize("text, code, where", [
    ("<angry>Hi</sad>", "mismatched_closing_tag", "</sad>"),
    ("Hi</angry> you", "orphan_closing_tag", "</angry>"),
    ("Hi</> you", "orphan_closing_tag", "</>"),
    ("Well <angry>hi", "unclosed_tag", "<angry>"),
    ("<angry></angry>Hi", "empty_tag", "<angry>"),
    ("<angry>...</angry> Hi", "empty_tag", "<angry>"),
    ("<long></long>Hi", "empty_tag", "<long>"),
    ("Hi <hmm loudly>", "unexpected_argument", "<hmm loudly>"),
    ("<slow fast>Hi</>", "conflicting_pace", "<slow fast>"),
    ("<sad slow slow>Hi</>", "conflicting_pace", "<sad slow slow>"),
    ("Hi </pause> you", "unexpected_closing_tag", "</pause>"),
    ("Hi </hmm> you", "unexpected_closing_tag", "</hmm>"),
    ("Hi <> you", "malformed_tag", "<>"),
    ("Hi <angry you", "malformed_tag", "<angry you"),
    ("< angry>Hi", "malformed_tag", "< angry>"),
    ("Hi <pause forever> you", "invalid_pause", "<pause forever>"),
    ("<long>so <sad>bad</></long>", "invalid_long", "<long>"),
    ("<scared>Eek</scared>", "unavailable_mood", "<scared>"),
])
def test_req01_strict_problems_have_codes_and_locations(text, code, where):
    problem = next(p for p in check(text).problems if p.code == code)
    assert text[problem.start:problem.end] == where
    assert problem.message and len(problem.message) > 10


def test_req01_locations_refer_to_the_text_as_submitted():
    text = "  Well,\n\n  <long>so</long>   <angry>hi</sad>"
    problem = check(text).problems[0]
    assert text[problem.start:problem.end] == "</sad>"


def test_req01_every_problem_is_reported_not_just_the_first():
    assert codes("<scared>Eek</sad> <hmm loudly> hi</>") == ["unavailable_mood", "mismatched_closing_tag", "unexpected_argument", "orphan_closing_tag"]


@pytest.mark.parametrize("text", [
    "<angry>Hi</angry>", "<angry>Hi</>", "<Angry>Hi</ANGRY>", "<sad slow>Hi</sad slow>", "<sad slow>Hi</slow sad>", "<sad slow>Hi</sad>",
    "<angry>Hi <slow>you</slow> there</angry>", "<angry>Hi <slow>you</></>", "<long>so</> bad", "Hi <pause> you <haha>", "<slow>a <fast>b</fast></slow>",
    "2 < 3, and 4 > 3", "I <3 you",
])
def test_req01_strict_accepts_correct_text(text):
    assert codes(text) == []


def test_req01_compatibility_mode_stays_forgiving():
    assert said("<angry>Hi", strict=False) == [("Hi", "angry", 1)]
    assert said("<angry>Hi</sad> you</> all</>", strict=False) == [("Hi", "angry", 1), ("you all", "calm", 1)]
    assert said("<sad slow fast>Hi", strict=False) == [("Hi", "sad", 1.3)]
    assert said("<hmm loudly> Hi", strict=False) == [("Hmmmm... Hi", "calm", 1)]
    assert said("<scared></scared>Hi < you", strict=False) == [("Hi < you", "calm", 1)]
    assert said("2 < 3, and 4 > 3", strict=False) == [("2 < 3, and 4 > 3", "calm", 1)]


# REQ-02: moods


def test_req02_labels_with_spaces_and_commas_are_one_mood():
    moods = ("angry", "sad", "tired, but cheerful", "very  old Wizard")
    assert said("<tired, but cheerful>Hi</tired, but cheerful>", moods=moods, mood="sad") == [("Hi", "tired, but cheerful", 1)]
    assert said("< Very OLD  wizard >Hi</>".replace("< V", "<V"), moods=moods, mood="sad") == [("Hi", "very  old Wizard", 1)]
    assert codes("<angry sad>Hi</>", moods=moods, mood="sad") == ["unavailable_mood"]
    assert codes("<angry, sad>Hi</>", moods=moods, mood="sad") == ["unavailable_mood"]


def test_req02_reserved_words_keep_their_meaning_and_mood_prefix_reaches_the_label():
    moods = ("slow", "fast", "pause", "hmm", "long", "sigh deeply", "calm")
    assert said("<slow>Hi</slow>", moods=moods) == [("Hi", "calm", 0.75)]
    for label in moods:
        assert said(f"<mood:{label}>Hi</mood:{label}>", moods=moods, mood="fast") == [("Hi", label, 1)]
        assert said(f"<Mood: {label.upper()} >Hi</>", moods=moods, mood="fast") == [("Hi", label, 1)]
    assert said("<slow><mood:slow>Hi</></>", moods=moods) == [("Hi", "slow", 0.75)]
    assert codes("<mood:slow>Hi</slow>", moods=moods) == ["mismatched_closing_tag"]


def test_req02_pace_words_inside_a_label():
    assert said("<slow burn>Hi</slow burn>", moods=("slow burn", "calm")) == [("Hi", "slow burn", 1)]
    # The established meaning, a mood with a pace, wins when both are possible.
    both = ("sad", "sad slow", "calm")
    assert said("<sad slow>Hi</>", moods=both) == [("Hi", "sad", 0.75)]
    assert said("<mood:sad slow>Hi</>", moods=both) == [("Hi", "sad slow", 1)]


def test_req02_a_stored_label_that_starts_with_the_prefix():
    assert said("<mood:odd>Hi</>", moods=("mood:odd", "calm")) == [("Hi", "mood:odd", 1)]
    assert said("<mood:mood:odd>Hi</>", moods=("mood:odd", "odd", "calm")) == [("Hi", "mood:odd", 1)]
    assert said("<mood:odd>Hi</>", moods=("mood:odd", "odd", "calm")) == [("Hi", "odd", 1)]


def test_req02_mood_tag_gives_the_tag_that_really_works():
    moods = ("angry", "slow", "slow burn", "burn", "hmm", "7 dwarfs", "a<b", "x" * 50)
    for label in moods:
        tag = mood_tag(label, moods)
        if label == "a<b":
            assert tag is None
        else:
            assert said(f"<{tag}>Hi</{tag}>", moods=moods, mood="angry") == [("Hi", label, 1)]
    assert (mood_tag("angry", moods), mood_tag("slow", moods)) == ("angry", "mood:slow")


def test_req02_the_mood_outside_tags_is_checked_and_never_replaced():
    assert codes("Hi", mood="scared") == ["unavailable_mood"]
    assert said("Hi", mood=" ANGRY ") == [("Hi", "angry", 1)]
    result = check("Hi <scared>you</scared>")
    assert "scared" in result.problems[0].message and "angry, sad, calm" in result.problems[0].message


# REQ-03: what each version can do


def test_req03_unsupported_effects_are_refused_before_synthesis(library, make_wav):  # noqa: F811
    class Paced(RecordingBackend):
        name, supports_speed = "paced", True

    class Plain(RecordingBackend):
        name = "plain"

    paced, plain = Paced(), Plain()
    voices = VoiceService(library, [paced, plain])
    library.add_recording("Robot", "calm", make_wav("a.wav", 200), "One")
    voices.train("Robot", engine="paced")
    library.add_recording("Robot", "sad", make_wav("b.wav", 300), "Two")
    voices.train("Robot", engine="plain")

    voices.speak("Robot", "calm", "<slow>Hi</slow>", version=1)
    assert paced.requests[-1].speed == 0.75
    for strict in (False, True):
        with pytest.raises(InvalidInput, match="cannot change pace"):
            voices.speak("Robot", "calm", "First. <sad>Then <slow>this</slow></sad>", version=2, strict=strict)
        with pytest.raises(InvalidInput, match='"sad"'):
            voices.speak("Robot", "calm", "First. <sad>Then this</sad>", version=1, strict=strict)
    assert plain.requests == [] and len(paced.requests) == 1
    voices.speak("Robot", "calm", "<hmm> <sad><long>so</long></sad> <pause 1> bye", version=2, strict=True)
    assert [(r.text, r.mood) for r in plain.requests] == [("Hmmmm...", "calm"), ("sooooo", "sad"), ("bye", "calm")]


# REQ-04: compatibility


def test_req04_strict_is_opt_in(service, backend):  # noqa: F811
    service.train("Kevin")
    service.speak("Kevin", "angry", "<sarcastic>Oh great")
    said_before = len(backend.requests)
    with pytest.raises(TagError) as error:
        service.speak("Kevin", "angry", "<sarcastic>Oh great", strict=True)
    assert isinstance(error.value, InvalidInput)
    assert [p.code for p in error.value.problems] == ["unclosed_tag"]
    assert len(backend.requests) == said_before


def test_req04_split_line_still_works_alone():
    assert [(p.text, p.mood, p.speed, p.silence) for p in split_line("Hi <Sad slow>you</>", "calm")] == [("Hi", "calm", 1, 0), ("you", "sad", 0.75, 0.2)]
