"""Ticket #7, frozen: pauses and phrase timing, measured in samples on generated tones."""

import wave

import pytest

from funny_voice_trainer import InvalidInput, VoiceBackend, VoiceService
from funny_voice_trainer.audio import join_wavs
from funny_voice_trainer.tags import parse

from test_service import RecordingBackend

RATE = 24000
TONE = 2400


class ToneBackend(RecordingBackend):
    """Every part is 0.1 s of a constant, never silent, level."""

    name, supports_speed, rates = "tone", True, ()

    def synthesize(self, request):
        self.requests.append(request)
        rate = self.rates[len(self.requests) - 1] if self.rates else RATE
        with wave.open(str(request.output_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(b"\1\1" * TONE)


@pytest.fixture
def tones(library, make_wav):
    library.add_recording("Robot", "calm", make_wav("a.wav", 200), "One")
    library.add_recording("Robot", "sad", make_wav("b.wav", 300), "Two")
    backend = ToneBackend()
    service = VoiceService(library, [backend])
    service.train("Robot")
    return service


def runs(path):
    """Lengths of silence and tone, in samples: [silence, tone, silence, ...], starting and ending with silence."""
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, RATE)
        data = wav.readframes(wav.getnframes())
        assert len(data) == wav.getnframes() * 2
    found, tone = [0], False
    for i in range(0, len(data), 2):
        if (data[i] != 0) != tone:
            tone = not tone
            found.append(0)
        found[-1] += 1
    return found if not tone else [*found, 0]


def rendered(service, text, **options):
    return runs(service.speak("Robot", "calm", text, **options))


def samples(*expected):
    return [pytest.approx(value, abs=1) for value in expected]


@pytest.mark.parametrize("strict", [False, True])
def test_req01_leading_internal_and_trailing_pauses(tones, strict):
    line = "<pause 1.5> Hi. <pause 0.35> You. <pause 2>"
    assert rendered(tones, line, strict=strict) == samples(36000, TONE, 8400, TONE, 48000)


def test_req01_pauses_inside_and_beside_tags(tones):
    assert rendered(tones, "<sad><pause 1>Hi.<pause 0.5></sad>You.<sad><pause></sad>") == samples(24000, TONE, 12000, TONE, 16800)


@pytest.mark.parametrize("text", ["<pause 2>", "<pause> ... <pause>", "<sad><pause 1></sad>"])
def test_req01_silence_alone_is_still_refused(tones, text):
    with pytest.raises(InvalidInput, match="no words"):
        tones.speak("Robot", "calm", text)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "10.01", "1e9", "1_0", "forever", "1 2", "0s"])
def test_req02_invalid_pauses_are_refused_before_synthesis(tones, value):
    with pytest.raises(InvalidInput):
        tones.speak("Robot", "calm", f"Hi <pause {value}> you")
    assert tones.backends[0].requests == []


def test_req02_valid_pauses(tones):
    assert rendered(tones, "Hi <pause> you") == samples(0, TONE, 16800, TONE, 0)
    assert rendered(tones, "Hi <pause 10> you") == samples(0, TONE, 240000, TONE, 0)
    assert rendered(tones, "Hi <pause 0.01s> you") == samples(0, TONE, 240, TONE, 0)


@pytest.mark.parametrize("line", ["Hi {} you", "{} Hi", "Hi {}"])
def test_req02_pauses_at_one_boundary_add_up_to_the_limit(tones, line):
    assert sum(rendered(tones, line.format("<pause 0.5><pause 0.5>"))) == pytest.approx(RATE + TONE * (2 if "you" in line else 1), abs=2)
    tones.speak("Robot", "calm", line.format("<pause 9.9> <pause 0.1>"))
    before = len(tones.backends[0].requests)
    for pauses in ("<pause 6><pause 6>", "<pause 6> ... <sad></sad> <pause 6>"):
        with pytest.raises(InvalidInput, match="10 seconds"):
            tones.speak("Robot", "calm", line.format(pauses))
    assert len(tones.backends[0].requests) == before
    problem = parse(line.format("<pause 6><pause 6>"), "calm", ("calm",)).problems[0]
    assert problem.code == "pause_too_long"


def test_req02_the_limit_is_per_boundary(tones):
    assert rendered(tones, "a <pause 6> b <pause 6> c") == samples(0, TONE, 144000, TONE, 144000, TONE, 0)


def test_req03_real_transitions_have_a_gap_and_pauses_replace_it(tones):
    assert rendered(tones, "Hi. <sad>Oh.</sad> Bye.") == samples(0, TONE, 4800, TONE, 4800, TONE, 0)
    assert rendered(tones, "Hi. <pause 0.1> <sad>Oh.</sad>") == samples(0, TONE, 2400, TONE, 0)


def test_req03_the_gap_can_be_changed(tones):
    assert rendered(tones, "Hi. <sad>Oh.</sad> <pause 1> Bye.", transition_gap=0) == samples(0, TONE * 2, 24000, TONE, 0)
    assert rendered(tones, "Hi. <sad>Oh.</sad> <pause 1> Bye.", transition_gap=0.5) == samples(0, TONE, 12000, TONE, 24000, TONE, 0)
    for gap in (-0.1, 10.5, float("nan"), float("inf")):
        with pytest.raises(InvalidInput, match="gap"):
            tones.speak("Robot", "calm", "Hi", transition_gap=gap)


@pytest.mark.parametrize("line, text", [
    ("<sad>Oh no.</sad><sad>Not again.</sad>", "Oh no. Not again."),
    ("<sad>Oh no.</sad> <sad>Not again.</sad>", "Oh no. Not again."),
    ("Hello <calm>there</calm>, you <sad></sad> all.", "Hello there, you all."),
    ("<slow>One</slow> <slow>two</slow>", "One two"),
    ("Plain text, with 2 < 3.", "Plain text, with 2 < 3."),
])
def test_req03_equal_neighbours_are_one_phrase(tones, line, text):
    assert rendered(tones, line) == samples(0, TONE, 0)
    assert [r.text for r in tones.backends[0].requests] == [text]


def test_req03_pauses_between_equal_neighbours_are_kept(tones):
    assert rendered(tones, "<sad>Oh.</sad><pause 1><sad>No.</sad>") == samples(0, TONE, 24000, TONE, 0)


def test_req04_first_and_last_silence_with_many_parts(tones):
    line = "<pause 0.5><slow>a</slow> <fast>b</fast> c <pause 0.25> <sad>d</sad><pause 3>"
    assert rendered(tones, line, transition_gap=0.3) == samples(12000, TONE, 7200, TONE, 7200, TONE, 6000, TONE, 72000)


@pytest.mark.parametrize("width, channels, quiet", [(1, 1, b"\x80"), (2, 2, b"\0"), (3, 1, b"\0")])
def test_req04_silence_suits_the_sample_format(tmp_path, width, channels, quiet):
    piece = tmp_path / "piece.wav"
    with wave.open(str(piece), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(8000)
        wav.writeframes(b"\x55" * width * channels * 80)
    join_wavs([piece, piece], [0.01, 0.02], tmp_path / "joined.wav", 0.03)
    with wave.open(str(tmp_path / "joined.wav"), "rb") as wav:
        data = wav.readframes(wav.getnframes())
    size, tone = width * channels, b"\x55" * width * channels * 80
    assert data == quiet * size * 80 + tone + quiet * size * 160 + tone + quiet * size * 240


def test_req04_parts_in_different_formats_are_not_joined(tones):
    tones.backends[0].rates = (RATE, 16000)
    with pytest.raises(Exception, match="valid audio"):
        tones.speak("Robot", "calm", "Hi. <sad>Oh.</sad>")


def test_req04_tone_backend_is_a_real_backend():
    assert issubclass(ToneBackend, VoiceBackend)
