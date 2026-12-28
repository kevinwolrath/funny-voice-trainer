"""Audio validation and conversion."""

import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

from .errors import InvalidInput

# Containers accepted from ffmpeg. Excludes playlist formats, which can reference other files.
_FORMATS = "wav,w64,aiff,mp3,flac,ogg,aac,mov,mp4,m4a,matroska,webm,caf,asf,amr"

# File names worth checking when looking through a folder for audio.
SUFFIXES = {".wav", ".mp3", ".m4a", ".mp4", ".flac", ".ogg", ".opus", ".webm", ".aac", ".aif", ".aiff", ".wma", ".caf", ".amr"}


@dataclass(frozen=True)
class AudioInfo:
    duration: float
    sample_rate: int
    channels: int


def inspect_wav(path: Path) -> AudioInfo:
    """Fully read a PCM WAV. Raises wave.Error or EOFError if it is not one."""
    with wave.open(str(path), "rb") as wav:
        expected, rate, channels = wav.getnframes(), wav.getframerate(), wav.getnchannels()
        frame_size = channels * wav.getsampwidth()
        size = 0
        while chunk := wav.readframes(65536):
            size += len(chunk)
    if not expected or not rate:
        raise InvalidInput("The audio file contains no sound.")
    if size != expected * frame_size:
        raise InvalidInput("The WAV file is truncated or corrupt.")
    return AudioInfo(expected / rate, rate, channels)


def normalise_to_wav(source: Path, target: Path) -> AudioInfo:
    """Write ``source`` to ``target`` as PCM WAV. PCM WAV input is copied unchanged."""
    shutil.copyfile(source, target)
    try:
        return inspect_wav(target)
    except (wave.Error, EOFError):
        pass  # Not PCM WAV: let ffmpeg try.

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        if _convert_with_soundfile(source, target):
            return inspect_wav(target)
        raise InvalidInput(f"{source.name} could not be read. Install ffmpeg to import it, or convert it to WAV first.")
    result = subprocess.run(
        [
            ffmpeg, "-nostdin", "-v", "error", "-y",
            "-protocol_whitelist", "file", "-format_whitelist", _FORMATS,
            "-i", str(source.resolve()),
            "-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "wav", str(target),
        ],
        capture_output=True,
    )
    try:
        if result.returncode == 0:
            return inspect_wav(target)
    except (wave.Error, EOFError):
        pass
    raise InvalidInput(f"{source.name} could not be decoded as audio.")


def _convert_with_soundfile(source: Path, target: Path) -> bool:
    """Convert formats such as MP3, FLAC and OGG if the speech extra is installed."""
    try:
        import soundfile

        audio, rate = soundfile.read(source, dtype="int16")
        soundfile.write(target, audio, rate, format="WAV", subtype="PCM_16")
    except (ImportError, OSError, RuntimeError):
        return False
    return True


def join_wavs(pieces: list[Path], silences: list[float], output: Path, silence_after: float = 0.0) -> None:
    """Join WAVs of the same format, each after its own number of seconds of silence."""
    with wave.open(str(output), "wb") as joined:
        sound = None
        for piece, silence in zip(pieces, silences, strict=True):
            with wave.open(str(piece), "rb") as part:
                params = part.getparams()
                if sound is None:
                    joined.setparams(params)
                    sound = params[:3]
                elif params[:3] != sound:  # Channels, sample size and rate.
                    raise InvalidInput("The parts of the speech are in different audio formats.")
                joined.writeframes(_silence(params, silence))
                joined.writeframes(part.readframes(params.nframes))
        joined.writeframes(_silence(params, silence_after))


def _silence(params, seconds: float) -> bytes:
    zero = b"\x80" if params.sampwidth == 1 else b"\0"  # 8-bit WAV samples are unsigned.
    return zero * (round(params.framerate * seconds) * params.sampwidth * params.nchannels)
