"""The shape of the voice API. The website checks every answer against it, so nothing else can leak out.

``python -m funny_voice_trainer.api_schema`` prints the JSON schema saved as docs/voice-api.schema.json.
"""

import json

from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import models_json_schema

from .service import API_VERSION


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Voice(_Strict):
    id: str = Field(description="Opaque identifier. Does not change when the voice is renamed.")
    name: str
    versions: list[int]


class Voices(_Strict):
    schema_version: str
    voices: list[Voice]


class Engine(_Strict):
    id: str
    title: str
    installed: bool


class Mood(_Strict):
    label: str = Field(description="The exact label, to send as `mood`.")
    tag: str | None = Field(description="What to write between < and > for this mood, or null if no tag can reach it.")


class Pace(_Strict):
    supported: bool
    tags: dict[str, float] = Field(description="Tag to speed, where 1 is natural. Empty if not supported.")


class Pause(_Strict):
    tag: str
    default_seconds: float
    max_seconds: float = Field(description="For one tag, and for all pauses next to each other together.")
    transition_gap_seconds: float = Field(description="Default silence where mood or pace changes without a pause.")


class Capabilities(_Strict):
    schema_version: str
    grammar_version: str
    voice_id: str
    version: int
    engine: Engine
    moods: list[Mood]
    pace: Pace
    sounds: list[str]
    elongation: list[str]
    pause: Pause


class ValidationRequest(BaseModel):
    mood: str = Field(description="Used for words outside mood tags.")
    text: str
    version: int | None = Field(None, description="Default: the newest.")
    strict: bool = True
    transition_gap: float | None = None


class SpeechRequest(ValidationRequest):
    take: int = Field(1, description="The same request and take always sound the same. Another number gives another variation.")


class TagProblem(_Strict):
    code: str
    message: str
    start: int | None = Field(description="First character in the submitted text, counting Unicode code points from 0.")
    end: int | None = Field(description="The character after the last one.")


class Segment(_Strict):
    text: str
    mood: str
    speed: float
    silence_before: float
    silence_after: float
    explicit_pause: bool = Field(description="Whether silence_before comes from a pause tag rather than the transition gap.")


class Validation(_Strict):
    schema_version: str
    grammar_version: str
    voice_id: str
    version: int
    strict: bool
    valid: bool
    problems: list[TagProblem]
    segments: list[Segment]


class Speech(_Strict):
    url: str = Field(description="Where to download the WAV, on the same address.")
    seconds: float = Field(description="How long it took to make.")


def json_schema() -> dict:
    models = [(m, "serialization") for m in (Voices, Capabilities, Validation, Speech)] + [(m, "validation") for m in (ValidationRequest, SpeechRequest)]
    _, schema = models_json_schema(models, title="Funny Voice Trainer voice API")
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": f"urn:funny-voice-trainer:voice-api:{API_VERSION}", **schema}


if __name__ == "__main__":
    print(json.dumps(json_schema(), indent=2))
