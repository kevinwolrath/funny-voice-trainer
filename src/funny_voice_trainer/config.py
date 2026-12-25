"""Settings shared by every front end."""

import math
import os
from pathlib import Path

from .errors import InvalidInput

_CHECKOUT = Path(__file__).resolve().parents[2]
# When installed outside a checkout there is no repository, so use the working directory.
PROJECT_ROOT = _CHECKOUT if (_CHECKOUT / "pyproject.toml").is_file() else Path.cwd()


def setting(name: str) -> str | None:
    """Read a setting from the environment, then from the project's .env file."""
    if os.environ.get(name):
        return os.environ[name]
    env_file = PROJECT_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, separator, value = line.partition("=")
            if separator and key.strip() == name:
                return value.strip().strip("\"'") or None
    return None


def resolve_data_root(explicit: str | Path | None = None) -> Path:
    """Return the absolute data root.

    An explicit path is relative to the working directory. FUNNY_VOICE_DATA_ROOT
    is relative to the project, so the CLI and website agree wherever they start.
    """
    if explicit is not None:
        root = Path(explicit).expanduser().resolve()
    else:
        configured = Path(setting("FUNNY_VOICE_DATA_ROOT") or "data").expanduser()
        root = (PROJECT_ROOT / configured).resolve()
    if PROJECT_ROOT.resolve().is_relative_to(root) or (root / ".git").exists():
        raise InvalidInput(f"The data root must be its own directory, not a repository or its parent: {root}")
    return root


DEFAULT_BUDGET_USD = 2.0


def max_budget_usd() -> float | None:
    """The optional fixed limit for one cloud run. Without it, the user chooses each time."""
    raw = setting("FUNNY_VOICE_MAX_BUDGET_USD")
    if raw is None:
        return None
    try:
        cap = float(raw)
    except ValueError:
        cap = math.nan
    if not (math.isfinite(cap) and cap >= 0):
        raise InvalidInput(f"FUNNY_VOICE_MAX_BUDGET_USD is not a valid amount: {raw}")
    return cap
