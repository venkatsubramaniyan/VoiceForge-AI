import math
from pathlib import Path

from dotenv import dotenv_values


def settings() -> dict[str, str | None]:
    return dict(dotenv_values(Path(__file__).resolve().parents[3] / ".env"))


def positive_number(name: str, default: float) -> float:
    value = settings().get(name)
    try:
        result = float(value) if value else default
    except ValueError:
        raise ValueError(f"{name} must be a positive number") from None
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive number")
    return result


def positive_integer(name: str, default: int) -> int:
    value = settings().get(name)
    try:
        result = int(value) if value else default
    except ValueError:
        raise ValueError(f"{name} must be a positive integer") from None
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def enabled(name: str) -> bool:
    value = settings().get(name) or "0"
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"
