
from dataclasses import dataclass


@dataclass
class TranscriptionResult:
    text: str
    is_final: bool
    provider: str
