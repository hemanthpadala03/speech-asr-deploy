from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Word:
    """A recognised word with its position in the audio stream (seconds)."""

    start: float
    end: float
    text: str


@dataclass
class StreamUpdate:
    """What a streamer reports after a chunk of audio."""

    committed: list[Word] = field(default_factory=list)  # newly final words (never change again)
    partial: list[Word] = field(default_factory=list)  # current guess for the rest; may change

    @property
    def committed_text(self) -> str:
        return join_words(self.committed)

    @property
    def partial_text(self) -> str:
        return join_words(self.partial)


def join_words(words: list[Word]) -> str:
    return " ".join(w.text.strip() for w in words if w.text.strip())
