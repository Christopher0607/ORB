"""Strategy plugin interface."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..data import Session
from ..engine import Signal


class Strategy(ABC):
    """Base class for every candidate strategy.

    ``decision_minute`` is the contract that makes lookahead impossible: the
    engine truncates the session at that minute before calling
    :meth:`generate`, so a strategy physically cannot read a later bar.
    """

    name: str = "base"

    @property
    @abstractmethod
    def decision_minute(self) -> int:
        """Last minute of data the strategy is allowed to see (ET minutes)."""

    @abstractmethod
    def generate(self, session: Session) -> Signal | None:
        """Return a :class:`Signal`, or ``None`` to stand aside today."""

    def describe(self) -> dict:
        return {"name": self.name}

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}({self.describe()})"
