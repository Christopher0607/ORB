"""Strategy plugins. Every strategy exposes the same interface so that the
engine, the cost model, the prop-firm rule engine and the reporting code are
shared -- adding a candidate strategy costs almost nothing."""

from .base import Strategy
from .ema_open import EmaOpenStrategy
from .orb import ORBStrategy
from .gap import GapStrategy
from .prior_day import PriorDayBreakStrategy
from .vwap import VwapReclaimStrategy

REGISTRY = {
    "ema_open": EmaOpenStrategy,
    "orb": ORBStrategy,
    "gap": GapStrategy,
    "prior_day": PriorDayBreakStrategy,
    "vwap": VwapReclaimStrategy,
}


def build(name: str, **params) -> Strategy:
    if name not in REGISTRY:
        raise KeyError(f"unknown strategy {name!r}; have {sorted(REGISTRY)}")
    return REGISTRY[name](**params)
