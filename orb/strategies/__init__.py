"""Strategy plugins. Every strategy exposes the same interface so that the
engine, the cost model, the prop-firm rule engine and the reporting code are
shared -- adding a candidate strategy costs almost nothing."""

from .base import Strategy
from .ema_open import EmaOpenStrategy
from .failed_breakout import FailedBreakoutStrategy
from .gap import GapStrategy
from .open_drive_fade import OpenDriveFadeStrategy
from .orb import ORBStrategy
from .prior_day import PriorDayBreakStrategy
from .range_fade import RangeFadeStrategy
from .vwap import VwapReclaimStrategy
from .vwap_revert import VwapRevertStrategy

REGISTRY = {
    "ema_open": EmaOpenStrategy,
    "orb": ORBStrategy,
    "gap": GapStrategy,
    "prior_day": PriorDayBreakStrategy,
    "vwap": VwapReclaimStrategy,
    # Mean-reversion families: near target, far stop, high win rate by
    # construction. Added to test whether a different win-rate regime buys a
    # higher pass rate, or only a different-looking equity curve.
    "vwap_revert": VwapRevertStrategy,
    "failed_breakout": FailedBreakoutStrategy,
    "open_drive_fade": OpenDriveFadeStrategy,
    "range_fade": RangeFadeStrategy,
}


def build(name: str, **params) -> Strategy:
    if name not in REGISTRY:
        raise KeyError(f"unknown strategy {name!r}; have {sorted(REGISTRY)}")
    return REGISTRY[name](**params)
