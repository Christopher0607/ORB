"""Performance statistics.

For a prop evaluation the headline number is not total profit -- it is the
ratio of drift to noise, because the account dies on a drawdown long before it
dies on a bad average. MAR and Sharpe are therefore reported first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def equity_curve(net: pd.Series) -> pd.Series:
    return net.cumsum()


def max_drawdown(net: pd.Series) -> float:
    eq = net.cumsum()
    return float((eq - eq.cummax()).min())


def summarise_trades(tf: pd.DataFrame, periods_per_year: int = 252) -> dict:
    """Headline statistics for a trade table produced by ``trades_frame``."""
    if tf is None or len(tf) == 0:
        return {"n": 0}
    net = tf["net_dollars"]
    wins, losses = net[net > 0], net[net < 0]
    dd = max_drawdown(net)
    gross_win, gross_loss = wins.sum(), -losses.sum()
    sharpe = (net.mean() / net.std() * np.sqrt(periods_per_year)
              if net.std() > 0 else float("nan"))
    return {
        "n": int(len(tf)),
        "total": float(net.sum()),
        "mean": float(net.mean()),
        "std": float(net.std()),
        "sharpe": float(sharpe),
        "max_dd": float(dd),
        "mar": float(net.sum() / -dd) if dd < 0 else float("inf"),
        "win_rate": float((net > 0).mean()),
        "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else float("inf"),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "payoff": float(wins.mean() / -losses.mean()) if len(losses) and losses.mean() else float("nan"),
        "skew": float(net.skew()),
        "best_day": float(net.max()),
        "worst_day": float(net.min()),
        "expectancy_r": float(tf["r_multiple"].mean()) if "r_multiple" in tf else float("nan"),
    }


def by_year(tf: pd.DataFrame) -> pd.DataFrame:
    if tf is None or len(tf) == 0:
        return pd.DataFrame()
    g = tf.groupby("year")["net_dollars"]
    out = pd.DataFrame({
        "n": g.size(),
        "total": g.sum(),
        "mean": g.mean(),
        "win_rate": tf.groupby("year")["net_dollars"].apply(lambda s: (s > 0).mean()),
    })
    out["max_dd"] = tf.groupby("year")["net_dollars"].apply(max_drawdown)
    return out.round(2)


def concentration(tf: pd.DataFrame, top: int = 10) -> dict:
    """How much of the profit comes from a handful of days.

    A prop consistency rule caps the best day at a fraction of total profit, so
    a strategy whose edge is concentrated in a few outliers is structurally
    awkward regardless of how good its total looks.
    """
    if tf is None or len(tf) == 0:
        return {}
    net = tf["net_dollars"].sort_values(ascending=False)
    total = net.sum()
    return {
        "total": float(total),
        f"top{top}_sum": float(net.head(top).sum()),
        f"top{top}_share": float(net.head(top).sum() / total) if total > 0 else float("nan"),
        "best_day_share": float(net.max() / total) if total > 0 else float("nan"),
        "days_to_half_profit": int((net.cumsum() < total / 2).sum() + 1) if total > 0 else -1,
    }
