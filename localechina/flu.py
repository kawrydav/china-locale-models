"""Flu: the south and the north are forecast separately and then put together. One model learns from the south, the north and the whole country."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import REGIONS
from .learner import LEVELS, clues, learned, moves, to_logit, unusual

PLACES = ("national", *REGIONS)
DRAWS = 20000


def table(d: pd.DataFrame) -> pd.DataFrame:
    """One row per place and week: the clues known that week and, where known by now, how far the numbers moved afterwards."""
    positivity = pd.DataFrame({p: d[f"positivity_{p}"] for p in PLACES}).interpolate(limit=2, limit_area="inside")
    out = []
    for p in PLACES:
        z = to_logit(positivity[p])
        day = z.index.day_of_year.to_numpy() * 2 * np.pi / 365.25
        t = clues(z, 8) | {"sin1": np.sin(day), "cos1": np.cos(day), "sin2": np.sin(2 * day), "cos2": np.cos(2 * day),
                           "whole": float(p == "national"), "south": float(p == "south")}
        kinds = {v: d[f"{v}_{p}"].interpolate(limit=2, limit_area="inside") for v in ("h1", "h3", "b")}   # virus types: H1N1, H3N2 and B
        typed = sum(kinds.values()).rolling(3, min_periods=2).sum() + 3
        t |= {f"{v}_share": n.rolling(3, min_periods=2).sum() / typed for v, n in kinds.items()}
        tests = (100 * d[f"positives_{p}"] / positivity[p]).interpolate(limit=2, limit_area="inside")
        for v, n in kinds.items():
            own = to_logit(100 * n / tests)
            t[f"{v}_growth"] = own - own.shift(2)
        t = pd.DataFrame(t, index=z.index).replace([np.inf, -np.inf], np.nan)
        out.append(t.join(pd.DataFrame(moves(z))).assign(place=p).rename_axis("week").reset_index())
    return pd.concat(out, ignore_index=True)


def together(south, north, share: float, correlation: float) -> np.ndarray:
    """Quantiles of share * south + (1 - share) * north. Their errors tend to go the same way, which makes the range wider than if they did not."""
    a, b = np.random.default_rng(1).standard_normal((2, DRAWS))
    u, v = norm.cdf(a), norm.cdf(correlation * a + np.sqrt(1 - correlation ** 2) * b)
    return np.stack([np.quantile(share * np.interp(u, LEVELS, s) + (1 - share) * np.interp(v, LEVELS, n), LEVELS) for s, n in zip(south, north)])


def forecast(d: pd.DataFrame, settings: dict) -> tuple[pd.Timestamp, np.ndarray, list[str]]:
    """(newest week, 8 weeks x 23 quantiles in percent, things worth a look)"""
    newest = d[[f"positivity_{p}" for p in PLACES]].dropna().index[-1]
    t = table(d[:newest])
    names = [c for c in t if c not in ("week", "place") and not (c[0] == "y" and c[1:].isdigit())]
    own, ys = names[:14], [c for c in t if c[0] == "y" and c[1:].isdigit()]
    for h, y in enumerate(ys, 1):
        t[y] = t[y].where(~unusual(t["week"] + pd.Timedelta(weeks=h)))
    past = t[~unusual(t["week"]) & np.isfinite(t[own]).all(axis=1) & t[ys].notna().any(axis=1)]
    weight = np.where(past["place"] == "national", 1.5, 1.) * np.where(past["week"].dt.month.isin([6, 7, 8, 9]), .6, 1.)
    new = t[t["week"] == newest].set_index("place", drop=False).loc[list(PLACES)]
    q, notes = learned(past, new, names, weight, settings["network"]["starts"])
    tests = d.loc[:newest, [f"tests_{r}" for r in REGIONS]].interpolate(limit=4).iloc[-4:]
    share = float((tests["tests_south"] / tests.sum(axis=1)).mean())
    return newest, together(q[1], q[2], share, settings["flu"]["together"]), [f"flu {n}" for n in notes]
