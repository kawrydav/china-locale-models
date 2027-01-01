"""COVID-19: the average of a ridge regression with the season, and of a learned model that also studies how China's flu waves rise and fall."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import REGIONS
from .learner import LEVELS, STEPS, clues, learned, moves, to_logit, to_percent, unusual

BLOCK = 13   # weeks: the ridge's range comes from predicting each quarter of a year without having seen it
PENALTY = 10


def table(z: pd.Series, name: str) -> pd.DataFrame:
    day = z.index.day_of_year.to_numpy() * 2 * np.pi / 365.25
    t = pd.DataFrame(clues(z, 6) | {"sin1": np.sin(day), "cos1": np.cos(day), "covid": float(name == "covid")} | moves(z), index=z.index)
    return t.assign(name=name).rename_axis("week").reset_index()


def ridge(past: pd.DataFrame, new: pd.DataFrame) -> np.ndarray:
    inputs = lambda t: np.c_[t["now"], -t["lag1"], -t["lag2"], -t["lag4"], t["peak"], t["sin1"], t["cos1"]]
    X, N = inputs(past), inputs(new)
    middle, spread = X.mean(0), X.std(0) + 1e-6
    X, N, block, out = (X - middle) / spread, (N - middle) / spread, np.arange(len(past)) // BLOCK, []

    def fit(x, y):
        return y.mean(), np.linalg.solve(x.T @ x + PENALTY * np.eye(x.shape[1]), x.T @ (y - y.mean()))

    for h in range(1, STEPS + 1):
        y = past[f"y{h}"].to_numpy()
        there, misses = np.isfinite(y), []
        for b in np.unique(block[there]):
            a, w = fit(X[there & (block != b)], y[there & (block != b)])
            left_out = there & (block == b)
            misses.extend(y[left_out] - a - X[left_out] @ w)
        a, w = fit(X[there], y[there])
        out.append(a + N[0] @ w + np.quantile(misses, LEVELS))
    return to_percent(new["now"].iloc[0] + np.stack(out))


def forecast(c: pd.Series, d: pd.DataFrame, settings: dict) -> tuple[pd.Timestamp, np.ndarray, list[str]]:
    """c: COVID-19, d: the flu table. Returns (newest week, 8 weeks x 23 quantiles in percent, things worth a look)."""
    newest = c.dropna().index[-1]
    own = table(to_logit(c[:newest]), "covid")
    flu = pd.DataFrame({p: d[f"positivity_{p}"] for p in ("national", *REGIONS)})[:newest].interpolate(limit=2, limit_area="inside")
    waves = pd.concat([table(to_logit(flu[p]), p) for p in flu], ignore_index=True)
    for h in range(1, STEPS + 1):
        waves[f"y{h}"] = waves[f"y{h}"].where(~unusual(waves["week"] + pd.Timedelta(weeks=h)))
    waves = waves[~unusual(waves["week"])]
    names, ys = [f"lag{k}" for k in range(1, 7)] + ["now", "peak"], [f"y{h}" for h in range(1, STEPS + 1)]
    keep = lambda t: t[np.isfinite(t[names]).all(axis=1) & t[ys].notna().any(axis=1)]
    past, new = keep(own), own[own["week"] == newest]
    lessons = pd.concat([past, keep(waves)], ignore_index=True)
    q, notes = learned(lessons, new, [*names, "covid"], np.where(lessons["name"] == "covid", 1., .5), settings["network"]["starts"])
    return newest, (ridge(past, new) + q[0]) / 2, [f"COVID-19 {n}" for n in notes]
