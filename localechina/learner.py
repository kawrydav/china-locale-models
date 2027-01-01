"""The learned part of both forecasts: half quantile trees (LightGBM), half a small neural network (PyTorch), trained from scratch at each run.

Both predict how far the share of positive tests moves from the newest week, on the logit scale, 1 to 8 weeks ahead and for 23 quantiles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm

LEVELS = np.array([.01, .025] + [round(.05 * i, 2) for i in range(1, 20)] + [.975, .99])
Z = norm.ppf(LEVELS)
STEPS, LAGS = 8, 6
SEVEN = [1, 4, 6, 11, 16, 18, 21]   # the trees learn these quantiles, the others are filled in
TREES = 120
PASSES = 30


def to_logit(p):
    p = np.clip(p, 0, 100)
    return np.log((p + .5) / (100.5 - p))


def to_percent(z):
    return np.clip((100.5 * np.exp(z) - .5) / (1 + np.exp(z)), 0, 100)


def unusual(weeks) -> np.ndarray:
    """February 2020 to September 2022: flu hardly spread, or not in its usual way. Never learned from."""
    weeks = pd.DatetimeIndex(weeks)
    return (weeks >= "2020-02-01") & (weeks < "2022-10-01")


def clues(z: pd.Series, least: int) -> dict:
    """The newest week, the six before it and the distance from the highest of the last 20 weeks (at least `least` of them known)."""
    return {f"lag{k}": z.shift(k) - z for k in range(1, LAGS + 1)} | {"now": z, "peak": z - z.rolling(20, min_periods=least).max()}


def moves(z: pd.Series) -> dict:
    return {f"y{h}": z.shift(-h) - z for h in range(1, STEPS + 1)}


def all_levels(g):
    """From 7 quantiles to 23."""
    inside = PchipInterpolator(Z[SEVEN], g)(Z)
    low, high = max((g[1] - g[0]) / (Z[4] - Z[1]), .02), max((g[-1] - g[-2]) / (Z[21] - Z[18]), .02)
    return np.where(Z < Z[1], g[0] + (Z - Z[1]) * low, np.where(Z > Z[21], g[-1] + (Z - Z[21]) * high, inside))


def trees(x, y, w, new) -> np.ndarray:
    import lightgbm as lgb
    out = np.zeros((len(new), STEPS, len(LEVELS)))
    for h in range(STEPS):
        there = np.isfinite(y[:, h])
        said = [lgb.train(dict(objective="quantile", alpha=LEVELS[q], num_leaves=12, min_data_in_leaf=30, learning_rate=.05, feature_fraction=.6,
                               bagging_fraction=.7, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=1, seed=1),
                          lgb.Dataset(x[there], y[there, h], weight=w[there]), TREES).predict(new) for q in SEVEN]
        out[:, h] = [all_levels(g) for g in np.sort(np.stack(said, 1), 1)]
    return np.sort(out, -1)


def network(x, y, w, new, starts: int) -> np.ndarray:
    """The average of several networks that differ in their random start."""
    import torch
    nn = torch.nn
    torch.set_num_threads(1)   # small steps: more threads do not help, and the result stays the same everywhere
    T = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
    middle, spread, gaps = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6, np.flatnonzero(np.isnan(x).any(0))
    ready = lambda v: T(np.c_[np.nan_to_num(np.clip((v - middle) / spread, -5, 5)), np.isnan(v[:, gaps])].astype(float))
    X, Y, weight, N, levels, size, total = ready(x), T(y), T(w), ready(new), T(LEVELS), T(np.nanstd(y, 0)), 0
    for seed in range(starts):
        torch.manual_seed(seed)
        n = nn.Sequential(nn.Linear(X.shape[1], 48), nn.SiLU(), nn.Dropout(.15), nn.Linear(48, 48), nn.SiLU(), nn.Dropout(.15), nn.Linear(48, STEPS * len(LEVELS)))
        nn.init.zeros_(n[-1].weight)
        n[-1].bias.data = T(np.tile(Z * .8, STEPS))
        o = torch.optim.AdamW(n.parameters(), lr=.004, weight_decay=.01)
        plan = torch.optim.lr_scheduler.OneCycleLR(o, .004, total_steps=PASSES * -(-len(X) // 128))
        for _ in range(PASSES):
            for i in torch.randperm(len(X)).split(128):
                there = torch.isfinite(Y[i])
                d = torch.nan_to_num(Y[i])[..., None] - n(X[i] + .2 * torch.randn_like(X[i])).view(-1, STEPS, len(LEVELS)) * size[None, :, None]
                loss = (torch.maximum(levels * d, (levels - 1) * d).mean(-1) * there * weight[i][:, None]).sum() / there.sum()
                o.zero_grad()
                loss.backward()
                o.step()
                plan.step()
        n.eval()
        with torch.no_grad():
            total = total + (n(N).view(-1, STEPS, len(LEVELS)) * size[None, :, None]).numpy() / starts
    return np.sort(total, -1)


def learned(lessons: pd.DataFrame, new: pd.DataFrame, names: list[str], weight, starts: int) -> tuple[np.ndarray, list[str]]:
    """(rows of `new` x 8 weeks x 23 quantiles, in percent; things worth a look)"""
    x, y, n, w = lessons[names].to_numpy(float), lessons[[f"y{h}" for h in range(1, STEPS + 1)]].to_numpy(float), new[names].to_numpy(float), np.asarray(weight, float)
    now, notes = new["now"].to_numpy()[:, None, None], []
    out = to_percent(now + trees(x, y, w, n))
    try:
        out = (out + to_percent(now + network(x, y, w, n, starts))) / 2
    except Exception as e:   # the trees go on without it
        notes.append(f"made without the neural network: {e}")
    return out, notes
