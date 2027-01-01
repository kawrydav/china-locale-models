"""Dengue in China by month: the average of five simple models, as 23 quantiles for the next 5 months.

1. ridge   a ridge regression on all clues
2. network a small neural network on the same clues
3. season  the change that is usual for this time of year (last 10 years)
4. pooled  a neural network that also learns from Taiwan, Thailand and Vietnam
5. level   the usual number of cases in each month of the last 5 years with open borders: most winter cases are travelers, whatever the last autumn was like

Everything works on log(cases + 1) and is trained from scratch at each run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import dengue_data
from .learner import LEVELS, Z

STEPS = 5
Q = len(LEVELS)
FIRST = pd.Period("2005-01", "M")
CLOSED = (pd.Period("2020-02", "M"), pd.Period("2022-12", "M"))   # closed borders, hardly any cases
HIGH = range(7, 12)   # July to November: errors are measured separately for these months
OWN = ("now", "d1", "d2", "d12", "m12", "s1", "c1", "s2", "c2", "s3", "c3")   # clues that every place has
STRENGTHS = (1, 3, 10, 30, 100, 300)


def own_clues(y: pd.Series) -> pd.DataFrame:
    angle = 2 * np.pi * y.index.month.to_numpy() / 12
    f = {"now": y, "d1": y - y.shift(1), "d2": y.shift(1) - y.shift(2), "d12": y - y.shift(12), "m12": y.rolling(12, min_periods=1).mean()}
    for k in (1, 2, 3):
        f |= {f"s{k}": np.sin(k * angle), f"c{k}": np.cos(k * angle)}
    return pd.DataFrame(f, index=y.index)


def moves(y: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({h: y.shift(-h) - y for h in range(1, STEPS + 1)})


def clues(t: pd.DataFrame) -> pd.DataFrame:
    """One row per month M, with what is known when M is China's newest number: weather until M+1, neighbors and travel until M-1."""
    y = np.log1p(t["china"])
    f = own_clues(y)
    for kind in ("temperature", "rain"):
        for place, x in (("gd", t[f"{kind}_guangzhou"]), ("yn", (t[f"{kind}_jinghong"] + t[f"{kind}_ruili"]) / 2)):
            f[f"{kind}_{place}_new"] = (x + x.shift(-1)) / 2
            f[f"{kind}_{place}_old"] = (x.shift(1) + x.shift(2) + x.shift(3)) / 3
    share = (np.log1p(t["guangdong"]) - np.log1p(t["rest"])).ffill(limit=dengue_data.CARRY)
    f["share"], f["share3"] = share, share.rolling(3, min_periods=1).mean()
    near = t["neighbors"].shift(1)
    f["near"], f["near_change"] = near, near - near.shift(3)
    year, recent = (np.log(t["hongkong"].rolling(n).sum() + 1000 * n).shift(1) for n in (12, 3))
    f["travel"], f["travel_change"], f["travel_near"] = year, (recent - recent.shift(12)).clip(-3, 3), near.fillna(0) + recent
    visits = np.log(t["cambodia"].rolling(3, min_periods=2).sum() + 300).shift(1)
    f["cambodia"], f["cambodia_change"] = visits, (visits - visits.shift(12)).clip(-3, 3)
    for h in range(1, STEPS + 1):   # the month to be forecast, one year earlier
        f[f"year_ago{h}"] = y.shift(12 - h) - y
    return f


def scaler(x: pd.DataFrame, limit: float):
    middle, spread = x.mean(), x.std() + 1e-6
    return lambda v: ((v - middle) / spread).clip(-limit, limit).fillna(0).to_numpy(float)   # a missing clue counts as average


def high(months, h: int) -> np.ndarray:
    return np.array([(m + h).month in HIGH for m in months])


def ridge(x, y, year, new, is_high, new_high) -> np.ndarray:
    """One month ahead. Its strength and its range come from predicting each year without having seen it."""
    def solve(x, y, strength):
        a, b = x.mean(0), y.mean()
        return a, b, np.linalg.solve((x - a).T @ (x - a) + strength * np.eye(x.shape[1]), (x - a).T @ (y - b))
    best = None
    for strength in STRENGTHS:
        e = np.zeros(len(y))
        for z in np.unique(year):
            a, b, w = solve(x[year != z], y[year != z], strength)
            e[year == z] = y[year == z] - b - (x[year == z] - a) @ w
        if best is None or (e ** 2).mean() < best[0]:
            best = (e ** 2).mean(), strength, e
    _, strength, e = best
    a, b, w = solve(x, y, strength)
    size = {k: np.sqrt((e[is_high == k] ** 2).mean()) for k in (True, False)}
    spread = lambda k: np.where(k, size[True], size[False])
    return b + (new - a) @ w + np.quantile(e / spread(is_high), LEVELS) * spread(new_high)


def train(x, y, new, hidden: int, noise: float, rate: float, steps: int, batches, starts: int) -> np.ndarray:
    """The average of several networks that differ in their random start. `batches(torch)` gives the rows for each step."""
    import torch
    nn = torch.nn
    torch.set_num_threads(1)
    T = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
    size = np.nanstd(y[1], 0)
    X, Y, N, levels, total = T(x), T(y[0] / size), T(new), T(LEVELS), 0
    for seed in range(starts):
        torch.manual_seed(seed)
        n = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.SiLU(), nn.Dropout(.15), nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(.15), nn.Linear(hidden, STEPS * Q))
        nn.init.zeros_(n[-1].weight)
        n[-1].bias.data = T(np.tile(Z * .7, STEPS))
        o = torch.optim.AdamW(n.parameters(), lr=rate, weight_decay=.02)
        plan = torch.optim.lr_scheduler.OneCycleLR(o, rate, total_steps=steps)
        for i in batches(torch):
            there = torch.isfinite(Y[i])
            d = torch.nan_to_num(Y[i])[..., None] - n(X[i] + noise * torch.randn_like(X[i])).view(-1, STEPS, Q)
            loss = (torch.maximum(levels * d, (levels - 1) * d).mean(-1) * there).sum() / there.sum()
            o.zero_grad()
            loss.backward()
            o.step()
            plan.step()
        n.eval()
        with torch.no_grad():
            total = total + n(N).view(STEPS, Q).numpy() * size[:, None] / starts
    return total


PASSES, POOL_STEPS = 60, 600


def network(x, y, new, starts: int) -> np.ndarray:
    def batches(torch):
        for _ in range(PASSES):
            yield from torch.randperm(len(x)).split(48)
    return train(x, (y, y), new, 32, .2, .005, PASSES * -(-len(x) // 48), batches, starts)


def pooled(f: pd.DataFrame, t: pd.DataFrame, others: dict, now: pd.Period, starts: int) -> np.ndarray:
    """Half of every step comes from China (with Guangdong and the rest as two more examples), half from Taiwan, Thailand and Vietnam in equal parts."""
    names = [c for c in f if not c.startswith("year_ago")]
    extra = f[[c for c in names if c not in OWN]]
    rows, answers, weight, kind = [], [], [], []

    def add(x, y, w, k):
        for h in y:
            y.loc[y.index + h > now, h] = np.nan
        keep = y.notna().any(axis=1) & x[list(OWN)].notna().all(axis=1) & (x.index <= now)
        rows.append(x[keep].reindex(columns=names))
        answers.append(y[keep].to_numpy())
        weight.append(np.full(keep.sum(), w))
        kind.append(np.full(keep.sum(), k))

    china = f.index >= FIRST
    add(f.loc[china, names], moves(f["now"])[china], 1., 0)
    for k, r in ((1, "guangdong"), (2, "rest")):
        if t[r].notna().sum() > 60:
            y = np.log1p(t[r])
            add(own_clues(y).join(extra)[china], moves(y)[china], .5, k)
    for (c, _), s in others.items():
        y = np.log1p(s)
        add(own_clues(y), moves(y), 1., {"tw": 3, "th": 4, "vn": 5}[c])
    x, y, weight, kind = pd.concat(rows, ignore_index=True), np.concatenate(answers), np.concatenate(weight), np.concatenate(kind)
    ready, who = scaler(x[kind <= 2], 5), lambda k: np.eye(6)[k] * 1.5
    here, abroad = np.flatnonzero(kind <= 2), np.flatnonzero(kind > 2)
    share = np.array([1 / (kind == k).sum() for k in kind[abroad]])

    def batches(torch):
        draw = lambda rows, w: torch.tensor(rows)[torch.multinomial(torch.tensor(w, dtype=torch.float32), POOL_STEPS * 48, True)].view(POOL_STEPS, 48)
        a, b = draw(here, weight[here]), draw(abroad, share)
        for j in range(POOL_STEPS):
            yield torch.cat([a[j], b[j]])

    return train(np.c_[ready(x), who(kind)], (y, y[kind == 0]), np.c_[ready(f.loc[[now], names]), who([0])], 48, .15, .004, POOL_STEPS, batches, starts)


def season(y: pd.Series, now: pd.Period) -> np.ndarray:
    """The changes from this month on in the last 10 years."""
    past = y[y.index <= now]
    change = [(past.shift(-h) - past).dropna() for h in range(1, STEPS + 1)]
    return np.array([y[now] + np.quantile(c[c.index.month == now.month][-10:], LEVELS) for c in change])


def level(y: pd.Series, now: pd.Period, years: int = 5) -> np.ndarray:
    """The average of the same month in the last 5 years with open borders. The range comes from the errors of the same rule in the past."""
    past = y[y.index <= now].dropna()
    past = past[(past.index < CLOSED[0]) | (past.index > CLOSED[1])]

    def usual(m):
        s = [past[m - 12 * k] for k in range(1, 12) if m - 12 * k in past.index][:years]
        return np.mean(s) if len(s) >= 3 else np.nan

    error = pd.Series({m: past[m] - usual(m) for m in past.index}).dropna()
    peak = high(error.index, 0)
    return np.array([usual(now + h) + np.quantile(error[peak == ((now + h).month in HIGH)], LEVELS) for h in range(1, STEPS + 1)])


def forecast(t: pd.DataFrame, others: dict, config: dict) -> tuple[pd.Period, np.ndarray, list[str]]:
    """(China's newest month; months ahead x 23 quantiles, in cases; things worth a look)"""
    y, notes = np.log1p(t["china"]), []
    now = y.last_valid_index()
    f = clues(t)
    past = f[(f.index >= FIRST) & (f.index <= now)]
    target = moves(y).loc[past.index]
    keep = target.notna().any(axis=1)
    past, target = past[keep], target[keep]
    ready = scaler(past, 4)
    x, new, year = ready(past), ready(f.loc[[now]]), past.index.year.to_numpy()
    lines = []
    for h in range(1, STEPS + 1):
        there = target[h].notna().to_numpy()
        lines.append(ridge(x[there], target[h].to_numpy()[there], year[there], new[0], high(past.index[there], h), (now + h).month in HIGH))
    members = {"ridge": y[now] + np.array(lines), "season": season(y, now), "level": level(y, now)}
    starts = config["network"]["starts"]
    try:
        members["network"] = y[now] + network(x, target.to_numpy(), new, starts)
        if others:
            members["pooled"] = y[now] + pooled(f, t, others, now, starts)
    except Exception as e:   # the other models go on without them
        notes.append(f"made without a neural network: {e}")
    print("dengue: the average of", ", ".join(members))
    q = np.mean([np.maximum(np.sort(m, -1), 0) for m in members.values()], 0)
    return now, np.expm1(q), notes
