"""Puts both forecasts into the hub's submission file."""
from __future__ import annotations

import tomllib
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import covid, data, flu
from .data import DATA, ROOT
from .learner import LEVELS, STEPS

BEIJING = ZoneInfo("Asia/Shanghai")
TARGETS = {"flu": "wk inc flu prop ili", "covid": "wk inc covid prop ili"}
HORIZONS = range(-1, 7)   # weeks from the round's Monday
BEHIND = pd.Timedelta(weeks=2)   # when a round closes, the newest published week started two weeks before the round's Monday
COLUMNS = ["reference_date", "target", "horizon", "target_end_date", "location", "output_type", "output_type_id", "value"]


def load_config(path: Path = ROOT / "settings.toml") -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def opens(monday) -> datetime:
    d = pd.Timestamp(monday).date() - timedelta(days=3)
    return datetime(d.year, d.month, d.day, tzinfo=BEIJING)


def due(monday) -> datetime:
    """Wednesday at 23:59 in Beijing."""
    d = pd.Timestamp(monday).date() + timedelta(days=2)
    return datetime(d.year, d.month, d.day, 23, 59, tzinfo=BEIJING)


def current_round(now: datetime) -> date:
    """The Monday that names the round closing next."""
    now = now.astimezone(BEIJING)
    monday = now.date() - timedelta(days=now.weekday())
    return monday if now < due(monday) else monday + timedelta(days=7)


def model_id(config: dict) -> str:
    return f"{config['submission']['team']}-{config['submission']['model']}"


def file_name(config: dict, monday) -> str:
    return f"{pd.Timestamp(monday).date()}-{model_id(config)}.csv"


def build(config: dict, monday, folder: Path = DATA, only=tuple(TARGETS)) -> tuple[pd.DataFrame, list[str]]:
    """(the submission table, things worth a look). Numbers from weeks after the round's Monday are never used."""
    monday = pd.Timestamp(monday)
    d, c = data.flu(folder)[:monday], data.covid(folder)[:monday]
    notes, rows = data.problems(d, c), []
    for name in only:
        newest, q, more = flu.forecast(d, config) if name == "flu" else covid.forecast(c, d, config)
        notes += more
        print(f"{name}: newest week starts {newest.date()}, {'trees only' if more else 'trees and neural network used'}")
        for h in HORIZONS:
            week = monday + pd.Timedelta(weeks=h)
            step = (week - newest).days // 7
            if 1 <= step <= STEPS:
                rows.append(pd.DataFrame({"reference_date": str(monday.date()), "target": TARGETS[name], "horizon": h, "target_end_date": str(week.date()), "location": "CN",
                                          "output_type": "quantile", "output_type_id": [f"{v:g}" for v in LEVELS], "value": np.sort(q[step - 1]).round(4)}))
    table = pd.concat(rows, ignore_index=True)[COLUMNS]
    check(table)
    return table, notes


def check(t: pd.DataFrame) -> None:
    v = t["value"].to_numpy(float).reshape(-1, len(LEVELS))
    if not np.isfinite(v).all() or (v < 0).any() or (v > 100).any():
        raise ValueError("Forecast has values that are missing or not a percentage")
    if (np.diff(v, axis=1) < 0).any():
        raise ValueError("Quantiles are not in increasing order")
    if t.duplicated(["target", "horizon", "output_type_id"]).any():
        raise ValueError("A forecast is there twice")
