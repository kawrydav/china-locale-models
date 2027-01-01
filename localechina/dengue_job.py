"""The monthly dengue round: its dates, its file, and the unattended job that saves one forecast before the deadline.

Rounds are named by the 1st of a month and cover the month before it, the month itself and the next three. They close on the 4th at 23:59 in Beijing,
or on the 3rd if the 1st is a Monday. At that time China's newest published month is the one two months before.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import dengue, dengue_data
from .dengue_data import DATA
from .learner import LEVELS
from .submission import BEIJING, COLUMNS

TARGET = "mo inc dengue cases"
HORIZONS = range(-1, 4)   # months from the round's month
LATEST = timedelta(hours=36)   # so long before the deadline a forecast is made with what is there: a person must still accept it


def model_id(config: dict) -> str:
    return f"{config['submission']['team']}-{config['dengue']['model']}"


def file_name(config: dict, first: date) -> str:
    return f"{first}-{model_id(config)}.csv"


def opens(first: date) -> datetime:
    """Three days before the 1st. Most rounds open earlier at the hub, but by then the weather of the whole month before is known."""
    d = first - timedelta(days=3)
    return datetime(d.year, d.month, d.day, tzinfo=BEIJING)


def due(first: date) -> datetime:
    d = first + timedelta(days=2 if first.weekday() == 0 else 3)
    return datetime(d.year, d.month, d.day, 23, 59, tzinfo=BEIJING)


def current_round(now: datetime) -> date:
    """The 1st of the month that names the round closing next."""
    first = now.astimezone(BEIJING).date().replace(day=1)
    return first if now < due(first) else (first + timedelta(days=32)).replace(day=1)


def build(config: dict, first: date, folder: Path = DATA) -> tuple[pd.DataFrame, list[str]]:
    """(the submission table, things worth a look). Numbers from the round's month or later are never used."""
    this = pd.Period(first, "M")
    d = dengue_data.opendengue(folder)
    t, notes = dengue_data.table(folder, d, until=this - 1)
    newest, q, more = dengue.forecast(t, dengue_data.places(d), config)
    print(f"dengue: newest month {newest}")
    rows = []
    for h in HORIZONS:
        step = (this + h - newest).n
        if 1 <= step <= dengue.STEPS:
            rows.append(pd.DataFrame({"reference_date": str(first), "target": TARGET, "horizon": h, "target_end_date": str((this + h).start_time.date()), "location": "CN",
                                      "output_type": "quantile", "output_type_id": [f"{v:g}" for v in LEVELS], "value": np.rint(np.sort(q[step - 1]))}))
    out = pd.concat(rows, ignore_index=True)[COLUMNS]
    v = out["value"].to_numpy(float).reshape(-1, len(LEVELS))
    if not np.isfinite(v).all() or (v < 0).any() or (v > 1e6).any() or (np.diff(v, axis=1) < 0).any():
        raise ValueError("The forecast has values that are missing, impossible or not in order")
    return out.astype({"value": int}), notes + more


def run(config: dict, now: datetime | None = None, folder: Path = dengue_data.ROOT / "forecasts", practice: bool = False, source: Path = DATA, update=dengue_data.update) -> int:
    """Returns 0 if all is well (including 'nothing to do yet') and 1 if someone should look."""
    now = (now or datetime.now(BEIJING)).astimezone(BEIJING)
    first = current_round(now)
    path = folder / file_name(config, first)
    if path.exists():
        print(f"{path.name} is already saved")
        return 0
    if now < opens(first) and not practice:
        print(f"The forecast for the round of {first} is made from {opens(first).date()} on")
        return 0
    notes = update(source)
    late = now >= due(first) - LATEST
    if dengue_data.china(source).index[-1] < pd.Period(first, "M") - 2 and not practice:
        if not late:
            print("Waiting: China's newest month is not out yet")
            return 0
        notes.append("made without China's newest month: it is late")
    table, more = build(config, first, source)
    if not practice and datetime.now(BEIJING) >= due(first) and now < due(first):
        print(f"MISSED: the deadline for {first} passed while the forecast was being made")
        return 1
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    print(f"Saved {path.name}: {len(table)} rows")
    for n in notes + more:
        print("CHECK", n)
    return int(bool(notes + more))
