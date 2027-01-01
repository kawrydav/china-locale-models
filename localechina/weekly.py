"""The unattended weekly job: wait for the round's numbers, check them, and save one forecast before the deadline.

Meant to be run several times. Runs before the numbers are out, or after the forecast is saved, do nothing.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from . import data
from .data import DATA, ROOT
from .submission import BEHIND, BEIJING, TARGETS, build, current_round, due, file_name, opens

LATEST = timedelta(hours=36)   # so long before the deadline (Tuesday noon in Beijing), a forecast is made with what is there: a person must still accept it


def missing(monday, folder: Path = DATA) -> list[str]:
    """The targets whose newest week is not published yet."""
    need = pd.Timestamp(monday) - BEHIND
    d, c = data.flu(folder), data.covid(folder)
    there = {"flu": d[["positivity_national", "positivity_south", "positivity_north"]].dropna().index[-1], "covid": c.dropna().index[-1]}
    return [name for name in TARGETS if there[name] < need]


def run(config: dict, now: datetime | None = None, folder: Path = ROOT / "forecasts", practice: bool = False, source: Path = DATA) -> int:
    """Returns 0 if all is well (including 'nothing to do yet') and 1 if someone should look."""
    now = (now or datetime.now(BEIJING)).astimezone(BEIJING)
    monday = current_round(now)
    path = folder / file_name(config, monday)
    if path.exists():
        print(f"{path.name} is already saved")
        return 0
    if now < opens(monday) and not practice:
        print(f"The round of {monday} opens on Friday")
        return 0
    late, out = now >= due(monday) - LATEST, missing(monday, source)
    if out and not practice and (not late or len(out) == len(TARGETS)):
        print(f"{'STILL WAITING' if late else 'Waiting'}: the numbers for {' and '.join(out)} are not out yet")
        return int(late)
    if practice:
        out = []   # a rehearsal works with the numbers that are there
    table, notes = build(config, monday, source, [t for t in TARGETS if t not in out])
    notes += [f"made without {name}: its numbers are late" for name in out]
    if not practice and datetime.now(BEIJING) >= due(monday) and now < due(monday):
        print(f"MISSED: the deadline for {monday} passed while the forecast was being made")
        return 1
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    print(f"Saved {path.name}: {len(table)} rows")
    for n in notes:
        print("CHECK", n)
    return int(bool(notes))
