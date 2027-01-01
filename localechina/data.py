"""Downloads the weekly numbers at each run and puts them into tables. Weeks are named by their Monday.

The numbers belong to China CDC. They stay in the folder data/, which is never committed. Nothing here prints them either, because the printed
text is kept in the public record of each forecast.
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WEEK = pd.Timedelta(weeks=1)
DASHBOARD = "https://raw.githubusercontent.com/dailypartita/cn_cdc_dashboard/main/data/"
SOURCES = {"flu.csv": DASHBOARD + "cnic_influenza_weekly.csv", "covid.csv": DASHBOARD + "cncdc_surveillance_covid19.csv",
           "regions.csv": "https://raw.githubusercontent.com/Kiwi-Orange/china-flu-watch/main/data/archive/lab-weekly.csv"}
REGIONS = ("south", "north")
TYPES = {"h1": "h1n1pdm09", "h3": "h3n2", "b": "b"}


def download(url: str | urllib.request.Request, tries: int = 3) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(5)


def update(folder: Path = DATA) -> list[str]:
    """Returns what went wrong but does not stop the forecast. Only the years 2021 to 2026 of south and north come from the second source."""
    folder.mkdir(parents=True, exist_ok=True)
    notes = []
    for name, url in SOURCES.items():
        try:
            (folder / name).write_bytes(download(url))
        except OSError as e:
            if name != "regions.csv":
                raise
            (folder / name).unlink(missing_ok=True)
            notes.append(f"south and north from 2021 to 2026 could not be read: {e}")
    return notes


def weekly(t: pd.DataFrame) -> pd.DataFrame:
    t = t[t["reference_date"].dt.day_of_week == 0].drop_duplicates("reference_date").set_index("reference_date").sort_index()
    return t.asfreq("7D")


def flu(folder: Path = DATA) -> pd.DataFrame:
    """Share of positive tests (percent), tests, positives and virus types, for the south, the north and the whole country."""
    d = weekly(pd.read_csv(folder / "flu.csv", parse_dates=["reference_date"]))
    if (folder / "regions.csv").exists():
        k = pd.read_csv(folder / "regions.csv")
        k["monday"] = [pd.Timestamp.fromisocalendar(y, w, 1) for y, w in zip(k["year"], k["week"])]
        k = k.pivot(index="monday", columns="region", values=["tested", "positive", *TYPES.values()])
        k.columns = [f"{a}_{b}" for a, b in k.columns]
        k = k[(k["tested_south"] + k["tested_north"] == k["tested_total"]) & (k["positive_south"] + k["positive_north"] == k["positive_total"])]
        for r in REGIONS:
            for ours, theirs in {"tests": "tested", "positives": "positive", **TYPES}.items():
                d[f"{ours}_{r}"] = d[f"{ours}_{r}"].combine_first(k[f"{theirs}_{r}"]).reindex(d.index)
    for r in REGIONS:
        d[f"positivity_{r}"] = (100 * d[f"positives_{r}"] / d[f"tests_{r}"]).combine_first(d[f"positivity_{r}"])
    return d


def covid(folder: Path = DATA) -> pd.Series:
    """Share of flu-like patients with a positive COVID-19 test (percent), national."""
    return weekly(pd.read_csv(folder / "covid.csv", parse_dates=["reference_date"]))["ili_percent"].astype(float)


def problems(d: pd.DataFrame, c: pd.Series) -> list[str]:
    """Signs that the newest numbers were typed in wrongly or that a source has changed."""
    out, new = [], d.iloc[-8:]
    joined = sum(new[f"tests_{r}"] * new[f"positivity_{r}"] for r in REGIONS) / sum(new[f"tests_{r}"] for r in REGIONS)
    if (joined - new["positivity_national"]).abs().max() > .5:
        out.append("flu: south and north together do not match the national number")
    for name, x in (("flu", new["positivity_national"]), ("flu, south", new["positivity_south"]), ("flu, north", new["positivity_north"]), ("COVID-19", c.iloc[-8:])):
        if x.isna().any():
            out.append(f"{name}: a recent week is missing")
        if not x.dropna().between(0, 100).all():
            out.append(f"{name}: a recent number is not a percentage")
        elif len(x) and abs(np.diff(x.dropna().to_numpy()[-2:], prepend=np.nan)[-1]) > 20:
            out.append(f"{name}: the newest number is more than 20 points away from the week before")
    return out
