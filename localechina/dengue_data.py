"""Downloads what the dengue forecast needs at each run and puts it into one monthly table.

The case numbers belong to China CDC and the visitors in Cambodia to its Ministry of Tourism. They stay in the folder data-dengue/, which is never
committed, and nothing here prints them. Only the weather history is kept in the repo (weather.csv, Open-Meteo, CC BY 4.0).
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DASHBOARD, ROOT, download

DATA = ROOT / "data-dengue"
HUB = "https://raw.githubusercontent.com/dailypartita/China-Infectious-Disease-Forecast-Hub/main/target-data/time-series.csv"
GUANGDONG = DASHBOARD + "processed/guangdong_dengue_monthly_cleaned_2004_present.csv"
HONG_KONG = "https://www.censtatd.gov.hk/api/get.php?id=650-80001&lang=en&full_series=1"
OPENDENGUE = "https://raw.githubusercontent.com/OpenDengue/master-repo/main/assets/"
OPENDENGUE_LIST = "https://api.github.com/repos/OpenDengue/master-repo/contents/assets"
CAMBODIA = "https://www.nagacorp.com/en/ir/tourism/tourism_statistics_{:%Y%m}.pdf"
OPEN_METEO = ("https://archive-api.open-meteo.com/v1/archive?latitude={}&longitude={}&start_date={}&end_date={}"
              "&daily=temperature_2m_mean,precipitation_sum&timezone=Asia%2FShanghai")
STATIONS = {"guangzhou": (23.13, 113.26), "jinghong": (22.01, 100.80), "ruili": (24.01, 97.85)}   # Guangdong; the other two in Yunnan
WEATHER = Path(__file__).with_name("weather.csv")
NEIGHBORS = {"mm": "MYANMAR", "kh": "CAMBODIA", "la": "LAO PEOPLE'S DEMOCRATIC REPUBLIC", "vn": "VIET NAM", "th": "THAILAND"}
TAIWAN = ["KAOHSIUNG CITY", "TAINAN CITY", "PINGTUNG COUNTY"]   # the places with big waves, the rest is added up
CARRY = 3   # months for which a late neighbor or travel number is carried forward
AGENT = {"User-Agent": "Mozilla/5.0"}   # some sites refuse Python's own name
month = lambda s: pd.Period(s, "M")


# --- Downloads ---

def newest_opendengue() -> str:
    try:
        names = [f["name"] for f in json.loads(download(OPENDENGUE_LIST))]
        ours = [n for n in names if re.fullmatch(r"Temporal_extract_East_Southeast_Asia_V[\d_]+\.zip", n)]
        return max(ours, key=lambda n: [int(v) for v in re.findall(r"\d+", n)])
    except (OSError, ValueError):   # the list is not always available
        return "Temporal_extract_East_Southeast_Asia_V1_4.zip"


def get_weather(folder: Path, today: date) -> None:
    """The months after the stored history."""
    start = (pd.read_csv(WEATHER)["month"].map(month).max() + 1).start_time.date()
    rows = []
    for name, (lat, lon) in STATIONS.items():
        d = json.loads(download(OPEN_METEO.format(lat, lon, start, max(start, today - timedelta(days=2)))))["daily"]
        rows.append(pd.DataFrame({"day": d["time"], "station": name, "temperature": d["temperature_2m_mean"], "rain": d["precipitation_sum"]}))
    pd.concat(rows).to_csv(folder / "weather_new.csv", index=False)


def get_cambodia(folder: Path, today: date) -> None:
    """Visitors from China. Each monthly report has its month and the same month one year earlier, so every second year is enough."""
    last = pd.Period(today, "M") - 1
    want = [m for m in pd.period_range("2015-01", last, freq="M") if m.year % 2 or m.year == last.year] + [month("2024-12")]

    def read(m):
        try:
            request = urllib.request.Request(CAMBODIA.format(m.start_time), headers=AGENT)
            with urllib.request.urlopen(request, timeout=60) as r:
                pdf = r.read()
            if not pdf.startswith(b"%PDF"):
                return m, None   # not published yet
            f = folder / f"cambodia_{m}.pdf"
            f.write_bytes(pdf)
            text = subprocess.run(["pdftotext", "-layout", str(f), "-"], capture_output=True, check=True, timeout=60).stdout.decode("utf-8", "replace")
            f.unlink()
            return m, visitors(text)
        except (OSError, subprocess.SubprocessError):
            return m, None

    with ThreadPoolExecutor(4) as pool:
        got = {m: v for m, v in pool.map(read, want) if v}
    if len(got) < .8 * len(want):
        raise OSError(f"only {len(got)} of {len(want)} reports could be read")
    s = {m - 12: before for m, (before, _) in got.items()} | {m: now for m, (_, now) in got.items()}
    pd.Series(s, name="visitors").sort_index().rename_axis("month").to_csv(folder / "cambodia.csv")


def visitors(report: str) -> tuple[int, int] | None:
    """(the same month one year earlier, this month), from the last row for China: by plane, land and water added up."""
    rows = [re.findall(r"(?<![\d.])\d[\d,]*(?![\d.%])", line.split("China", 1)[1]) for line in report.split("\n") if re.match(r"\s*China\s", line)]
    rows = [[int(v.replace(",", "")) for v in r] for r in rows if len(r) >= 4]
    return (rows[-1][0], sum(rows[-1][1:4])) if rows else None


def update(folder: Path = DATA, today: date | None = None) -> list[str]:
    """Returns what went wrong. Only China's own numbers are indispensable."""
    folder.mkdir(parents=True, exist_ok=True)
    today, notes = today or date.today(), []
    (folder / "hub.csv").write_bytes(download(HUB))
    save = lambda name, url: (folder / name).write_bytes(download(url))
    for what, name, get in (("Guangdong's numbers", "guangdong.csv", lambda: save("guangdong.csv", GUANGDONG)),
                            ("the weather", "weather_new.csv", lambda: get_weather(folder, today)),
                            ("dengue in the neighboring countries", "opendengue.zip", lambda: save("opendengue.zip", OPENDENGUE + newest_opendengue())),
                            ("travel through Hong Kong", "hongkong.json", lambda: save("hongkong.json", urllib.request.Request(HONG_KONG, headers=AGENT))),
                            ("visitors from China in Cambodia", "cambodia.csv", lambda: get_cambodia(folder, today))):
        (folder / name).unlink(missing_ok=True)
        try:
            get()
        except (OSError, ValueError, KeyError) as e:
            (folder / name).unlink(missing_ok=True)
            notes.append(f"made without {what}: {e}")
    return notes


# --- Tables ---

def china(folder: Path = DATA) -> pd.Series:
    d = pd.read_csv(folder / "hub.csv")
    d = d[(d["target"] == "mo inc dengue cases") & (d["location"] == "CN")]
    return d.assign(month=d["target_end_date"].map(lambda v: month(v[:7]))).drop_duplicates("month", keep="last").set_index("month")["observation"].astype(float).sort_index().dropna()


def weather(folder: Path = DATA) -> pd.DataFrame:
    """Temperature and rain at the three stations, each against the average of the same month in all earlier years (at least 8, from 1994 on)."""
    w = pd.read_csv(WEATHER, index_col="month")
    w.index = pd.PeriodIndex(w.index, freq="M")
    if (folder / "weather_new.csv").exists():
        d = pd.read_csv(folder / "weather_new.csv", parse_dates=["day"]).dropna()
        g = d.assign(month=d["day"].dt.to_period("M")).groupby(["month", "station"])
        new = pd.DataFrame({"temperature": g["temperature"].mean(), "rain": g["rain"].sum() / g.size(), "days": g.size()}).reset_index()
        new["rain"] *= new["month"].dt.days_in_month   # a month that is not over yet
        new = new[new["days"] >= 20].pivot(index="month", columns="station", values=["temperature", "rain"])
        new.columns = [f"{kind}_{station}" for kind, station in new.columns]
        w = pd.concat([w, new[~new.index.isin(w.index)]])
    w = w.apply(lambda c: np.log(c + 10) if c.name.startswith("rain") else c)
    return w - w.groupby(w.index.month).transform(lambda v: v.expanding(8).mean().shift(1))


def opendengue(folder: Path = DATA) -> pd.DataFrame | None:
    if not (folder / "opendengue.zip").exists():
        return None
    z = zipfile.ZipFile(folder / "opendengue.zip")
    name = next(n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__"))
    d = pd.read_csv(io.BytesIO(z.read(name)), low_memory=False)
    d["first"], d["last"] = pd.to_datetime(d["calendar_start_date"]), pd.to_datetime(d["calendar_end_date"])
    return d


def country(d: pd.DataFrame, name: str) -> pd.Series:
    """Cases by month: national numbers first, then sums of provinces; weeks are spread over their days."""
    d, out, keys = d[(d["adm_0_name"] == name) & (d["first"] >= "2000-01-01")], [], ["adm_1_name", "adm_2_name"]
    d = d.assign(**{k: d[k].astype(object).fillna("") for k in keys})
    for level in ("Admin0", "Admin1", "Admin2"):
        x = d[d["S_res"] == level]
        m, w = x[x["T_res"] == "Month"], x[x["T_res"] == "Week"]
        if len(m):
            out.append(m.groupby([m["first"].dt.to_period("M")] + [m[k] for k in keys])["dengue_total"].max().groupby(level=0).sum())
        if len(w):
            w = w.groupby(["first", "last"] + [w[k] for k in keys])["dengue_total"].max().groupby(level=[0, 1]).sum().reset_index()
            days = {}
            for start, end, v in w.itertuples(index=False):
                for day in pd.date_range(start, end):
                    total = days.setdefault(day.to_period("M"), [0., 0])
                    total[0] += v / ((end - start).days + 1)
                    total[1] += 1
            out.append(pd.Series({k: v / n * k.days_in_month for k, (v, n) in days.items() if n >= .7 * k.days_in_month}))
    if not out:
        return pd.Series(dtype=float, index=pd.PeriodIndex([], freq="M"))
    s = out[0]
    for other in out[1:]:
        s = s.combine_first(other)
    return s.sort_index()


def places(d: pd.DataFrame | None) -> dict[tuple[str, str], pd.Series]:
    """Monthly cases in Taiwan and in the provinces of Thailand and Vietnam, for the network that also learns from them."""
    out = {}
    if d is None:
        return out
    d = d[d["first"] >= "1998-01-01"].assign(month=lambda t: (t["first"] + (t["last"] - t["first"]) / 2).dt.to_period("M"))
    w = d[(d["adm_0_name"] == "TAIWAN") & (d["S_res"] != "Admin0")].groupby(["adm_1_name", "month"])["dengue_total"].sum()
    if len(w):   # Taiwan lists only weeks with cases, so a missing week means none
        name, when = w.index.get_level_values(0), pd.period_range("1998-01", f"{w.index.get_level_values(1).max().year}-12", freq="M")
        for c in TAIWAN:
            out["tw", c] = w[c].reindex(when).fillna(0)
        out["tw", "REST"] = w[~name.isin(TAIWAN)].groupby(level=1).sum().reindex(when).fillna(0)
        out["tw", "ALL"] = w.groupby(level=1).sum().reindex(when).fillna(0)
    for key, c in (("th", "THAILAND"), ("vn", "VIET NAM")):
        m = d[(d["adm_0_name"] == c) & (d["S_res"] == "Admin1") & (d["T_res"] == "Month")].groupby(["adm_1_name", "month"])["dengue_total"].sum()
        for a in m.index.get_level_values(0).unique():
            s = m[a].sort_index()
            if len(s) >= 100:
                out[key, a] = s.reindex(pd.period_range(s.index[0], s.index[-1], freq="M"))
    return out


def table(folder: Path = DATA, d: pd.DataFrame | None = None, until: pd.Period | None = None) -> tuple[pd.DataFrame, list[str]]:
    """(one row per month up to the month after China's newest number, things worth a look)"""
    c, notes = china(folder), []
    c = c if until is None else c[c.index <= until]
    newest = c.index[-1]
    t = pd.DataFrame(index=pd.period_range("2004-01", newest + 1, freq="M"))
    t["china"] = c
    g = pd.Series(np.nan, t.index)
    if (folder / "guangdong.csv").exists():
        x = pd.read_csv(folder / "guangdong.csv", encoding="utf-8-sig")
        g = x.set_index(pd.PeriodIndex(x["month"], freq="M"))["cases"].astype(float).reindex(t.index)
        if (g > t["china"] * 1.02 + 5).iloc[-13:].any():
            notes.append("Guangdong has more cases than all of China in a recent month")
    t["guangdong"] = np.expm1(np.log1p(g).interpolate(limit=3, limit_area="inside")).clip(upper=t["china"])
    t["rest"] = (t["china"] - t["guangdong"]).clip(lower=0)
    t = t.join(weather(folder))
    for k, name in NEIGHBORS.items():
        v = np.log1p(country(d, name).reindex(t.index)) if d is not None else pd.Series(np.nan, t.index)
        t[f"near_{k}"] = v - v.groupby(v.index.month).transform(lambda x: x.expanding(3).mean().shift(1))
    t["neighbors"] = t[[f"near_{k}" for k in NEIGHBORS]].mean(axis=1)   # how much more dengue than usual for the month
    t["hongkong"] = t["cambodia"] = np.nan
    if (folder / "hongkong.json").exists():
        h = pd.DataFrame(json.loads((folder / "hongkong.json").read_text(encoding="utf-8"))["dataSet"])
        h = h[(h["freq"] == "M") & (h["REGION"] == "SA")]   # visitors from South and Southeast Asia
        t["hongkong"] = h.set_index(pd.PeriodIndex(h["period"].str[:4] + "-" + h["period"].str[4:], freq="M"))["figure"].astype(float)
    if (folder / "cambodia.csv").exists():
        k = pd.read_csv(folder / "cambodia.csv")
        t["cambodia"] = k.set_index(pd.PeriodIndex(k["month"], freq="M"))["visitors"].astype(float)
    for name, what in (("neighbors", "dengue in the neighboring countries"), ("hongkong", "travel through Hong Kong"), ("cambodia", "visitors from China in Cambodia")):
        last = t[name].last_valid_index()
        if last is not None:
            late = (newest - 1 - last).n
            if late > 0:
                print(f"{what}: {late} month(s) later than usual")
            if late > CARRY:
                notes.append(f"{what}: too old to be used")
            t[name] = t[name].ffill(limit=CARRY)
    if t["china"].iloc[-25:-1].isna().any():
        notes.append("China: a recent month is missing")
    return t, notes
