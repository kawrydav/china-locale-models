import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from localechina import covid, data, flu, hub_pr, learner, submission, weekly
from localechina.submission import BEIJING, build, current_round, due, load_config, opens

CONFIG = load_config() | {"network": {"starts": 1}}
MONDAY = pd.Timestamp("2027-01-04")
at = lambda *x: datetime(*x, tzinfo=BEIJING)


def fake(folder, last="2026-12-21", later=None, covid_last=None):
    """Made-up numbers in the sources' format. `later` adds a week with this number, after the round's Monday, which must not be used."""
    folder.mkdir(parents=True, exist_ok=True)
    weeks = pd.date_range("2012-01-02", last, freq="7D")
    rng, t = np.random.default_rng(0), pd.DataFrame({"reference_date": weeks})
    for i, r in enumerate(data.REGIONS):
        p = 20 + 18 * np.cos(2 * np.pi * (np.arange(len(weeks)) - 2 * i) / 52.18) + rng.normal(0, 1, len(weeks))
        t[f"tests_{r}"] = 6000 - 2000 * i
        t[f"positives_{r}"] = (t[f"tests_{r}"] * p / 100).round()
        for v, s in (("h1", .2), ("h3", .7), ("b", .1)):
            t[f"{v}_{r}"] = (t[f"positives_{r}"] * s).round()
    for v in ("tests", "positives", "h1", "h3", "b"):
        t[f"{v}_national"] = t[f"{v}_south"] + t[f"{v}_north"]
    for p in flu.PLACES:
        t[f"positivity_{p}"] = 100 * t[f"positives_{p}"] / t[f"tests_{p}"]
    gap = t["reference_date"].between("2022-06-01", "2026-08-31")   # the second source closes this gap
    k = pd.concat([pd.DataFrame({"year": w.isocalendar().year, "week": w.isocalendar().week, "region": n, "tested": t[f"tests_{r}"], "positive": t[f"positives_{r}"],
                                 "h1n1pdm09": t[f"h1_{r}"], "h3n2": t[f"h3_{r}"], "b": t[f"b_{r}"]}) for n, r in (("south", "south"), ("north", "north"), ("total", "national"))
                   for w in [t["reference_date"].dt]])
    k[pd.concat([gap] * 3).to_numpy()].to_csv(folder / "regions.csv", index=False)
    t.loc[gap, [c for c in t if c.endswith(("_south", "_north"))]] = np.nan
    weeks = pd.date_range("2022-12-05", covid_last or last, freq="7D")
    c = pd.DataFrame({"reference_date": weeks, "ili_percent": (11 + 10 * np.cos(2 * np.pi * np.arange(len(weeks)) / 30) + rng.normal(0, .5, len(weeks))).round(1)})
    if later is not None:
        t = pd.concat([t, t.iloc[[-1]].assign(reference_date=MONDAY + data.WEEK, positivity_national=later, positivity_south=later, positivity_north=later)])
        c = pd.concat([c, pd.DataFrame({"reference_date": [MONDAY + data.WEEK], "ili_percent": later})])
    t.to_csv(folder / "flu.csv", index=False)
    c.to_csv(folder / "covid.csv", index=False)
    return folder


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return fake(tmp_path_factory.mktemp("data"))


@pytest.fixture(autouse=True, scope="module")
def small():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(learner, "TREES", 15)   # the tests are about the code, not the forecast
        m.setattr(learner, "PASSES", 2)
        yield


@pytest.fixture(scope="module")
def table(folder):
    return build(CONFIG, MONDAY, folder)


def test_the_file_follows_the_hubs_format(table):
    t, notes = table
    assert list(t.columns) == ["reference_date", "target", "horizon", "target_end_date", "location", "output_type", "output_type_id", "value"]
    assert len(t) == 2 * 8 * 23 and set(t["target"]) == {"wk inc flu prop ili", "wk inc covid prop ili"} and notes == []
    assert dict(zip(t["horizon"], t["target_end_date"])) == {h: str((MONDAY + h * data.WEEK).date()) for h in range(-1, 7)}
    assert list(t["output_type_id"][:3]) == ["0.01", "0.025", "0.05"] and t["value"].between(0, 100).all() and set(t["location"]) == {"CN"}


def test_numbers_from_after_the_round_are_not_used(table, tmp_path):
    other, _ = build(CONFIG, MONDAY, fake(tmp_path, later=99.0))
    pd.testing.assert_frame_equal(table[0], other)


def test_the_second_source_closes_the_gap(folder, tmp_path):
    assert data.flu(folder)["positivity_south"].notna().all()
    alone = fake(tmp_path)
    (alone / "regions.csv").unlink()
    assert data.flu(alone)["positivity_south"].isna().sum() > 200
    assert len(build(CONFIG, MONDAY, alone)[0]) == 368   # still works without it


def test_a_week_that_does_not_add_up_is_left_out(tmp_path):
    f = fake(tmp_path)
    k = pd.read_csv(f / "regions.csv")
    k.loc[(k["region"] == "south") & (k["year"] == 2024) & (k["week"] == 10), "tested"] += 50
    k.to_csv(f / "regions.csv", index=False)
    assert data.flu(f)["tests_south"].isna().sum() == 1


def test_clues_do_not_look_ahead(folder):
    d = data.flu(folder)
    names = [c for c in flu.table(d) if not c.startswith("y")]
    a, b = flu.table(d), flu.table(d.iloc[:-30])
    both = a.merge(b[["week", "place"]], on=["week", "place"])
    pd.testing.assert_frame_equal(both[names], b[names])


def test_logit_and_back():
    p = np.array([0, .3, 12, 50, 99.9, 100])
    assert np.allclose(learner.to_percent(learner.to_logit(p)), p)


def test_south_and_north_together():
    s, n = 40 + 4 * learner.Z[None], 20 + 4 * learner.Z[None]
    wide, narrow = flu.together(s, n, .5, .99)[0], flu.together(s, n, .5, 0)[0]
    assert abs(wide[11] - 30) < .2 and abs(narrow[11] - 30) < .2
    assert abs((wide[19] - wide[3]) / (s[0][19] - s[0][3]) - 1) < .03 and abs((narrow[19] - narrow[3]) / (wide[19] - wide[3]) - .5 ** .5) < .03


def test_the_unusual_years_are_never_learned_from(folder, monkeypatch):
    seen = {}
    monkeypatch.setattr(flu, "learned", lambda past, new, names, weight, starts: seen.update(past=past) or (np.zeros((3, 8, 23)), []))
    flu.forecast(data.flu(folder), CONFIG)
    past = seen["past"]
    assert not learner.unusual(past["week"]).any() and past.loc[past["week"] == "2020-01-20", "y1"].notna().all() and past.loc[past["week"] == "2020-01-20", "y2"].isna().all()


def test_without_the_network_the_trees_go_on(folder, monkeypatch):
    def broken(*a):
        raise RuntimeError("no torch")
    monkeypatch.setattr(learner, "network", broken)
    t, notes = build(CONFIG, MONDAY, folder)
    assert len(t) == 368 and len(notes) == 2 and "no torch" in notes[0]


def test_odd_numbers_are_reported(folder):
    d, c = data.flu(folder), data.covid(folder)
    assert data.problems(d, c) == []
    d.iloc[-1, d.columns.get_loc("positivity_national")] += 30
    c.iloc[-1] = np.nan
    assert len(data.problems(d, c)) == 3


def test_rounds_close_wednesday_midnight_in_beijing():
    assert current_round(at(2027, 1, 6, 23, 58)) == date(2027, 1, 4) and current_round(at(2027, 1, 6, 23, 59)) == date(2027, 1, 11)
    assert current_round(at(2027, 1, 1, 7)) == date(2027, 1, 4) and opens(MONDAY) == at(2027, 1, 1) and due(MONDAY) == at(2027, 1, 6, 23, 59)


def set_clock(monkeypatch, now):
    monkeypatch.setattr(weekly, "datetime", type("Clock", (datetime,), {"now": classmethod(lambda cls, tz=None: now)}))


def test_weekly_waits_saves_once_and_raises_the_alarm(folder, tmp_path, monkeypatch, capsys):
    set_clock(monkeypatch, at(2027, 1, 1, 9))
    assert weekly.run(CONFIG, at(2027, 1, 8, 9), tmp_path, source=folder) == 0 and not list(tmp_path.iterdir())   # next round: numbers not out
    assert weekly.run(CONFIG, at(2027, 1, 12, 13), tmp_path, source=folder) == 1                                    # the day before it closes: alarm
    assert weekly.run(CONFIG, at(2027, 1, 7, 9), tmp_path, source=folder) == 0 and not list(tmp_path.iterdir())     # Thursday: not open
    assert weekly.run(CONFIG, at(2027, 1, 1, 9), tmp_path, source=folder) == 0
    saved = tmp_path / "2027-01-04-kawrydav-blend.csv"
    before = saved.read_bytes()
    assert weekly.run(CONFIG, at(2027, 1, 5, 15), tmp_path, source=folder) == 0 and saved.read_bytes() == before and b"\r" not in before
    newest = data.flu(folder)["positivity_national"].iloc[-1]
    assert f"{newest:.1f}" not in capsys.readouterr().out   # China CDC's numbers must not end up in the public records
    set_clock(monkeypatch, at(2027, 1, 7, 1))   # the deadline passes while the forecast is being made
    assert weekly.run(CONFIG, at(2027, 1, 6, 15), tmp_path / "late", source=folder) == 1 and not (tmp_path / "late").exists()


def test_one_late_illness_does_not_stop_the_other(tmp_path, monkeypatch):
    source = fake(tmp_path / "data", covid_last="2026-12-14")
    set_clock(monkeypatch, at(2027, 1, 4, 9))
    assert weekly.missing(MONDAY, source) == ["covid"]
    assert weekly.run(CONFIG, at(2027, 1, 4, 9), tmp_path / "out", source=source) == 0 and not (tmp_path / "out").exists()
    assert weekly.run(CONFIG, at(2027, 1, 5, 13), tmp_path / "out", source=source) == 1
    assert set(pd.read_csv(tmp_path / "out" / "2027-01-04-kawrydav-blend.csv")["target"]) == {"wk inc flu prop ili"}


class FakeGitHub:
    """Remembers what was asked of it. The fork starts as a copy of an empty hub."""
    def __init__(self):
        self.files, self.pulls, self.branches = {}, [], {"main"}

    def call(self, method, path, body=None):
        import base64
        if path.endswith("/merge-upstream"):
            return 200, {}
        if "/git/ref/heads/" in path:
            return (200, {"object": {"sha": "s"}}) if path.split("/heads/")[1] in self.branches else (404, None)
        if path.endswith("/git/refs"):
            self.branches.add(body["ref"].removeprefix("refs/heads/"))
            return 201, {}
        if "/contents/" in path:
            repo, rest = path.removeprefix("/repos/").split("/contents/")
            name, _, ref = rest.partition("?ref=")
            if method == "PUT":
                self.files[repo, body["branch"], name] = base64.b64decode(body["content"])
                return 201, {}
            got = self.files.get((repo, ref, name))
            return (200, {"content": base64.b64encode(got).decode(), "sha": "x"}) if got is not None else (404, None)
        if "/pulls" in path:
            if method == "POST":
                self.pulls.append(body | {"state": "open", "html_url": "https://example.org/1"})
                return 201, self.pulls[-1]
            return 200, self.pulls
        raise AssertionError(path)


def test_sending_once_with_the_registration(tmp_path, capsys):
    gh, now = FakeGitHub(), at(2027, 1, 1, 9)
    assert hub_pr.submit(CONFIG, gh, now, tmp_path) == 0 and not gh.pulls   # nothing saved yet
    (tmp_path / "2027-01-04-kawrydav-blend.csv").write_bytes(b"a\n")
    assert hub_pr.submit(CONFIG, gh, at(2026, 12, 31, 9), tmp_path) == 0 and not gh.pulls   # Thursday: not open
    hub_pr.submit(CONFIG, gh, now, tmp_path)
    hub_pr.submit(CONFIG, gh, now, tmp_path)
    assert len(gh.pulls) == 1 and gh.pulls[0]["head"] == "kawrydav:kawrydav-blend-2027-01-04" and "unchanged" in capsys.readouterr().out
    assert sorted(name for _, _, name in gh.files) == ["model-metadata/kawrydav-blend.yaml", "model-output/kawrydav-blend/2027-01-04-kawrydav-blend.csv"]


def test_no_numbers_from_china_cdc_are_stored_here():
    from localechina.record import git
    listed = git("ls-files")
    if not listed:
        pytest.skip("not a git repository")
    assert [f for f in listed.splitlines() if Path(f).suffix in (".csv", ".xlsx", ".pkl", ".parquet") and not f.startswith("forecasts/")] == ["localechina/weather.csv"]   # Open-Meteo, CC BY 4.0
