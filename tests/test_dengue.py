import io
import json
import zipfile
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from localechina import dengue, dengue_data, dengue_job, hub_pr
from localechina.submission import BEIJING, load_config
from test_localechina import FakeGitHub

CONFIG = load_config() | {"network": {"starts": 1}}
ROUND = date(2027, 1, 1)
month = lambda s: pd.Period(s, "M")
at = lambda *x: datetime(*x, tzinfo=BEIJING)


def fake(folder, last="2026-11", later=None, only_china=False):
    """Made-up numbers in the sources' format. `later` adds December with this number, which the January round must not use."""
    folder.mkdir(parents=True, exist_ok=True)
    rng, months = np.random.default_rng(0), pd.period_range("2004-01", last, freq="M")
    wave = lambda m: 10 + 1500 * np.clip(np.sin(2 * np.pi * (m.month.to_numpy() - 6) / 12), 0, None) ** 2
    cases = (wave(months) * rng.lognormal(0, .5, len(months))).round()
    rows = pd.DataFrame({"target_end_date": [f"{m}-01" for m in months], "target": "mo inc dengue cases", "location": "CN", "observation": cases})
    if later is not None:
        rows = pd.concat([rows, rows.iloc[[-1]].assign(target_end_date="2026-12-01", observation=later)])
    other = rows.assign(target="wk inc flu prop ili", observation=50)
    pd.concat([other, rows]).to_csv(folder / "hub.csv", index=False)
    if only_china:
        return folder
    pd.DataFrame({"month": months.astype(str), "location": "GD", "cases": (cases * .6).round()}).to_csv(folder / "guangdong.csv", index=False, encoding="utf-8-sig")
    days = pd.date_range("2026-12-01", "2026-12-30")
    pd.concat([pd.DataFrame({"day": days, "station": s, "temperature": 15., "rain": 1.}) for s in dengue_data.STATIONS]).to_csv(folder / "weather_new.csv", index=False)
    long, rows = pd.period_range("2000-01", "2026-10", freq="M"), []
    line = lambda c, level, a, res, first, last, v: {"adm_0_name": c, "S_res": level, "adm_1_name": a, "adm_2_name": None, "T_res": res, "calendar_start_date": first,
                                                     "calendar_end_date": last, "dengue_total": v}
    for c in dengue_data.NEIGHBORS.values():
        rows += [line(c, "Admin0", None, "Month", m.start_time.date(), m.end_time.date(), v) for m, v in zip(long, (wave(long) * rng.lognormal(0, .3, len(long))).round())]
    for a in ("A", "B"):
        rows += [line("THAILAND", "Admin1", a, "Month", m.start_time.date(), m.end_time.date(), v) for m, v in zip(long, wave(long).round())]
    for a in [*dengue_data.TAIWAN, "TAIPEI"]:
        rows += [line("TAIWAN", "Admin2", a, "Week", d.date(), (d + pd.Timedelta(days=6)).date(), 5) for d in pd.date_range("2001-01-01", "2024-12-01", freq="28D")]
    text = io.StringIO()
    pd.DataFrame(rows).to_csv(text, index=False)
    with zipfile.ZipFile(folder / "opendengue.zip", "w") as z:
        z.writestr("extract.csv", text.getvalue())
    travel = pd.period_range("2004-01", "2026-10", freq="M")
    h = [{"freq": "M", "REGION": "SA", "period": f"{m:%Y%m}", "figure": 200000 + 1000 * m.month} for m in travel] + [{"freq": "Y", "REGION": "SA", "period": "2004", "figure": 1}]
    (folder / "hongkong.json").write_text(json.dumps({"dataSet": h}), encoding="utf-8")
    pd.DataFrame({"month": travel.astype(str), "visitors": 50000}).iloc[120:].to_csv(folder / "cambodia.csv", index=False)
    return folder


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return fake(tmp_path_factory.mktemp("dengue"))


@pytest.fixture(autouse=True, scope="module")
def small():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(dengue, "PASSES", 2)   # the tests are about the code, not the forecast
        m.setattr(dengue, "POOL_STEPS", 10)
        yield


@pytest.fixture(scope="module")
def table(folder):
    return dengue_job.build(CONFIG, ROUND, folder)


def test_the_file_follows_the_hubs_format(table):
    pytest.importorskip("torch")
    t, notes = table
    assert list(t.columns) == ["reference_date", "target", "horizon", "target_end_date", "location", "output_type", "output_type_id", "value"] and notes == []
    assert len(t) == 5 * 23 and set(t["reference_date"]) == {"2027-01-01"} and t["value"].dtype.kind == "i" and (t["value"] >= 0).all()
    assert dict(zip(t["horizon"], t["target_end_date"])) == {-1: "2026-12-01", 0: "2027-01-01", 1: "2027-02-01", 2: "2027-03-01", 3: "2027-04-01"}
    assert list(t["output_type_id"][:3]) == ["0.01", "0.025", "0.05"]


def test_numbers_from_after_the_cutoff_are_not_used(folder):
    d = dengue_data.opendengue(folder)
    a, _ = dengue_data.table(folder, d, until=month("2024-06"))
    f, b = dengue.clues(a), dengue.clues(dengue_data.table(folder, d)[0])
    assert a["china"].last_valid_index() == month("2024-06")
    pd.testing.assert_frame_equal(f[:"2024-06"], b[:"2024-06"])   # a month's clues never change afterwards


def test_a_december_number_is_used_only_as_the_newest_month(folder, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(dengue, "forecast", lambda t, o, c: seen.update(t=t) or (t["china"].last_valid_index(), np.ones((5, 23)), []))
    out, _ = dengue_job.build(CONFIG, ROUND, fake(tmp_path, later=99999))
    assert seen["t"]["china"].last_valid_index() == month("2026-12") and sorted(set(out["horizon"])) == [0, 1, 2, 3]   # December is known then
    out, _ = dengue_job.build(CONFIG, date(2026, 12, 1), tmp_path)
    assert seen["t"]["china"].last_valid_index() == month("2026-11") and seen["t"]["china"].max() < 99999


def test_rounds_close_on_the_4th_or_the_3rd():
    assert dengue_job.due(ROUND) == at(2027, 1, 4, 23, 59) and dengue_job.due(date(2027, 2, 1)) == at(2027, 2, 3, 23, 59)   # February 1 is a Monday
    assert dengue_job.current_round(at(2027, 1, 4, 23, 58)) == ROUND and dengue_job.current_round(at(2027, 1, 4, 23, 59)) == date(2027, 2, 1)
    assert dengue_job.opens(date(2027, 2, 1)) == at(2027, 1, 29) and dengue_job.current_round(at(2026, 12, 29)) == date(2027, 1, 1)


def test_only_chinas_own_numbers_are_indispensable(tmp_path):
    t, notes = dengue_job.build(CONFIG, ROUND, fake(tmp_path, only_china=True))
    assert len(t) == 115 and not any("network" in n for n in notes)


def test_without_the_networks_the_others_go_on(folder, monkeypatch):
    def broken(*a):
        raise RuntimeError("no torch")
    monkeypatch.setattr(dengue, "network", broken)
    t, notes = dengue_job.build(CONFIG, ROUND, folder)
    assert len(t) == 115 and len(notes) == 1 and "no torch" in notes[0]


def test_late_neighbors_are_carried_forward_for_three_months(folder, capsys):
    d = dengue_data.opendengue(folder)
    when = pd.to_datetime(d["calendar_start_date"])
    t, notes = dengue_data.table(folder, d[when < "2026-09-01"])
    assert t["neighbors"]["2026-10"] == t["neighbors"]["2026-08"] and notes == [] and "2 month(s) later than usual" in capsys.readouterr().out
    t, notes = dengue_data.table(folder, d[when < "2026-06-01"])
    assert np.isnan(t["neighbors"]["2026-10"]) and len(notes) == 1


def test_the_usual_level_leaves_out_the_closed_years():
    months = pd.period_range("2004-01", "2026-11", freq="M")
    y = pd.Series(np.where((months >= "2020-02") & (months <= "2022-12"), 0., 5.), months)
    assert np.allclose(dengue.level(y, month("2026-11")), 5)


def test_reading_a_cambodian_report():
    report = "  China      262,763   122   25,749   115   461   0.0   -96.8\n  Chinese food 1\n  China      3,031    1,000   2,500   5   3,505   54.4   6489.5\n"
    assert dengue_data.visitors(report) == (3031, 3505) and dengue_data.visitors("nothing") is None


def set_clock(monkeypatch, now):
    monkeypatch.setattr(dengue_job, "datetime", type("Clock", (datetime,), {"now": classmethod(lambda cls, tz=None: now)}))


def test_the_job_waits_saves_once_and_keeps_chinas_numbers_private(folder, tmp_path, monkeypatch, capsys):
    set_clock(monkeypatch, at(2027, 1, 1, 9))
    run = lambda now, to=tmp_path: dengue_job.run(CONFIG, now, to, source=folder, update=lambda f: [])
    assert run(at(2027, 1, 20)) == 0 and run(at(2027, 1, 30)) == 0 and not list(tmp_path.iterdir())   # too early; then December is not out yet
    assert run(at(2027, 1, 1, 9)) == 0
    saved = tmp_path / "2027-01-01-kawrydav-dengue.csv"
    before = saved.read_bytes()
    assert run(at(2027, 1, 2, 9)) == 0 and saved.read_bytes() == before and b"\r" not in before
    newest = f"{dengue_data.china(folder).iloc[-1]:.0f}"
    assert newest not in capsys.readouterr().out.replace("2026-11", "").replace("115 rows", "")
    set_clock(monkeypatch, at(2027, 1, 5))   # the deadline passes while the forecast is being made
    assert run(at(2027, 1, 4, 23), tmp_path / "late") == 1 and not (tmp_path / "late").exists()


def test_a_late_month_gives_a_shorter_forecast_with_an_alarm(folder, tmp_path, monkeypatch):
    set_clock(monkeypatch, at(2027, 2, 3))
    assert dengue_job.run(CONFIG, at(2027, 2, 3), tmp_path, source=folder, update=lambda f: []) == 1
    assert sorted(set(pd.read_csv(tmp_path / "2027-02-01-kawrydav-dengue.csv")["horizon"])) == [-1, 0, 1, 2]


def test_sending_with_its_own_registration(tmp_path):
    gh = FakeGitHub()
    (tmp_path / "2027-01-01-kawrydav-dengue.csv").write_bytes(b"a\n")
    for _ in range(2):
        assert hub_pr.submit(CONFIG, gh, at(2027, 1, 1, 9), tmp_path, rounds=dengue_job) == 0
    assert len(gh.pulls) == 1 and gh.pulls[0]["head"] == "kawrydav:kawrydav-dengue-2027-01-01"
    assert sorted(name for _, _, name in gh.files) == ["model-metadata/kawrydav-dengue.yaml", "model-output/kawrydav-dengue/2027-01-01-kawrydav-dengue.csv"]
