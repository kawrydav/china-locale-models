"""python -m localechina update | forecast [--date YYYY-MM-DD] | weekly [--practice FOLDER] | dengue [--practice FOLDER] | submit [--dengue] [--check]"""
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import data, dengue_data, dengue_job, hub_pr, record, submission, weekly
from .submission import BEIJING, build, current_round, file_name, load_config


def main():
    p = argparse.ArgumentParser(prog="localechina")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update", help="download the newest numbers")
    f = sub.add_parser("forecast", help="download the numbers and write a round's submission file")
    f.add_argument("--date", help="the Monday that names the round (default: the round closing next)")
    f.add_argument("--allow-old-data", action="store_true", help="forecast even if this week's numbers are not out yet")
    w = sub.add_parser("weekly", help="unattended job: update, check, and save this week's forecast if the numbers are out")
    w.add_argument("--practice", metavar="FOLDER", help="rehearse with the numbers that are there, saving to this folder")
    g = sub.add_parser("dengue", help="the same for the monthly dengue round")
    g.add_argument("--practice", metavar="FOLDER", help="rehearse with the numbers that are there, saving to this folder")
    s = sub.add_parser("submit", help="send this week's saved forecast to the hub as a pull request (needs CHINA_PR_TOKEN)")
    s.add_argument("--dengue", action="store_true", help="send this month's dengue forecast instead")
    s.add_argument("--check", action="store_true", help="only check that the token can write to the fork")
    a = p.parse_args()
    config, now = load_config(), datetime.now(BEIJING)
    if a.cmd == "submit":
        gh = hub_pr.from_env()
        if gh is None:
            print("CHINA_PR_TOKEN is not set: forecasts can be made but not sent")
            raise SystemExit(0 if a.check else 1)
        raise SystemExit(hub_pr.check_access(config, gh) if a.check else hub_pr.submit(config, gh, now, rounds=dengue_job if a.dengue else submission))
    if a.cmd == "dengue":
        folder = Path(a.practice) if a.practice else data.ROOT / "forecasts"
        with record.keep(folder, folder / "records", dengue_data.DATA, config):
            raise SystemExit(dengue_job.run(config, now, folder, bool(a.practice)))
    monday = pd.Timestamp(getattr(a, "date", None) or current_round(now))
    if monday.weekday() != 0:
        raise SystemExit(f"{monday.date()} is not a Monday")
    folder = Path(a.practice) if getattr(a, "practice", None) else data.ROOT / "forecasts"
    if a.cmd == "update":
        print(*data.update(), "Numbers downloaded", sep="\n")
        return
    with record.keep(folder, folder / "records", data.DATA, config):
        trouble = data.update()
        for t in trouble:
            print("CHECK", t)
        if a.cmd == "weekly":
            code = weekly.run(config, now, folder, bool(a.practice))
            raise SystemExit(code or int(bool(trouble)))
        late = weekly.missing(monday)
        if late and not a.allow_old_data:
            raise SystemExit(f"The numbers for {' and '.join(late)} are not out yet. Try again later, or use --allow-old-data.")
        table, notes = build(config, monday)
        folder.mkdir(parents=True, exist_ok=True)
        table.to_csv(folder / file_name(config, monday), index=False, lineterminator="\n")
        for n in notes:
            print("CHECK", n)
        print("Wrote", file_name(config, monday))


if __name__ == "__main__":
    main()
