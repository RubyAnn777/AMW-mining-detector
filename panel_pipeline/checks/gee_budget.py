"""How much Earth Engine compute (EECU) the rest of the run still needs, step by step.

    python panel_pipeline/checks/gee_budget.py --run $RUN                      the estimate
    python panel_pipeline/checks/gee_budget.py --run $RUN --reading 201545082  add a reading first
    python panel_pipeline/checks/gee_budget.py --run $RUN --spike 0.10         another safety margin
    python panel_pipeline/checks/gee_budget.py --run $RUN --summary            only the summary (assumptions + accounts)
    python panel_pipeline/checks/gee_budget.py --run $RUN --csv budget.csv     also the accounts as a CSV

The notebook notebooks/earth_engine_budget.py shows the same numbers with sliders.

How it works, in five steps (each printed with where its numbers come from):

1. Readings. A reading is the console's EECU use this month ("aktuelle Nutzung", in
   EECU-seconds) next to the tiles saved at the same moment. `--reading <EECU-s>` takes the
   tiles from the run right now and appends both to <run>/logs/gee_readings.csv, so read
   the console and run the command at the same moment. The readings from before the file
   existed are in EARLIER_READINGS below.
2. Cost per tile. Between two readings, Earth Engine charged ΔE for Δm tile-months and Δq
   tile-quarters: ΔE = Δm x cost_month + Δq x cost_quarter. A window with only quarters
   gives cost_quarter; with cost_quarter known, a window with months gives cost_month.
   A tile-year was never scored: its cost is extrapolated from month and quarter by how
   the cost grows with the length of the period (cost ~ days ** b).
3. Tiles left. From the run's task folders (as status.py reads them): per frequency and
   priority, tiles planned minus tiles saved. A border tile is scored once per subregion,
   so it counts twice, as it costs twice. Yearly: not in the run's plan; every tile x the
   years in YEARS.
4. SAM2. AMW's SAM2 step downloads the period's picture again for every tile with a
   detection (core/inference_engine.py, bulk_mask_polygons -> get_tile_data). Counted from
   the analysis tables (<run>/analysis/<frequency>/period=<tag>/tiles.parquet) where a
   period is built, estimated from the average elsewhere; yearly from AMW's yearly files.
5. Total. Tiles x cost per tile, x (1 + spike) for Earth Engine trouble (failed requests
   that are charged and then asked again), in EECU-hours and in months of quota.

Nothing here writes into the run except the readings file.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))             # status.py
sys.path.insert(0, str(HERE.parent / "lib"))      # first: lib/priority.py, not the script priority.py

import priority as prio  # noqa: E402
import status as st  # noqa: E402
from config import load_config  # noqa: E402

FREQUENCIES = ("monthly", "quarterly", "yearly")
DAYS = {"monthly": 365.25 / 12, "quarterly": 365.25 / 4, "yearly": 365.25}
READINGS_FILE = Path("logs") / "gee_readings.csv"
COLUMNS = ["utc", "eecu_s", "monthly_1", "monthly_2", "quarterly_1", "quarterly_2", "note"]

# Readings taken before the readings file existed (run aca_full_2026-11-01). Tiles saved
# per frequency and priority; None = not written down then. No priority-2 tile was scored
# between 5 and 15 Dec, so None for priority 2 counts as "unchanged" (a difference of 0).
EARLIER_READINGS = [
    {"utc": "2026-12-05T19:12", "eecu_s": 0, "monthly_1": 1_002_856, "monthly_2": None,
     "quarterly_1": 1_026_784, "quarterly_2": None,
     "note": "restart after the downtime; EECU 0 assumed: nothing ran 1-5 Dec (Goethe was down)"},
    {"utc": "2026-12-07T09:02", "eecu_s": 79_200_000, "monthly_1": 1_002_856, "monthly_2": None,
     "quarterly_1": 1_897_546, "quarterly_2": None,
     "note": "console said 22% (of 360 M); only quarters scored since the restart"},
    {"utc": "2026-12-11T09:13", "eecu_s": 164_357_205, "monthly_1": 3_240_567, "monthly_2": None,
     "quarterly_1": 1_938_111, "quarterly_2": None,
     "note": "before the 2023 monthly jobs started; quarterly from status.py on 10 Dec (no quarter job since 7 Dec)"},
]


@dataclass
class Settings:
    """Everything the estimate assumes. Change any of them here, on the command line, or in the notebook."""
    quota_eecu_s: float = 360_000_000        # the project's monthly quota (Partner tier): 100,000 EECU-hours
    spike: float = 0.075                     # extra share for Earth Engine trouble: 0.05 to 0.10
    cost_quarter: float | None = None        # EECU-s per tile-quarter; None = from the readings
    cost_month: float | None = None          # EECU-s per tile-month; None = from the readings
    cost_year: float | None = None           # EECU-s per tile-year; None = extrapolated
    month_window: int | None = None          # which window measures cost_month (index); None = the last with months
    priority2_factor: float = 1.0            # cost of a priority-2 tile / a priority-1 tile (not measured yet)
    years: list[int] = field(default_factory=lambda: list(range(2018, 2026)))   # yearly composites to score
    yearly_priorities: tuple[int, ...] = (1, 2)
    sam2: bool = True                        # count the SAM2 downloads
    sam2_factor: float = 0.9                 # a SAM2 download / a scoring download (13 bands, no quality bands)
    sam2_rule: str = "raw_or_andes"          # which tiles count as detected: raw_or_andes, loose, stringent
    sam2_share_in_priority_1: float = 0.95   # share of detected tiles inside priority 1 (to scale priority-1-only periods)


# ------------------------------------------------------------------------- 1. readings

def tiles_saved_now(run: Path) -> dict[str, int]:
    """Tiles saved right now per frequency and priority: {'monthly_1': ..., 'quarterly_2': ...}."""
    rows = task_rows(run)
    out = {f"{f}_{p}": 0 for f in ("monthly", "quarterly") for p in (1, 2)}
    for r in rows:
        for p in (1, 2):
            out[f"{r['frequency']}_{p}"] += r["prio"][str(p)]["saved"]
    return out


def readings(run: Path) -> pd.DataFrame:
    """EARLIER_READINGS and the readings file, in time order."""
    rows = list(EARLIER_READINGS)
    path = run / READINGS_FILE
    if path.is_file():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                rows.append({k: (None if r[k] in ("", None) else (r[k] if k in ("utc", "note") else float(r[k])))
                             for k in COLUMNS})
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["utc"] = pd.to_datetime(df["utc"], utc=True)
    return df.sort_values("utc").reset_index(drop=True)


def add_reading(run: Path, eecu_s: float, note: str = "") -> dict:
    """Append a reading: the EECU-s you just read in the console, and the tiles saved now."""
    now = tiles_saved_now(run)
    row = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M"), "eecu_s": eecu_s, **now, "note": note}
    path = run / READINGS_FILE
    path.parent.mkdir(exist_ok=True)
    new = not path.is_file()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


# --------------------------------------------------------------------- 2. cost per tile

def windows(df: pd.DataFrame) -> pd.DataFrame:
    """Each pair of neighbouring readings: what was charged, and what was saved, in between."""
    out = []
    for a, b in zip(df.index[:-1], df.index[1:]):
        r0, r1 = df.loc[a], df.loc[b]
        d = {"from": r0["utc"], "to": r1["utc"], "hours": (r1["utc"] - r0["utc"]).total_seconds() / 3600,
             "eecu_s": r1["eecu_s"] - r0["eecu_s"]}
        for f in ("monthly", "quarterly"):
            for p in (1, 2):
                c = f"{f}_{p}"
                d[c] = 0 if pd.isna(r0[c]) or pd.isna(r1[c]) else r1[c] - r0[c]
            d[f] = d[f"{f}_1"] + d[f"{f}_2"]
        out.append(d)
    cols = ["from", "to", "hours", "eecu_s", *(f"{f}_{p}" for f in ("monthly", "quarterly") for p in (1, 2)),
            "monthly", "quarterly"]
    w = pd.DataFrame(out, columns=cols)
    for c in ("from", "to"):
        w[c] = pd.to_datetime(w[c], utc=True)
    return w


def per_tile_costs(w: pd.DataFrame, s: Settings) -> tuple[dict, pd.DataFrame]:
    """EECU-s per tile-month, -quarter, -year, and where each comes from.

    A window with quarters only: cost_quarter = ΔE / Δq (all such windows together).
    A window with months: cost_month = (ΔE - Δq x cost_quarter) / Δm.
    """
    w = w.copy()
    source = {}
    q_only = w[(w["monthly"] == 0) & (w["quarterly"] > 0)]
    if s.cost_quarter is not None:
        cq, source["quarterly"] = s.cost_quarter, "set by hand"
    elif len(q_only):
        cq = q_only["eecu_s"].sum() / q_only["quarterly"].sum()
        source["quarterly"] = (f"measured: {q_only['eecu_s'].sum():,.0f} EECU-s / {q_only['quarterly'].sum():,.0f} "
                               f"tile-quarters ({len(q_only)} window(s) with quarters only)")
    else:
        cq, source["quarterly"] = 91.0, "default (5-7 Dec 2026)"
    w["cost_quarter"] = w["eecu_s"] / w["quarterly"].where((w["monthly"] == 0) & (w["quarterly"] > 0))
    w["cost_month"] = (w["eecu_s"] - w["quarterly"] * cq) / w["monthly"].where(w["monthly"] > 0)

    with_months = w[w["monthly"] > 0]
    if s.cost_month is not None:
        cm, source["monthly"] = s.cost_month, "set by hand"
    elif len(with_months):
        i = s.month_window if s.month_window is not None else with_months.index[-1]
        cm = float(w.loc[i, "cost_month"])
        source["monthly"] = (f"measured in window {i} ({w.loc[i, 'from']:%d %b %H:%M} to {w.loc[i, 'to']:%d %b %H:%M}): "
                             f"({w.loc[i, 'eecu_s']:,.0f} - {w.loc[i, 'quarterly']:,.0f} x {cq:.1f}) EECU-s "
                             f"/ {w.loc[i, 'monthly']:,.0f} tile-months")
    else:
        cm, source["monthly"] = cq / 2.5, "guess, no month measured yet: quarter / 2.5"

    # cost ~ days ** b, b from month and quarter; a year is 4 quarters
    b = math.log(cq / cm) / math.log(DAYS["quarterly"] / DAYS["monthly"])
    if s.cost_year is not None:
        cy, source["yearly"] = s.cost_year, "set by hand"
    else:
        cy = cq * (DAYS["yearly"] / DAYS["quarterly"]) ** b
        source["yearly"] = (f"extrapolated, never measured: cost ~ days^b, b = ln({cq:.1f}/{cm:.1f}) / ln(3) "
                            f"= {b:.2f}; year = quarter x 4^b")
    return {"monthly": cm, "quarterly": cq, "yearly": cy, "b": b, "source": source}, w


# ----------------------------------------------------------------------- 3. tiles left

def task_rows(run: Path) -> list[dict]:
    """status.py's rows: every task with its tiles planned and saved per priority."""
    cfg = load_config(run / "run" / "config.yaml")
    planned = st.tiles_per_subregion(run)
    plist = prio.load(run)
    if plist is None:
        raise SystemExit("BUDGET ERROR: this run has no priority list (panel_pipeline/priority.py)")
    return st.tasks(cfg, run, [f for f in ("monthly", "quarterly") if f in cfg.periods], planned,
                    plist, st.tile_numbers(run))


def tiles_left(run: Path, s: Settings, rows: list[dict] | None = None) -> pd.DataFrame:
    """Per frequency and priority: periods, tiles planned, saved, still to score."""
    rows = rows if rows is not None else task_rows(run)
    out = []
    for f in ("monthly", "quarterly"):
        mine = [r for r in rows if r["frequency"] == f]
        for p in (1, 2):
            planned = sum(r["prio"][str(p)]["planned"] for r in mine)
            saved = sum(r["prio"][str(p)]["saved"] for r in mine)
            out.append({"frequency": f, "priority": p, "periods": len({r["period"].tag for r in mine}),
                        "planned": planned, "saved": saved, "left": planned - saved})
    plist = prio.load(run)
    numbers = st.tile_numbers(run)
    for p in (1, 2):
        per_year = sum(sum(plist.priority(n) == p for n in ns) for ns in numbers.values())
        n = per_year * len(s.years) if p in s.yearly_priorities else 0
        out.append({"frequency": "yearly", "priority": p, "periods": len(s.years) if p in s.yearly_priorities else 0,
                    "planned": n, "saved": 0, "left": n})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------- 4. SAM2

def detected(t: pd.DataFrame, rule: str) -> pd.Series:
    if rule == "raw_or_andes":
        return (t["raw"] > 0) | (t["andes"] > 0)
    return t[rule] > 0


def sam2_tiles(run: Path, s: Settings, rows: list[dict] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tiles with a detection, per period: counted where the analysis tables have the period,
    estimated elsewhere. Returns (per period, per frequency)."""
    rows = rows if rows is not None else task_rows(run)
    analysis = run / "analysis"
    per = []
    for f in ("monthly", "quarterly"):
        for tag in sorted({r["period"].tag for r in rows if r["frequency"] == f}):
            path = analysis / f / f"period={tag}" / "tiles.parquet"
            if path.is_file():
                t = pd.read_parquet(path, columns=["tile", "priority2", *(["raw", "andes"] if s.sam2_rule == "raw_or_andes" else [s.sam2_rule])])
                n = int(detected(t, s.sam2_rule).sum())
                full = int(t["priority2"].sum()) == 0          # no priority-2 chip left unscored
                per.append({"frequency": f, "period": tag, "counted": n, "basis": "whole basin" if full else "priority 1 only",
                            "tiles": n if full else n / s.sam2_share_in_priority_1})
            else:
                per.append({"frequency": f, "period": tag, "counted": None, "basis": "not built: average", "tiles": None})
    per = pd.DataFrame(per, columns=["frequency", "period", "counted", "basis", "tiles"])
    for f in ("monthly", "quarterly"):
        known = per[(per["frequency"] == f) & per["tiles"].notna()]["tiles"]
        fill = known.mean() if len(known) else float("nan")
        per.loc[(per["frequency"] == f) & per["tiles"].isna(), "tiles"] = fill

    amw = analysis / "static" / "amw.parquet"
    q_mean = per[per["frequency"] == "quarterly"]["tiles"].mean()
    for y in s.years:
        if amw.is_file():
            a = pd.read_parquet(amw, columns=["chip_id", "frequency", "year"])
            a = a[(a["frequency"] == "yearly") & (a["year"] == y)]
            if len(a):
                per.loc[len(per)] = {"frequency": "yearly", "period": str(y), "counted": a["chip_id"].floordiv(1000).nunique(),
                                     "basis": "AMW's yearly file", "tiles": a["chip_id"].floordiv(1000).nunique()}
                continue
        per.loc[len(per)] = {"frequency": "yearly", "period": str(y), "counted": None,
                             "basis": "no AMW file: a quarter's average", "tiles": q_mean}
    summary = (per.groupby("frequency", sort=False)
               .agg(periods=("period", "size"), counted=("counted", "count"), tiles=("tiles", "sum"))
               .reset_index())
    return per, summary


# --------------------------------------------------------------------------- 5. total

def estimate(run: Path, s: Settings) -> dict:
    """Every step's table, and the total."""
    rows = task_rows(run)
    r = readings(run)
    w = windows(r)
    cost, w = per_tile_costs(w, s)
    left = tiles_left(run, s, rows)
    lines = []
    for _, x in left.iterrows():
        c = cost[x["frequency"]] * (s.priority2_factor if x["priority"] == 2 else 1.0)
        lines.append({"what": f"score {x['frequency']}, priority {x['priority']}", "tiles": x["left"],
                      "eecu_s_per_tile": c, "eecu_h": x["left"] * c / 3600})
    per, sam = sam2_tiles(run, s, rows)
    if s.sam2:
        for _, x in sam.iterrows():
            c = cost[x["frequency"]] * s.sam2_factor
            lines.append({"what": f"SAM2 {x['frequency']} (all {x['periods']} periods)", "tiles": x["tiles"],
                          "eecu_s_per_tile": c, "eecu_h": x["tiles"] * c / 3600})
    lines = pd.DataFrame(lines)
    lines["with_spike_h"] = lines["eecu_h"] * (1 + s.spike)
    quota_h = s.quota_eecu_s / 3600
    lines["months_of_quota"] = lines["with_spike_h"] / quota_h
    total = {"eecu_h": lines["eecu_h"].sum(), "with_spike_h": lines["with_spike_h"].sum(),
             "months_of_quota": lines["with_spike_h"].sum() / quota_h,
             "at_5": lines["eecu_h"].sum() * 1.05 / quota_h, "at_10": lines["eecu_h"].sum() * 1.10 / quota_h,
             "used_this_month_s": float(r["eecu_s"].iloc[-1]) if len(r) else float("nan"),
             "reading_utc": r["utc"].iloc[-1] if len(r) else pd.NaT}
    return {"run": run, "readings": r, "windows": w, "cost": cost, "left": left, "sam2_periods": per, "sam2": sam,
            "lines": lines, "total": total, "settings": s}


def warnings(e: dict) -> list[str]:
    """Lines to read before trusting the total."""
    out = []
    if e["settings"].sam2:
        for _, x in e["sam2"].iterrows():
            if not x["counted"]:
                out.append(f"WARNING SAM2 {x['frequency']}: no period counted (no analysis tables, or no AMW "
                           f"yearly file), so its SAM2 downloads are 0 here; run cluster/summaries.sbatch first")
    if len(e["readings"]) < 2:
        out.append("WARNING fewer than two readings: the costs per tile are defaults, not measured")
    elif (hours := (pd.Timestamp.now(tz="UTC") - e["readings"]["utc"].iloc[-1]).total_seconds() / 3600) > 48:
        out.append(f"NOTE    the newest reading is {hours / 24:.0f} days old: add one with --reading <console EECU-s>")
    return out + ([""] if out else [])


# ------------------------------------------------------------------------ the summary

def assumptions(e: dict) -> pd.DataFrame:
    """Every number the summary rests on, with where it comes from."""
    s, c, t = e["settings"], e["cost"], e["total"]
    r = e["readings"]
    rows = [
        ("run", str(e.get("run", "")), ""),
        ("made", f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", "when this summary was printed"),
        ("newest reading", f"{t['reading_utc']:%Y-%m-%d %H:%M} UTC" if len(r) else "none",
         f"{len(r)} readings in all (step 1)"),
        ("used this month", f"{t['used_this_month_s']:,.0f} EECU-s = {t['used_this_month_s'] / s.quota_eecu_s:.1%}"
         if len(r) else "unknown", "Cloud console at the newest reading"),
        ("monthly quota", f"{s.quota_eecu_s:,.0f} EECU-s = {s.quota_eecu_s / 3600:,.0f} EECU-h", "project quota"),
        ("cost tile-month", f"{c['monthly']:.1f} EECU-s", c["source"]["monthly"]),
        ("cost tile-quarter", f"{c['quarterly']:.1f} EECU-s", c["source"]["quarterly"]),
        ("cost tile-year", f"{c['yearly']:.1f} EECU-s", c["source"]["yearly"]),
        ("priority 2 cost", f"priority 1 x {s.priority2_factor}", "not measured yet: no priority-2 tile scored since the restart"),
        ("spike", f"{s.spike:.1%}", "extra for Earth Engine trouble (failed requests charged, then repeated); range 5-10%"),
        ("yearly composites", f"{s.years[0]}-{s.years[-1]} ({len(s.years)} years), priorities "
         f"{', '.join(map(str, s.yearly_priorities))}", "not in the run's plan yet: every tile x every year"),
        ("SAM2", ("on" if s.sam2 else "left out") + f", detected = {s.sam2_rule}",
         "one more download per tile with a detection, per period"),
        ("SAM2 cost", f"scoring x {s.sam2_factor}", "13 bands, no quality bands"),
        ("SAM2 share in priority 1", f"{s.sam2_share_in_priority_1:.0%}", "scales periods scored for priority 1 only"),
        ("tiles", "border tiles count twice", "scored once per subregion, so charged twice"),
    ]
    return pd.DataFrame(rows, columns=["item", "value", "source"])


def accounts(e: dict) -> pd.DataFrame:
    """The total as accounts: every line, subtotal and total, all on what is left to do.

    Columns: section, line, kind (line / subtotal / total), tiles, eecu_s_per_tile,
    eecu_h, spike_h, total_h (= eecu_h + spike_h), months (total_h / quota).
    """
    s = e["settings"]
    quota_h = s.quota_eecu_s / 3600
    L = e["lines"]
    out = []

    def add(section, line, kind, tiles, eecu_h, per_tile=float("nan")):
        out.append({"section": section, "line": line, "kind": kind, "tiles": tiles, "eecu_s_per_tile": per_tile,
                    "eecu_h": eecu_h, "spike_h": eecu_h * s.spike, "total_h": eecu_h * (1 + s.spike),
                    "months": eecu_h * (1 + s.spike) / quota_h})

    def one(what):
        x = L[L["what"].str.startswith(what)]
        return float(x["tiles"].sum()), float(x["eecu_h"].sum()), (float(x["eecu_s_per_tile"].iloc[0]) if len(x) else 0.0)

    score = {}
    for f in FREQUENCIES:
        sec = f"A. Scoring still to do: {f}"
        for p in (1, 2):
            tiles, h, c = one(f"score {f}, priority {p}")
            score[f, p] = (tiles, h)
            add(sec, f"{f.capitalize()}, priority {p}", "line", tiles, h, c)
        add(sec, f"Subtotal {f}", "subtotal", score[f, 1][0] + score[f, 2][0], score[f, 1][1] + score[f, 2][1])
    sec = "A. Scoring still to do: by priority"
    for p in (1, 2):
        add(sec, f"Total priority {p} (monthly + quarterly + yearly)", "subtotal",
            sum(score[f, p][0] for f in FREQUENCIES), sum(score[f, p][1] for f in FREQUENCIES))
    a_tiles, a_h = sum(v[0] for v in score.values()), sum(v[1] for v in score.values())
    add(sec, "TOTAL SCORING (A)", "total", a_tiles, a_h)

    sec = "B. SAM2 downloads (tiles with a detection)"
    b_tiles = b_h = 0.0
    for f in FREQUENCIES:
        tiles, h, c = one(f"SAM2 {f}")
        b_tiles, b_h = b_tiles + tiles, b_h + h
        add(sec, f"SAM2 {f}", "line", tiles, h, c)
    add(sec, "TOTAL SAM2 (B)", "total", b_tiles, b_h)

    sec = "C. Grand total"
    add(sec, "Scoring (A)", "line", a_tiles, a_h)
    add(sec, "SAM2 (B)", "line", b_tiles, b_h)
    add(sec, "GRAND TOTAL (A + B)", "total", a_tiles + b_tiles, a_h + b_h)
    return pd.DataFrame(out)


def summary(e: dict) -> str:
    """Assumptions first, then the accounts with their subtotals, then the grand total at 5 / 10%."""
    s, t = e["settings"], e["total"]
    quota_h = s.quota_eecu_s / 3600
    a = assumptions(e)
    w = max(len(x) for x in a["item"])
    out = ["=" * 100, "EARTH ENGINE BUDGET: what the rest of the run still costs (everything here is still to do)",
           "=" * 100, "", "ASSUMPTIONS AND SETTINGS"]
    out += [f"  {x.item:<{w}}  {x.value}" + (f"   [{x.source}]" if x.source else "") for x in a.itertuples()]
    acc = accounts(e)
    head = (f"  {'':<52}{'tiles':>13}{'EECU-s/tile':>12}{'EECU-h':>11}{f'spike {s.spike:.1%}':>12}"
            f"{'total EECU-h':>14}{'months':>8}")
    for sec, rows in acc.groupby("section", sort=False):
        out += ["", sec.upper(), head, "  " + "-" * 120]
        prev = None
        for x in rows.itertuples():
            if x.kind != "line" and prev is not None and (prev == "line" or x.kind == "total"):
                out.append("  " + " " * 52 + "-" * 68)
            prev = x.kind
            name = ("  " if x.kind == "line" else "") + x.line
            per = f"{x.eecu_s_per_tile:12.1f}" if x.eecu_s_per_tile == x.eecu_s_per_tile else " " * 12
            out.append(f"  {name:<52}{x.tiles:>13,.0f}{per}{x.eecu_h:>11,.0f}{x.spike_h:>12,.0f}"
                       f"{x.total_h:>14,.0f}{x.months:>8.2f}")
            if x.kind == "total":
                out.append("  " + " " * 52 + "=" * 68)
    g = acc.iloc[-1]["eecu_h"]
    p1 = acc[acc["line"].str.startswith("Total priority 1")]["eecu_h"].iloc[0]
    sam = acc[acc["line"] == "TOTAL SAM2 (B)"]["eecu_h"].iloc[0]
    left_now = (s.quota_eecu_s - t["used_this_month_s"]) / 3600 if len(e["readings"]) else float("nan")
    out += ["", "D. SENSITIVITY (grand total, months of quota)",
            f"  spike  0%: {g:>10,.0f} EECU-h = {g / quota_h:5.2f} months",
            f"  spike  5%: {g * 1.05:>10,.0f} EECU-h = {g * 1.05 / quota_h:5.2f} months",
            f"  spike {s.spike:.1%}: {g * (1 + s.spike):>8,.0f} EECU-h = {g * (1 + s.spike) / quota_h:5.2f} months   <- used above",
            f"  spike 10%: {g * 1.10:>10,.0f} EECU-h = {g * 1.10 / quota_h:5.2f} months",
            f"  priority 1 + SAM2 only (spike {s.spike:.1%}): {(p1 + sam) * (1 + s.spike):,.0f} EECU-h = "
            f"{(p1 + sam) * (1 + s.spike) / quota_h:.2f} months",
            f"  left in this month's quota at the newest reading: {left_now:,.0f} EECU-h", "",
            *warnings(e)]
    return "\n".join(out).rstrip() + "\n"


def report(e: dict) -> str:
    """The estimate as text, step by step."""
    s, c, t = e["settings"], e["cost"], e["total"]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    fmt = lambda df: df.to_string(index=False, float_format=lambda v: f"{v:,.1f}")
    r = e["readings"].copy()
    r["utc"] = r["utc"].dt.strftime("%Y-%m-%d %H:%M")
    w = e["windows"][["from", "to", "hours", "eecu_s", "monthly", "quarterly", "cost_month", "cost_quarter"]].copy()
    w["from"], w["to"] = w["from"].dt.strftime("%d %b %H:%M"), w["to"].dt.strftime("%d %b %H:%M")
    quota_h = s.quota_eecu_s / 3600
    out = [
        summary(e), "=" * 100, "DETAILS: where every number comes from", "=" * 100, "",
        "STEP 1  readings (console EECU-s this month, tiles saved at that moment)",
        fmt(r), "",
        "STEP 2  windows between readings, and the cost per tile each implies",
        fmt(w), "",
        f"        tile-month   {c['monthly']:6.1f} EECU-s   {c['source']['monthly']}",
        f"        tile-quarter {c['quarterly']:6.1f} EECU-s   {c['source']['quarterly']}",
        f"        tile-year    {c['yearly']:6.1f} EECU-s   {c['source']['yearly']}",
        f"        priority 2 = priority 1 x {s.priority2_factor} (not measured yet)", "",
        "STEP 3  tiles still to score (from the task folders; yearly: every tile x the years "
        f"{s.years[0]}-{s.years[-1]})",
        fmt(e["left"]), "",
        f"STEP 4  SAM2 downloads: tiles with a detection ({s.sam2_rule}), every period; priority-1-only periods "
        f"/ {s.sam2_share_in_priority_1}; cost = scoring x {s.sam2_factor}" + ("" if s.sam2 else "   (left out)"),
        fmt(e["sam2"]), "",
        f"STEP 5  EECU-hours (spike {s.spike:.1%} on top; quota {quota_h:,.0f} EECU-hours a month)",
        fmt(e["lines"]), "",
        f"TOTAL   {t['eecu_h']:,.0f} EECU-hours, {t['with_spike_h']:,.0f} with the spike = "
        f"{t['months_of_quota']:.1f} months of quota (spike 5%: {t['at_5']:.1f}, 10%: {t['at_10']:.1f})",
        f"        this month so far: {t['used_this_month_s'] / s.quota_eecu_s:.1%} used "
        f"(reading {t['reading_utc']:%d %b %H:%M} UTC), {s.quota_eecu_s - t['used_this_month_s']:,.0f} EECU-s left",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Earth Engine compute still needed for the run, step by step.")
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--reading", type=float, help="EECU-s the console shows right now: stored with the tiles saved now")
    ap.add_argument("--note", default="", help="a note for the reading")
    ap.add_argument("--spike", type=float, default=Settings.spike, help="extra share for Earth Engine trouble (0.05-0.10)")
    ap.add_argument("--years", default="2018-2025", help="yearly composites to score, e.g. 2018-2025")
    ap.add_argument("--no-sam2", action="store_true", help="leave the SAM2 downloads out")
    ap.add_argument("--cost-month", type=float, help="EECU-s per tile-month instead of the measured one")
    ap.add_argument("--cost-quarter", type=float)
    ap.add_argument("--cost-year", type=float)
    ap.add_argument("--priority2-factor", type=float, default=1.0)
    ap.add_argument("--summary", action="store_true", help="only the assumptions and the accounts, not the steps")
    ap.add_argument("--csv", type=Path, help="also write the accounts (every line and subtotal) to this CSV")
    a = ap.parse_args(argv)
    run = a.run.expanduser().resolve()
    if a.reading is not None:
        row = add_reading(run, a.reading, a.note)
        print(f"reading stored in {run / READINGS_FILE}: {json.dumps(row)}\n")
    y0, y1 = (int(v) for v in a.years.split("-"))
    s = Settings(spike=a.spike, years=list(range(y0, y1 + 1)), sam2=not a.no_sam2, cost_month=a.cost_month,
                 cost_quarter=a.cost_quarter, cost_year=a.cost_year, priority2_factor=a.priority2_factor)
    e = estimate(run, s)
    print(summary(e) if a.summary else report(e))
    if a.csv:
        accounts(e).to_csv(a.csv, index=False)
        print(f"accounts written to {a.csv}")


if __name__ == "__main__":
    main()
