import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Earth Engine budget")


@app.cell(hide_code=True)
def _():
    import os
    import sys
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import pandas as pd

    REPO = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(REPO / "panel_pipeline" / "checks"))
    sys.path.insert(0, str(REPO / "panel_pipeline" / "lib"))
    import gee_budget as gb
    import notebook_kit as kit

    kit.altair_theme()
    return Path, alt, gb, mo, os, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # How much Earth Engine compute is still needed?

    Everything still to score (monthly, quarterly, and yearly composites that we have not
    started yet), plus the second download that AMW's SAM2 step needs for every tile with a
    detection. In EECU-hours and in months of the project's quota (100,000 EECU-hours a month).

    The numbers come from `panel_pipeline/checks/gee_budget.py`, which prints the same steps
    on Goethe: `python panel_pipeline/checks/gee_budget.py --run $RUN`. To add a reading, read
    the console's *aktuelle Nutzung* and at the same moment run
    `python panel_pipeline/checks/gee_budget.py --run $RUN --reading <that number>`.
    """)
    return


@app.cell(hide_code=True)
def _(Path, mo, os):
    RUN = Path(mo.cli_args().get("run") or os.environ.get("RUN") or ".").expanduser()
    mo.stop(not (RUN / "run" / "config.yaml").is_file(), mo.callout(mo.md(
        f"`{RUN}` is not a run folder. Start the notebook with `--run <run folder>`."), kind="warn"))
    return (RUN,)


@app.cell(hide_code=True)
def _(mo):
    spike = mo.ui.slider(0.0, 0.2, step=0.005, value=0.075, label="Earth Engine trouble (spike)", show_value=True)
    first_year = mo.ui.number(2015, 2026, value=2018, label="Yearly composites from")
    last_year = mo.ui.number(2015, 2026, value=2025, label="to")
    sam2 = mo.ui.checkbox(value=True, label="Count the SAM2 downloads")
    sam2_rule = mo.ui.dropdown({"raw or Andes (> 0.4, Andes > 0.2)": "raw_or_andes", "loose": "loose",
                                "stringent": "stringent"}, value="raw or Andes (> 0.4, Andes > 0.2)",
                               label="SAM2 for tiles detected by")
    sam2_factor = mo.ui.number(0.5, 1.5, step=0.05, value=0.9, label="SAM2 download / scoring download")
    share = mo.ui.number(0.5, 1.0, step=0.01, value=0.95, label="Share of detected tiles in priority 1")
    p2 = mo.ui.number(0.5, 2.0, step=0.05, value=1.0, label="Priority-2 tile / priority-1 tile")
    cost_month = mo.ui.number(0, 500, step=0.5, value=0, label="Tile-month (0 = measured)")
    cost_quarter = mo.ui.number(0, 500, step=0.5, value=0, label="Tile-quarter (0 = measured)")
    cost_year = mo.ui.number(0, 2000, step=1, value=0, label="Tile-year (0 = extrapolated)")
    mo.vstack([
        mo.md("### Settings"),
        mo.hstack([spike, first_year, last_year], justify="start", gap=2),
        mo.hstack([sam2, sam2_rule, sam2_factor, share], justify="start", gap=2),
        mo.hstack([p2, cost_month, cost_quarter, cost_year], justify="start", gap=2),
        mo.md("<small>EECU-seconds per tile. A spike of 5-10% covers requests Earth Engine charges and then "
              "refuses, which are asked again; the measured costs already hold the normal share of that.</small>"),
    ])
    return cost_month, cost_quarter, cost_year, first_year, last_year, p2, sam2, sam2_factor, sam2_rule, share, spike


@app.cell(hide_code=True)
def _(RUN, cost_month, cost_quarter, cost_year, first_year, gb, last_year, mo, p2, sam2, sam2_factor, sam2_rule, share, spike):
    settings = gb.Settings(
        spike=spike.value, years=list(range(int(first_year.value), int(last_year.value) + 1)),
        sam2=sam2.value, sam2_rule=sam2_rule.value, sam2_factor=sam2_factor.value,
        sam2_share_in_priority_1=share.value, priority2_factor=p2.value,
        cost_month=cost_month.value or None, cost_quarter=cost_quarter.value or None,
        cost_year=cost_year.value or None)
    with mo.status.spinner("Reading the run's task folders..."):
        est = gb.estimate(RUN, settings)
    return (est,)


@app.cell(hide_code=True)
def _(est, gb, mo):
    _t, _s = est["total"], est["settings"]
    _w = gb.warnings(est)
    mo.vstack([
        mo.md(f"""
    ## The answer

    **{_t['with_spike_h']:,.0f} EECU-hours = {_t['months_of_quota']:.1f} months of quota**, with a spike of
    {_s.spike:.1%} ({_t['eecu_h']:,.0f} EECU-hours without it). With 5%: {_t['at_5']:.1f} months; with 10%:
    {_t['at_10']:.1f} months.

    """),
        mo.md(f"This month so far: {_t['used_this_month_s'] / _s.quota_eecu_s:.1%} used at the newest reading "
              f"({_t['reading_utc']:%d %b %H:%M} UTC), "
              f"{(_s.quota_eecu_s - _t['used_this_month_s']) / 3600:,.0f} EECU-hours left.")
        if len(est["readings"]) else mo.md(""),
        *[mo.callout(mo.md(x), kind="warn") for x in _w if x],
    ])
    return


@app.cell(hide_code=True)
def _(est, gb, mo):
    _acc = gb.accounts(est).rename(columns={
        "line": "line", "kind": "kind", "tiles": "tiles", "eecu_s_per_tile": "EECU-s per tile",
        "eecu_h": "EECU-hours", "spike_h": "spike", "total_h": "total EECU-hours", "months": "months of quota"})
    mo.vstack([
        mo.md("## Accounts\n\nEverything still to do: scoring per frequency and priority with subtotals, "
              "SAM2 separately, then the grand total. The same table as `gee_budget.py --summary` "
              "(`--csv` writes it to a file)."),
        mo.accordion({"Assumptions and settings": mo.ui.table(gb.assumptions(est), selection=None,
                                                              show_column_summaries=False)}),
        mo.ui.table(_acc.round(2), selection=None, show_column_summaries=False, page_size=30),
    ])
    return


@app.cell(hide_code=True)
def _(alt, est, mo):
    _d = est["lines"].copy()
    _d["kind"] = _d["what"].str.split().str[0].map({"score": "scoring", "SAM2": "SAM2"})
    _chart = (alt.Chart(_d).mark_bar()
              .encode(y=alt.Y("what:N", sort=None, title=None),
                      x=alt.X("with_spike_h:Q", title="EECU-hours, with the spike"),
                      color=alt.Color("kind:N", title=None),
                      tooltip=["what", alt.Tooltip("tiles:Q", format=",.0f"),
                               alt.Tooltip("eecu_s_per_tile:Q", format=".1f"),
                               alt.Tooltip("with_spike_h:Q", format=",.0f"),
                               alt.Tooltip("months_of_quota:Q", format=".2f")])
              .properties(height=260))
    _t = _d.drop(columns="kind").rename(columns={
        "tiles": "tiles", "eecu_s_per_tile": "EECU-s per tile", "eecu_h": "EECU-hours",
        "with_spike_h": "with spike", "months_of_quota": "months of quota"})
    mo.vstack([mo.md("## Step 5: where it goes"), _chart,
               mo.ui.table(_t.round(2), selection=None, show_column_summaries=False)])
    return


@app.cell(hide_code=True)
def _(est, mo, pd):
    _r = est["readings"].copy()
    _r["utc"] = _r["utc"].dt.strftime("%d %b %Y %H:%M")
    _w = est["windows"][["from", "to", "hours", "eecu_s", "monthly", "quarterly", "cost_month", "cost_quarter"]].copy()
    _w["from"], _w["to"] = _w["from"].dt.strftime("%d %b %H:%M"), _w["to"].dt.strftime("%d %b %H:%M")
    _c = est["cost"]
    _costs = pd.DataFrame([{"tile of a": f, "EECU-s": round(_c[f], 1), "from": _c["source"][f]}
                           for f in ("monthly", "quarterly", "yearly")])
    mo.vstack([
        mo.md("""
    ## Step 1: readings

    The console's EECU use this month, next to the tiles saved at the same moment. The first
    three were written down by hand; later ones come from `--reading`.
    """),
        mo.ui.table(_r, selection=None, show_column_summaries=False),
        mo.md("""
    ## Step 2: cost per tile

    Between two readings, Earth Engine charged ΔE for Δm tile-months and Δq tile-quarters:
    **ΔE = Δm × month + Δq × quarter**. A window with quarters only gives the quarter; with
    that, the newest window with months gives the month. A tile-year was never scored: its
    cost grows with the period's length the way month to quarter did (cost ∝ days^b).
    """),
        mo.ui.table(_w.round(1), selection=None, show_column_summaries=False),
        mo.ui.table(_costs, selection=None, show_column_summaries=False),
    ])
    return


@app.cell(hide_code=True)
def _(est, mo):
    mo.vstack([
        mo.md(f"""
    ## Step 3: tiles still to score

    From every task folder of the run (the same counts as `status.py`). A tile on a subregion
    border is scored once per subregion, so it counts twice here, as it costs twice. Yearly is
    not in the run's plan yet: every tile × {len(est['settings'].years)} years.
    """),
        mo.ui.table(est["left"], selection=None, show_column_summaries=False),
    ])
    return


@app.cell(hide_code=True)
def _(est, mo):
    _s = est["settings"]
    mo.vstack([
        mo.md(f"""
    ## Step 4: SAM2 downloads

    AMW's SAM2 step downloads the period's picture again for every tile with a detection
    (`core/inference_engine.py`, `bulk_mask_polygons`). Counted from the analysis tables where a
    period is built; a period scored for priority 1 only is divided by {_s.sam2_share_in_priority_1}
    (the share of detected tiles inside priority 1); periods not built yet get the average of
    their frequency; a year is counted from AMW's yearly file. Every period counts, done or not:
    SAM2 has not run on any of them. Cost: a scoring download × {_s.sam2_factor}.
    """),
        mo.ui.table(est["sam2"], selection=None, show_column_summaries=False),
        mo.accordion({"Every period": mo.ui.table(est["sam2_periods"].round(1), selection=None,
                                                 show_column_summaries=False)}),
    ])
    return


if __name__ == "__main__":
    app.run()
