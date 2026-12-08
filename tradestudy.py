"""
Multi-Scenario Trade Study Runner
Sweeps across altitudes, solar levels, panel angles, cant angles, and hysteresis rod volumes,
saving individual run workbooks AND one master comparison workbook (Trade_Study_Comparison.xlsx).

Usage:
  python run_trade_study.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
from itertools import product
import numpy as np
import openpyxl
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.styles import Font, PatternFill

from run_framework import run_framework


def run_trade_study(
    sat_name: str = "DefaultSat",
    sim_name: str = "DefaultSimulator",
    altitudes_km: list[float] = [360.0, 400.0, 450.0, 500.0],
    inclinations_deg: list[float] = [40],
    solar_levels: list[str] = ["low"],
    panel_angles_deg: list[float | None] = [None],   # None = use YAML panel angles
    cant_angles_deg: list[float | None] = [None],    # None = use YAML cant angles
    orbits: float | None = 8.0,
    dt: float | None = None,                         # None = use YAML timestep
    n_mc: int = 60,
    n_shells: int = 12,
    tau_hyst: float | None = None,
    workers: int | None = None,
):
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    combos = list(product(altitudes_km, inclinations_deg, solar_levels, panel_angles_deg, cant_angles_deg))
    print(f"=== STARTING TRADE STUDY: {len(combos)} SCENARIOS ===")

    summary_rows = []
    summary_headers = None
    envelope_series = []

    for idx, (alt, inc, solar, p_ang, cant) in enumerate(combos, start=1):
        print(f"\n[{idx}/{len(combos)}] Alt={alt} km | Inc={inc}° | Solar={solar} | Panel={p_ang or 'YAML'} | Cant={cant or 'YAML'}")
        args = argparse.Namespace(
            sat=sat_name,
            sim=sim_name,
            panel_angle=p_ang,
            cant=cant,
            alt=alt,
            inc=inc,
            solar=solar,
            orbits=orbits,
            dt=dt,
            tau_hyst=tau_hyst,
            n_mc=n_mc,
            n_shells=n_shells,
            max_rate=None,
            workers=workers,
        )
        run_framework(args)

        # Load the newly generated workbook to extract its Summary & Tumble_Envelope
        newest_xlsx = max(out_dir.glob(f"{sat_name}_*.xlsx"), key=lambda p: p.stat().st_mtime)
        wb_in = openpyxl.load_workbook(newest_xlsx, data_only=True)

        ws_sum = wb_in["Summary"]
        metrics = [row[0] for row in ws_sum.iter_rows(min_row=2, values_only=True) if row[0] is not None]
        values = [row[1] for row in ws_sum.iter_rows(min_row=2, values_only=True) if row[0] is not None]
        if summary_headers is None:
            summary_headers = ["Scenario #", "Workbook"] + metrics
        summary_rows.append([idx, newest_xlsx.name] + values)

        ws_env = wb_in["Tumble_Envelope"]
        env_data = list(ws_env.iter_rows(min_row=2, values_only=True))
        label = f"{int(alt)}km_{solar}_p{int(p_ang) if p_ang is not None else 'YAML'}"
        envelope_series.append((label, env_data))

    # Build one master comparison Excel workbook
    master_path = out_dir / f"{sat_name}_Trade_Study_Comparison.xlsx"
    wb_out = openpyxl.Workbook()
    h_fill = PatternFill("solid", fgColor="1E3A5F")
    h_font = Font(color="FFFFFF", bold=True)

    # Tab 1: Master Summary Table (1 row per scenario)
    ws_master = wb_out.active
    ws_master.title = "Comparison_Summary"
    ws_master.append(summary_headers)
    for cell in ws_master[1]:
        cell.fill = h_fill
        cell.font = h_font
    for r in summary_rows:
        ws_master.append(r)

    # Tab 2: Combined Trapped (<165 deg) Capture Curves across all scenarios
    ws_trap = wb_out.create_sheet("Trapped_Curves")
    ws_trap.append(["Scenario", "Initial Rate ||w0|| (deg/s)", "Trapped Tail <165 deg (%)", "Settled <45 deg (%)"])
    for cell in ws_trap[1]:
        cell.fill = h_fill
        cell.font = h_font

    chart = ScatterChart()
    chart.title = "Capture Probability Comparison Across Scenarios"
    chart.style = 13
    chart.scatterStyle = "lineMarker"
    chart.x_axis.title = "Initial Tumble Rate ||w0|| (deg/s)"
    chart.y_axis.title = "Trapped Probability (%)"
    chart.y_axis.scaling.min = 0
    chart.y_axis.scaling.max = 105

    cur_row = 2
    for label, env_data in envelope_series:
        start_row = cur_row
        for r in env_data:
            ws_trap.append([label, r[0], r[1], r[2]])
            cur_row += 1
        end_row = cur_row - 1
        if end_row >= start_row:
            x_ref = Reference(ws_trap, min_col=2, min_row=start_row, max_row=end_row)
            y_ref = Reference(ws_trap, min_col=3, min_row=start_row, max_row=end_row)
            chart.series.append(Series(y_ref, x_ref, title=label))

    ws_trap.add_chart(chart, "F2")
    wb_out.save(master_path)
    print(f"\nSaved master trade-study comparison workbook to: {master_path.resolve()}")


if __name__ == "__main__":
    # Customize any lists below to combine different altitudes, panel angles, cants, or solar levels:
    run_trade_study(
        sat_name="DefaultSat",
        sim_name="DefaultSimulator",
        altitudes_km=[360.0, 400.0, 450.0, 500.0],
        inclinations_deg=[51.6],
        solar_levels=["low"],
        panel_angles_deg=[None],   # e.g. [20.0, 30.0, 45.0] to sweep panel flare angles
        cant_angles_deg=[None],    # e.g. [0.0, 5.0] to compare pinwheel cant
        orbits=8.0,
        n_mc=60,
        n_shells=12,
        tau_hyst=None,             # None = use YAML Flatley rods; 0.0 = pure drag
    )