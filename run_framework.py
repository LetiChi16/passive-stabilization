"""
Unified Passive Drag Stabilization Framework (Parallel + Embedded Charts)
Exports ALL results and charts into a single multi-sheet Excel workbook (.xlsx).

Examples:
  python run_framework.py                                  # uses all values from YAML configs
  python run_framework.py --sat DefaultSat --sim DefaultSimulator
  python run_framework.py --alt 360 --orbits 10 --tau-hyst 0  # optional CLI overrides
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.styles import Font, PatternFill

from aero_table import AeroTable, build_aero_table
from dynamics_helper_functions import CTM_to_quat, GM, RE, eul_to_quat, quat_to_CTM
from simulation import PassiveStabilization

_WORKER_SIM = None
_WORKER_CFG = None


def build_lvlh_frame(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return R_lvlh (3x3) with columns [x_along_track, y_cross_track, z_zenith] in ECI."""
    pos = r / np.linalg.norm(r)
    vel = v / np.linalg.norm(v)
    x = np.cross(np.cross(pos, vel), pos)
    x /= np.linalg.norm(x)
    y = np.cross(pos, vel)
    y /= np.linalg.norm(y)
    return np.vstack([x, y, pos]).T


def _extract_orbit_from_sim(sim: PassiveStabilization) -> tuple[float, float]:
    """Derive altitude (km) and inclination (deg) from YAML initial ECI state."""
    r_vec = sim.ECI_position
    v_vec = sim.ECI_velocity
    r_mag = float(np.linalg.norm(r_vec))
    alt_km = (r_mag - RE) / 1e3
    h_vec = np.cross(r_vec, v_vec)
    inc_deg = float(np.rad2deg(np.arccos(np.clip(h_vec[2] / np.linalg.norm(h_vec), -1.0, 1.0))))
    return alt_km, inc_deg


def apply_geometry_overrides(sim: PassiveStabilization, panel_deg, cant_deg):
    """Apply optional CLI panel flare/cant overrides without breaking asymmetric YAML geometries."""
    changed = False
    if cant_deg is not None:
        sim.sat.panel_cant_angles[:] = float(cant_deg)
        changed = True
    if panel_deg is not None:
        sim.set_panel_angles(np.full(4, float(panel_deg)))
    elif changed:
        sim.set_panel_angles(np.rad2deg(sim.sat.panel_angles))


def configure_orbit(sim: PassiveStabilization, alt_km, inc_deg, solar, duration_s: float):
    """Keep YAML orbit and atmosphere settings unless explicitly overridden via CLI."""
    yaml_alt, yaml_inc = _extract_orbit_from_sim(sim)
    use_alt = yaml_alt if alt_km is None else float(alt_km)
    use_inc = yaml_inc if inc_deg is None else float(inc_deg)

    if alt_km is not None or inc_deg is not None:
        r_mag = RE + use_alt * 1e3
        v_mag = np.sqrt(GM / r_mag)
        inc = np.deg2rad(use_inc)
        sim.ECI_position = np.array([r_mag, 0.0, 0.0], dtype=float)
        sim.ECI_velocity = np.array([0.0, v_mag * np.cos(inc), v_mag * np.sin(inc)], dtype=float)
        sim.alt_ref = use_alt * 1e3
        sim.atm_model.alt_ref_m = sim.alt_ref

    if solar is not None:
        sim.atm_model.set_solar_activity(solar)

    if sim.atm_model.mode == "nrlmsise00":
        sim.atm_model.precompute_circular_orbit(use_alt, use_inc, duration_s)
    sim.update_atmosphere()
    sim.update_flow()


def configure_damping(sim: PassiveStabilization, tau_hyst):
    """If tau_hyst is None, keep YAML hysteresis settings (e.g. flatley). Otherwise override."""
    if sim.hyst_bank is not None:
        sim.hyst_bank.B_rods[:] = 0.0
    if tau_hyst is None:
        return
    sim.tau_hyst_max = float(tau_hyst)
    sim.hyst_model = "tanh"  # 0.0 = pure drag, >0 = memoryless tanh damper


def table_filename(sat_name: str, panel_deg, cant_deg) -> Path:
    table_dir = Path("tables")
    table_dir.mkdir(exist_ok=True)
    ang_tag = f"{int(round(panel_deg))}deg" if panel_deg is not None else "yaml"
    cant_tag = f"_cant{cant_deg:.1f}" if (cant_deg is not None and abs(cant_deg) > 1e-6) else ""
    return table_dir / f"{sat_name}_{ang_tag}{cant_tag}.npz"


def get_or_build_table(sim: PassiveStabilization, sat_name: str, panel_deg, cant_deg) -> tuple[AeroTable, Path]:
    path = table_filename(sat_name, panel_deg, cant_deg)
    if path.exists():
        tbl = AeroTable.load(str(path))
        if tbl.check_compatible(sim):
            return tbl, path
    print(f"Building AeroTable: {path.name}...")
    tbl = build_aero_table(sim, n_particles=20000, n_particles_fine=80000, n_particles_damp=150000)
    tbl.save(str(path))
    return tbl, path


def _init_worker(sim_name: str, sat_name: str, panel_deg, cant_deg, table_path: str,
                 alt_km, inc_deg, solar, duration_s: float, dt_override, tau_hyst):
    global _WORKER_SIM, _WORKER_CFG
    sim = PassiveStabilization(sim_name)
    sim.create_cubesat(sat_name)
    apply_geometry_overrides(sim, panel_deg, cant_deg)
    configure_orbit(sim, alt_km, inc_deg, solar, duration_s)
    sim.aero_table = AeroTable.load(table_path)
    if dt_override is not None:
        sim.dt = float(dt_override)
    sim.simulation_duration = duration_s
    configure_damping(sim, tau_hyst)
    _WORKER_SIM = sim
    _WORKER_CFG = (sim.ECI_position.copy(), sim.ECI_velocity.copy())


def _run_single_trial(task):
    """Execute one 6-DOF Monte Carlo tumble trial relative to orbital frame rotation."""
    shell_idx, trial_idx, w_deg, q0, axis = task
    sim = _WORKER_SIM
    r0_eci, v0_eci = _WORKER_CFG

    sim.step = 0
    sim.ECI_position = r0_eci.copy()
    sim.ECI_velocity = v0_eci.copy()
    if sim.hyst_bank is not None:
        sim.hyst_bank.B_rods[:] = 0.0
    sim._set_attitude(q0)

    h = np.cross(sim.ECI_position, sim.ECI_velocity)
    n_orb = np.linalg.norm(h) / np.linalg.norm(sim.ECI_position) ** 2
    w_orb_eci = n_orb * h / np.linalg.norm(h)
    R_b2i = quat_to_CTM(q0)
    sim.omega_ib_b = R_b2i.T @ w_orb_eci + np.deg2rad(w_deg) * axis
    sim.update_flow()

    v_in0 = -sim.v_particle_body_frame
    aoa0_deg = float(np.rad2deg(np.arccos(np.clip(v_in0[0] / np.linalg.norm(v_in0), -1.0, 1.0))))
    w_roll0_deg_s = float(abs(w_deg * axis[0]))
    w_trans0_deg_s = float(w_deg * np.hypot(axis[1], axis[2]))

    state, _ = sim.run_simulation()
    v_in = -state[:, 14:17]
    v_norm = np.linalg.norm(v_in, axis=1)
    aoa = np.rad2deg(np.arccos(np.clip(v_in[:, 0] / v_norm, -1.0, 1.0)))
    alpha = np.arctan2(v_in[:, 2], v_in[:, 0])

    # Evaluate capture on the final third of the simulation (avoids penalizing AoA0 > 165 deg)
    tail_idx = int(0.67 * len(aoa))
    tail_aoa = aoa[tail_idx:]
    tail_alpha_span = float(np.rad2deg(np.ptp(np.unwrap(alpha[tail_idx:]))))

    peak_aoa = float(np.max(aoa))
    tail_max_aoa = float(np.max(tail_aoa))
    trapped = int(tail_max_aoa < 165.0 and tail_alpha_span < 300.0)
    settled = int(trapped and tail_max_aoa < 45.0)

    return (shell_idx, trial_idx, float(w_deg), w_trans0_deg_s, w_roll0_deg_s,
            aoa0_deg, peak_aoa, tail_max_aoa, trapped, settled)


def _interpolate_threshold(rates: np.ndarray, probs: np.ndarray, target_pct: float) -> float:
    if np.all(probs >= target_pct):
        return float(rates[-1])
    if np.all(probs < target_pct):
        return 0.0
    for idx in range(len(rates) - 1):
        p0, p1 = probs[idx], probs[idx + 1]
        if p0 >= target_pct >= p1 and p0 != p1:
            frac = (p0 - target_pct) / (p0 - p1)
            return float(rates[idx] + frac * (rates[idx + 1] - rates[idx]))
    return float(rates[np.argmin(np.abs(probs - target_pct))])


def run_nominal_pointing(sim: PassiveStabilization, r0_eci: np.ndarray, v0_eci: np.ndarray,
                         duration_s: float, dt_override, tau_hyst, init_pitch_deg: float = 35.0):
    sim.step = 0
    if dt_override is not None:
        sim.dt = float(dt_override)
    sim.simulation_duration = duration_s
    configure_damping(sim, tau_hyst)
    sim.ECI_position = r0_eci.copy()
    sim.ECI_velocity = v0_eci.copy()

    R_lvlh = build_lvlh_frame(sim.ECI_position, sim.ECI_velocity)
    R_body = R_lvlh @ quat_to_CTM(eul_to_quat(np.deg2rad([0.0, init_pitch_deg, 0.0])))
    sim._set_attitude(CTM_to_quat(R_body))

    h = np.cross(sim.ECI_position, sim.ECI_velocity)
    n_orb = np.linalg.norm(h) / np.linalg.norm(sim.ECI_position) ** 2
    sim.omega_ib_b = R_body.T @ (n_orb * h / np.linalg.norm(h))
    sim.update_flow()

    state, _ = sim.run_simulation()
    t_min = state[:, 0] / 60.0
    v_in = -state[:, 14:17]
    total_aoa = np.rad2deg(np.arccos(np.clip(v_in[:, 0] / np.linalg.norm(v_in, axis=1), -1.0, 1.0)))
    alpha_deg = np.rad2deg(np.arctan2(v_in[:, 2], v_in[:, 0]))
    beta_deg = np.rad2deg(np.arctan2(v_in[:, 1], np.hypot(v_in[:, 0], v_in[:, 2])))
    w_mag_deg_s = np.rad2deg(np.linalg.norm(state[:, 5:8], axis=1))

    tail = total_aoa[int(0.67 * len(total_aoa)):]
    rms_err = float(np.sqrt(np.mean(tail ** 2)))
    max_err = float(np.max(tail))
    return t_min, total_aoa, alpha_deg, beta_deg, w_mag_deg_s, rms_err, max_err


def run_framework(args):
    sim = PassiveStabilization(args.sim)
    sim.create_cubesat(args.sat)
    apply_geometry_overrides(sim, args.panel_angle, args.cant)
    if args.dt is not None:
        sim.dt = float(args.dt)

    yaml_alt, yaml_inc = _extract_orbit_from_sim(sim)
    eff_alt = yaml_alt if args.alt is None else float(args.alt)
    eff_inc = yaml_inc if args.inc is None else float(args.inc)
    r_m = RE + eff_alt * 1e3
    T_orb = 2.0 * np.pi * np.sqrt(r_m ** 3 / GM)

    if args.orbits is not None:
        eff_orbits = float(args.orbits)
        duration_s = float(eff_orbits * T_orb)
    else:
        duration_s = float(sim.simulation_duration)
        eff_orbits = duration_s / T_orb

    configure_orbit(sim, args.alt, args.inc, args.solar, duration_s)
    r0_eci = sim.ECI_position.copy()
    v0_eci = sim.ECI_velocity.copy()
    eff_solar = (
        args.solar if args.solar is not None
        else (f"f107={sim.atm_model.f107:.0f}" if sim.atm_model.mode == "nrlmsise00" else sim.atm_model.mode)
    )

    table, table_path = get_or_build_table(sim, args.sat, args.panel_angle, args.cant)
    sim.aero_table = table

    # 1. Static stability & Gravity-Gradient check (pitch + yaw)
    V, rho = sim.particle_velocity, sim.air_density
    q_inf = 0.5 * rho * V ** 2
    k_y = table.pitch_stiffness(q_inf)
    k_z = table.yaw_stiffness(q_inf)
    I = sim.inertia
    n_orb = np.sqrt(GM / np.linalg.norm(sim.ECI_position) ** 3)
    k_gg = 3.0 * n_orb ** 2 * (I[2, 2] - I[0, 0])
    ratio_y = (k_y / k_gg) if k_gg != 0 else float("inf")
    ratio_z = (k_z / k_gg) if k_gg != 0 else float("inf")
    static_ok = (k_y > k_gg) and (k_z > 0.0)

    a_rad, U_norm = table.potential_well()
    U_max = float(np.max(U_norm) * q_inf * table.A_ref * table.L_ref)
    w_sep_deg_s = float(np.rad2deg(np.sqrt(2.0 * max(U_max, 0.0) / I[1, 1])))
    T_lib_min = float(2.0 * np.pi * np.sqrt(I[1, 1] / k_y) / 60.0) if k_y > 0 else float("inf")

    if not static_ok:
        print(f"[WARNING] Static drag stiffness too low (k_y/k_gg={ratio_y:.2f}, k_z={k_z:.2e}).")

    # 2. Nominal 6-DOF Orbit Pointing Case
    print(f"\n=== NOMINAL POINTING ({args.sat}, {eff_alt:.1f} km, inc {eff_inc:.1f}°, {eff_orbits:.2f} orbits, dt={sim.dt}s) ===")
    t_min, total_aoa, alpha_deg, beta_deg, w_mag_deg_s, rms_err, max_err = run_nominal_pointing(
        sim, r0_eci, v0_eci, duration_s, args.dt, args.tau_hyst
    )
    print(f"  Final-third pointing error: RMS = {rms_err:.2f} deg | Max = {max_err:.2f} deg")

    # 3. Parallel 3-DOF Isotropic Tumble Envelope (Common Random Numbers across shells)
    max_rate = max(0.5, 1.5 * w_sep_deg_s) if args.max_rate is None else args.max_rate
    rates = np.linspace(0.05 * max_rate, max_rate, args.n_shells)
    rng = np.random.default_rng(42)

    base_trials = []
    for t_idx in range(args.n_mc):
        q0 = rng.normal(size=4)
        q0 /= np.linalg.norm(q0)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        base_trials.append((t_idx, q0, axis))

    tasks = [
        (s_idx, t_idx, float(w_deg), q0, axis)
        for s_idx, w_deg in enumerate(rates)
        for (t_idx, q0, axis) in base_trials
    ]

    print(f"\n=== PARALLEL 3-DOF TUMBLE SWEEP ({len(tasks)} trials across {args.n_shells} shells) ===")
    init_args = (args.sim, args.sat, args.panel_angle, args.cant, str(table_path),
                 args.alt, args.inc, args.solar, duration_s, args.dt, args.tau_hyst)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=init_args) as pool:
        trial_results = list(pool.map(_run_single_trial, tasks))

    tumble_rows = []
    for s_idx, w_deg in enumerate(rates):
        sub = [r for r in trial_results if r[0] == s_idx]
        p_trap = 100.0 * sum(r[8] for r in sub) / args.n_mc
        p_settle = 100.0 * sum(r[9] for r in sub) / args.n_mc
        mean_tail = float(np.mean([r[7] for r in sub]))
        tumble_rows.append((float(w_deg), p_trap, p_settle, mean_tail))
        print(f"  ||w0||={w_deg:5.3f} deg/s | Trapped (tail<165°): {p_trap:5.1f}% | Settled (<45°): {p_settle:5.1f}%")

    rates_arr = np.array([r[0] for r in tumble_rows])
    trap_arr = np.array([r[1] for r in tumble_rows])
    settle_arr = np.array([r[2] for r in tumble_rows])

    w_trap_95 = _interpolate_threshold(rates_arr, trap_arr, 95.0)
    w_trap_50 = _interpolate_threshold(rates_arr, trap_arr, 50.0)
    w_settle_95 = _interpolate_threshold(rates_arr, settle_arr, 95.0)
    w_settle_50 = _interpolate_threshold(rates_arr, settle_arr, 50.0)

    # 4. Export to Excel
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    ang_tag = f"{int(round(args.panel_angle))}deg" if args.panel_angle is not None else "yaml"
    solar_tag = eff_solar.replace("=", "")
    xlsx_path = out_dir / f"{args.sat}_{ang_tag}_{int(round(eff_alt))}km_inc{int(round(eff_inc))}_{solar_tag}.xlsx"

    wb = openpyxl.Workbook()
    h_fill = PatternFill("solid", fgColor="1E3A5F")
    h_font = Font(color="FFFFFF", bold=True)

    def style_header(ws):
        for cell in ws[1]:
            cell.fill = h_fill
            cell.font = h_font

    # Sheet 1: Summary
    ws_sum = wb.active
    ws_sum.title = "Summary"
    ws_sum.append(["Metric", "Value"])
    style_header(ws_sum)
    for k, v in [
        ("Satellite", args.sat),
        ("Simulator Config", args.sim),
        ("Panel Angles (deg)", str(np.round(np.rad2deg(sim.sat.panel_angles), 1).tolist())),
        ("Panel Cant Angles (deg)", str(np.round(sim.sat.panel_cant_angles, 1).tolist())),
        ("Altitude (km)", round(eff_alt, 2)),
        ("Inclination (deg)", round(eff_inc, 2)),
        ("Atmosphere / Solar", eff_solar),
        ("Timestep dt (s)", sim.dt),
        ("Simulation Orbits", round(eff_orbits, 2)),
        ("Hysteresis Model",
         f"flatley (V={sim.hyst_bank.volume:.2e} m^3, {sim.hyst_bank.n_rods} rods)"
         if sim.hyst_model == "flatley" else f"tanh ({sim.tau_hyst_max:.2e} N*m)"),
        ("Aero Pitch Stiffness k_y (N*m/rad)", f"{k_y:.3e}"),
        ("Aero Yaw Stiffness k_z (N*m/rad)", f"{k_z:.3e}"),
        ("GG Stiffness k_gg (N*m/rad)", f"{k_gg:.3e}"),
        ("Pitch Ratio k_y / k_gg", round(ratio_y, 2)),
        ("Yaw Ratio k_z / k_gg", round(ratio_z, 2)),
        ("Static Stability Verdict", "STABLE" if static_ok else "UNSTABLE (k_aero <= k_gg)"),
        ("Libration Period (min)", round(T_lib_min, 2)),
        ("Potential Well Depth (uJ)", round(U_max * 1e6, 3)),
        ("Analytical Planar Escape Rate (deg/s)", round(w_sep_deg_s, 3)),
        ("Critical Tumble Rate 95% Trapped (deg/s)", round(w_trap_95, 3)),
        ("Critical Tumble Rate 50% Trapped (deg/s)", round(w_trap_50, 3)),
        ("Critical Tumble Rate 95% Settled (deg/s)", round(w_settle_95, 3)),
        ("Critical Tumble Rate 50% Settled (deg/s)", round(w_settle_50, 3)),
        ("Nominal Final-Third RMS Pointing Error (deg)", round(rms_err, 2)),
        ("Nominal Final-Third Max Pointing Error (deg)", round(max_err, 2)),
    ]:
        ws_sum.append([k, v])

    # Sheet 2: Tumble_Envelope + Chart
    ws_tumble = wb.create_sheet("Tumble_Envelope")
    ws_tumble.append(["Initial Rate ||w0|| (deg/s)", "Trapped Tail <165 deg (%)", "Settled <45 deg (%)", "Mean Tail Max AoA (deg)"])
    style_header(ws_tumble)
    for row in tumble_rows:
        ws_tumble.append([round(x, 4) for x in row])

    chart_tumble = ScatterChart()
    chart_tumble.title = "3-DOF Capture Probability vs. Initial Tumble Rate"
    chart_tumble.style = 13
    chart_tumble.scatterStyle = "lineMarker"
    chart_tumble.x_axis.title = "Initial Rate ||w0|| (deg/s)"
    chart_tumble.y_axis.title = "Capture Probability (%)"
    chart_tumble.y_axis.scaling.min = 0
    chart_tumble.y_axis.scaling.max = 105
    x_tumble = Reference(ws_tumble, min_col=1, min_row=2, max_row=ws_tumble.max_row)
    for col in (2, 3):
        y_tumble = Reference(ws_tumble, min_col=col, min_row=1, max_row=ws_tumble.max_row)
        chart_tumble.series.append(Series(y_tumble, x_tumble, title_from_data=True))
    ws_tumble.add_chart(chart_tumble, "F2")

    # Sheet 3: Orbit_Pointing + Chart
    ws_point = wb.create_sheet("Orbit_Pointing")
    ws_point.append(["Time (min)", "Total AoA (deg)", "Pitch Alpha (deg)", "Sideslip Beta (deg)", "Body Rate ||w|| (deg/s)"])
    style_header(ws_point)
    step_stride = max(1, len(t_min) // 600)
    for t_v, aoa_v, a_v, b_v, w_v in zip(
        t_min[::step_stride], total_aoa[::step_stride], alpha_deg[::step_stride],
        beta_deg[::step_stride], w_mag_deg_s[::step_stride]
    ):
        ws_point.append([round(float(t_v), 2), round(float(aoa_v), 3),
                         round(float(a_v), 3), round(float(b_v), 3), round(float(w_v), 4)])

    chart_point = ScatterChart()
    chart_point.title = "Nominal 6-DOF Orbit Pointing (35 deg Initial Offset)"
    chart_point.style = 13
    chart_point.scatterStyle = "line"
    chart_point.x_axis.title = "Time (min)"
    chart_point.y_axis.title = "Total Angle wrt Flow (deg)"
    x_point = Reference(ws_point, min_col=1, min_row=2, max_row=ws_point.max_row)
    y_point = Reference(ws_point, min_col=2, min_row=1, max_row=ws_point.max_row)
    chart_point.series.append(Series(y_point, x_point, title_from_data=True))
    ws_point.add_chart(chart_point, "G2")

    # Sheet 4: Aero_Profile + Chart
    ws_aero = wb.create_sheet("Aero_Profile")
    ws_aero.append(["Alpha (deg)", "Potential Energy U (uJ)"])
    style_header(ws_aero)
    for a, u in zip(np.rad2deg(a_rad[::4]), U_norm[::4] * q_inf * table.A_ref * table.L_ref * 1e6):
        ws_aero.append([round(float(a), 2), round(float(u), 4)])

    chart_aero = ScatterChart()
    chart_aero.title = "Aerodynamic Potential Well U(alpha)"
    chart_aero.style = 13
    chart_aero.scatterStyle = "line"
    chart_aero.x_axis.title = "Angle of Attack alpha (deg)"
    chart_aero.y_axis.title = "Potential Energy U (uJ)"
    chart_aero.legend = None
    x_aero = Reference(ws_aero, min_col=1, min_row=2, max_row=ws_aero.max_row)
    y_aero = Reference(ws_aero, min_col=2, min_row=1, max_row=ws_aero.max_row)
    chart_aero.series.append(Series(y_aero, x_aero, title_from_data=True))
    ws_aero.add_chart(chart_aero, "D2")

    # Sheet 5: Trials + 2D Capture Envelope Scatter Plot
    ws_trials = wb.create_sheet("Trials")
    ws_trials.append([
        "Shell", "Trial", "Total ||w0|| (deg/s)", "Transverse w_perp0 (deg/s)",
        "Roll |wx0| (deg/s)", "Initial AoA0 (deg)", "Peak AoA (deg)",
        "Final-Third Max AoA (deg)", "Trapped (tail<165 deg)", "Settled (<45 deg)",
        "Captured w_perp0 (deg/s)", "Escaped w_perp0 (deg/s)"
    ])
    style_header(ws_trials)
    for r in trial_results:
        cap_w = round(r[3], 4) if r[8] == 1 else None
        esc_w = round(r[3], 4) if r[8] == 0 else None
        ws_trials.append([
            r[0], r[1], round(r[2], 4), round(r[3], 4), round(r[4], 4),
            round(r[5], 2), round(r[6], 2), round(r[7], 2), r[8], r[9],
            cap_w, esc_w
        ])

    chart_2d = ScatterChart()
    chart_2d.title = "2D Capture Envelope: Initial AoA0 vs. Transverse Tumble Rate"
    chart_2d.style = 13
    chart_2d.x_axis.title = "Initial Angle of Attack AoA0 (deg)"
    chart_2d.y_axis.title = "Initial Transverse Rate w_perp0 (deg/s)"
    chart_2d.x_axis.scaling.min = 0
    chart_2d.x_axis.scaling.max = 180

    x_aoa = Reference(ws_trials, min_col=6, min_row=2, max_row=ws_trials.max_row)
    for col, color, symbol in ((11, "16A34A", "circle"), (12, "DC2626", "x")):
        y_vals = Reference(ws_trials, min_col=col, min_row=1, max_row=ws_trials.max_row)
        s = Series(y_vals, x_aoa, title_from_data=True)
        s.graphicalProperties.line.noFill = True
        s.marker.symbol = symbol
        s.marker.size = 6
        s.marker.graphicalProperties.solidFill = color
        s.marker.graphicalProperties.line.solidFill = color
        chart_2d.series.append(s)
    ws_trials.add_chart(chart_2d, "N2")

    wb.save(xlsx_path)
    print(f"\nSaved results workbook to: {xlsx_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sat", default="DefaultSat")
    p.add_argument("--sim", default="DefaultSimulator")
    p.add_argument("--panel-angle", type=float, default=None, help="Override all 4 rear panel angles (deg); omit = use YAML")
    p.add_argument("--cant", type=float, default=None, help="Override rear panel cant angle (deg); omit = use YAML")
    p.add_argument("--alt", type=float, default=None, help="Override altitude (km); omit = use YAML")
    p.add_argument("--inc", type=float, default=None, help="Override inclination (deg); omit = use YAML")
    p.add_argument("--solar", default=None, choices=["low", "medium", "high"], help="Override solar activity; omit = use YAML")
    p.add_argument("--orbits", type=float, default=None, help="Override simulation duration in orbits; omit = use YAML runtime")
    p.add_argument("--dt", type=float, default=None, help="Override timestep (s); omit = use YAML timestep")
    p.add_argument("--tau-hyst", type=float, default=None,
                   help="Override hysteresis with tanh max torque (N*m); 0 = pure drag; omit = use YAML (flatley)")
    p.add_argument("--n-mc", type=int, default=60, help="Monte Carlo trials per rate shell")
    p.add_argument("--n-shells", type=int, default=12)
    p.add_argument("--max-rate", type=float, default=None)
    p.add_argument("--workers", type=int, default=None, help="CPU worker processes (default: all cores)")
    run_framework(p.parse_args())