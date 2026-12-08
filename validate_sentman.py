"""
Validate PassiveStabilization FMF Monte Carlo (and AeroTable) against
Sentman's (1961) analytical free-molecular flow equations using the exact
parameters from DefaultSimulator.yaml & DefaultSat.yaml (unless overridden via CLI).

"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

from aero_table import AeroTable
from dynamics_helper_functions import GM, RE
from simulation import PassiveStabilization


def _extract_orbit_from_sim(sim: PassiveStabilization) -> tuple[float, float]:
    """Return (alt_km, inc_deg) derived from the YAML initial ECI state."""
    r_vec = sim.ECI_position
    v_vec = sim.ECI_velocity
    r_mag = float(np.linalg.norm(r_vec))
    alt_km = (r_mag - RE) / 1e3
    h_vec = np.cross(r_vec, v_vec)
    inc_deg = float(np.rad2deg(np.arccos(np.clip(h_vec[2] / np.linalg.norm(h_vec), -1.0, 1.0))))
    return alt_km, inc_deg


def configure_from_yaml_and_cli(sim: PassiveStabilization, args) -> dict:
    """Keep YAML defaults unless explicitly overridden by CLI flags."""
    changed = False
    if args.cant is not None:
        sim.sat.panel_cant_angles[:] = float(args.cant)
        changed = True
    if args.panel_angle is not None:
        sim.set_panel_angles(np.full(4, float(args.panel_angle)))
    elif changed:
        sim.set_panel_angles(np.rad2deg(sim.sat.panel_angles))

    yaml_alt, yaml_inc = _extract_orbit_from_sim(sim)
    alt_km = yaml_alt if args.alt is None else float(args.alt)
    inc_deg = yaml_inc if args.inc is None else float(args.inc)

    if args.alt is not None or args.inc is not None:
        r_mag = RE + alt_km * 1e3
        v_mag = np.sqrt(GM / r_mag)
        inc = np.deg2rad(inc_deg)
        sim.ECI_position = np.array([r_mag, 0.0, 0.0], dtype=float)
        sim.ECI_velocity = np.array([0.0, v_mag * np.cos(inc), v_mag * np.sin(inc)], dtype=float)
        sim.alt_ref = alt_km * 1e3
        sim.atm_model.alt_ref_m = sim.alt_ref

    if args.solar is not None:
        sim.set_solar_activity(args.solar)
    if sim.atm_model.mode == "nrlmsise00":
        sim.atm_model.precompute_circular_orbit(alt_km, inc_deg, max(5700.0, sim.simulation_duration))

    sim.step = 0
    sim.update_atmosphere()
    sim.update_flow()

    yaml_sr = getattr(sim, "speed_ratio", None)
    speed_ratio = (6.0 if yaml_sr is None else float(yaml_sr)) if args.speed_ratio is None else float(args.speed_ratio)
    v_re = float(getattr(sim, "v_re", 450.0)) if args.v_re is None else float(args.v_re)
    solar_label = sim.atm_model.mode if args.solar is None and sim.atm_model.mode == "constant" else (
        args.solar if args.solar is not None else f"F10.7={sim.atm_model.f107:.0f}"
    )

    return {
        "alt_km": alt_km,
        "inc_deg": inc_deg,
        "solar_label": solar_label,
        "speed_ratio": speed_ratio,
        "v_re": v_re,
    }


def sentman_panel_coeffs(gamma: float, speed_ratio: float, v_re_over_v: float):
    """Sentman (1961) normal pressure (Cp) and tangential shear (Ctau) for diffuse reflection."""
    l_sin = float(np.sqrt(max(0.0, 1.0 - gamma * gamma)))

    if speed_ratio is None or not np.isfinite(speed_ratio):
        if gamma <= 0.0:
            return 0.0, 0.0
        cp_inc = 2.0 * gamma * gamma
        cp_re = 2.0 * gamma * v_re_over_v
        ctau = 2.0 * gamma * l_sin
        return cp_inc + cp_re, ctau

    S = float(speed_ratio)
    Sg = S * gamma
    inv_sqrt_pi = 1.0 / np.sqrt(np.pi)
    exp_term = np.exp(-Sg * Sg)
    erf_term = 1.0 + erf(Sg)

    cp_inc = (1.0 / (S * S)) * ((Sg * Sg + 0.5) * erf_term + Sg * inv_sqrt_pi * exp_term)
    cp_re = (v_re_over_v / S) * (inv_sqrt_pi * exp_term + Sg * erf_term)
    ctau = (l_sin / S) * (Sg * erf_term + inv_sqrt_pi * exp_term)
    return float(cp_inc + cp_re), float(ctau)


def sentman_panel_force(panel, flow_body: np.ndarray, rho: float,
                        speed_ratio: float, v_re: float) -> np.ndarray:
    """Compute Sentman force vector (N, body frame) on a single Panel object."""
    V = float(np.linalg.norm(flow_body))
    if V < 1e-12:
        return np.zeros(3)
    u_hat = flow_body / V
    q_inf = 0.5 * rho * V * V
    v_re_over_v = v_re / V

    verts = np.asarray(panel.vertices_body_frame, dtype=float)
    area = 0.5 * (
        np.linalg.norm(np.cross(verts[1] - verts[0], verts[2] - verts[0]))
        + np.linalg.norm(np.cross(verts[2] - verts[0], verts[3] - verts[0]))
    )

    n_hat = np.asarray(panel.body_normal_vector, dtype=float)
    n_hat = n_hat / np.linalg.norm(n_hat)

    sides = [n_hat, -n_hat] if panel.two_sided else [n_hat]
    F_total = np.zeros(3)
    for n_side in sides:
        gamma = float(-np.dot(u_hat, n_side))
        cp, ctau = sentman_panel_coeffs(gamma, speed_ratio, v_re_over_v)
        u_tan = u_hat - np.dot(u_hat, n_side) * n_side
        u_tan_norm = float(np.linalg.norm(u_tan))
        t_hat = (u_tan / u_tan_norm) if u_tan_norm > 1e-12 else np.zeros(3)
        F_total += q_inf * area * (-cp * n_side + ctau * t_hat)
    return F_total


def sentman_cubesat_force_torque(sim: PassiveStabilization, flow_body: np.ndarray,
                                 speed_ratio: float, v_re: float):
    """Unshadowed panel-sum Sentman force (N) and torque (N*m) about CoM in body frame."""
    F_tot = np.zeros(3)
    tau_tot = np.zeros(3)
    com = np.asarray(sim.com, dtype=float)
    for panel in sim.sat.panels:
        F_p = sentman_panel_force(panel, flow_body, sim.air_density, speed_ratio, v_re)
        r_arm = np.asarray(panel.panel_center_body_frame, dtype=float) - com
        F_tot += F_p
        tau_tot += np.cross(r_arm, F_p)
    return F_tot, tau_tot


def validate_flat_plate(args):
    """Test 1: Single flat plate C_D and C_L vs Sentman using YAML/CLI flow parameters."""
    sim = PassiveStabilization(args.sim)
    sim.create_cubesat(args.sat)
    cfg = configure_from_yaml_and_cli(sim, args)
    sim.impact_type = 1
    sim.sigma_n = 1.0
    sim.sigma_t = 1.0
    sim.v_re = cfg["v_re"]
    sim.secondary_bounce = False

    plate = sim.sat.panels[0]
    plate.body = False
    plate.two_sided = True
    sim.sat.panels = [plate]
    sim.sat.panel_vertices = [plate.vertices_body_frame]
    sim.sat.geometric_center = plate.panel_center_body_frame.copy()
    sim.sat.update_bounding_box()
    sim.plane_area = 4.0 * sim.sat.max_dist_from_geom_center * sim.sat.max_dist_from_long_axis

    V = sim.particle_velocity
    rho = sim.air_density
    q_inf = 0.5 * rho * V * V
    A_plate = sim.sat.y_width * sim.sat.z_width
    sr = cfg["speed_ratio"]
    v_re = cfg["v_re"]

    alphas_deg = np.array([5.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0])
    results = {}
    for label, s_val in [("Hyperthermal (S=inf)", None), (f"Thermal (S={sr:.1f})", sr)]:
        sim.speed_ratio = s_val
        cd_mc, cl_mc, cd_sent, cl_sent = [], [], [], []
        print(f"\n=== TEST 1: Flat Plate vs Sentman [{label}] (V={V:.1f} m/s, rho={rho:.2e}, N={args.n_particles}) ===")
        print(f"{'Alpha(deg)':>10s} | {'CD_MC':>8s} {'CD_Sent':>8s} {'Err%':>7s} | {'CL_MC':>8s} {'CL_Sent':>8s} {'AbsErr':>8s}")
        for a_deg in alphas_deg:
            a = np.deg2rad(a_deg)
            u_hat = np.array([-np.sin(a), 0.0, -np.cos(a)])
            l_hat = np.array([-np.cos(a), 0.0, np.sin(a)])
            flow = V * u_hat

            np.random.seed(42)
            F_mc, _ = sim.aero_force_torque(flow, omega=np.zeros(3), n_particles=args.n_particles)
            F_s = sentman_panel_force(plate, flow, rho, s_val, v_re)

            cd_m = float(np.dot(F_mc, u_hat) / (q_inf * A_plate))
            cl_m = float(np.dot(F_mc, l_hat) / (q_inf * A_plate))
            cd_e = float(np.dot(F_s, u_hat) / (q_inf * A_plate))
            cl_e = float(np.dot(F_s, l_hat) / (q_inf * A_plate))

            cd_mc.append(cd_m); cl_mc.append(cl_m)
            cd_sent.append(cd_e); cl_sent.append(cl_e)
            rel_err = 100.0 * abs(cd_m - cd_e) / max(abs(cd_e), 1e-9)
            print(f"{a_deg:10.1f} | {cd_m:8.4f} {cd_e:8.4f} {rel_err:6.2f}% | {cl_m:8.4f} {cl_e:8.4f} {abs(cl_m - cl_e):8.4f}")

        results[label] = (alphas_deg, np.array(cd_mc), np.array(cl_mc),
                          np.array(cd_sent), np.array(cl_sent))
    return results, cfg


def validate_cubesat_pitch(args):
    """Test 2: Full CubeSat pitch torque & drag vs unshadowed Sentman using YAML/CLI parameters."""
    sim = PassiveStabilization(args.sim)
    sim.create_cubesat(args.sat)
    cfg = configure_from_yaml_and_cli(sim, args)
    sim.impact_type = 1
    sim.sigma_n = 1.0
    sim.sigma_t = 1.0
    sim.v_re = cfg["v_re"]
    sim.speed_ratio = cfg["speed_ratio"]
    sim.secondary_bounce = False

    ang_tag = f"{int(round(args.panel_angle))}deg" if args.panel_angle is not None else "yaml"
    cant_tag = f"_cant{args.cant:.1f}" if (args.cant is not None and abs(args.cant) > 1e-6) else ""
    table_path = Path("tables") / f"{args.sat}_{ang_tag}{cant_tag}.npz"
    tbl = AeroTable.load(str(table_path)) if table_path.exists() else None

    V = sim.particle_velocity
    rho = sim.air_density
    alphas_deg = np.linspace(-180.0, 180.0, 25)
    tau_mc, tau_sent, tau_tbl = [], [], []
    drag_mc, drag_sent = [], []

    print(f"\n=== TEST 2: {args.sat} ({ang_tag}, {cfg['alt_km']:.0f} km, inc {cfg['inc_deg']:.1f}°, {cfg['solar_label']}) ===")
    print(f"  Orbit flow: V = {V:.1f} m/s, rho = {rho:.3e} kg/m^3")
    for a_deg in alphas_deg:
        a = np.deg2rad(a_deg)
        u_hat = np.array([-np.cos(a), 0.0, -np.sin(a)])
        flow = V * u_hat

        np.random.seed(42)
        F_m, t_m = sim.aero_force_torque(flow, omega=np.zeros(3), n_particles=args.n_particles)
        F_s, t_s = sentman_cubesat_force_torque(sim, flow, cfg["speed_ratio"], cfg["v_re"])

        drag_mc.append(float(np.dot(F_m, u_hat)))
        drag_sent.append(float(np.dot(F_s, u_hat)))
        tau_mc.append(float(t_m[1]))
        tau_sent.append(float(t_s[1]))

        if tbl is not None:
            _, t_t = tbl.evaluate(flow, np.zeros(3), rho)
            tau_tbl.append(float(t_t[1]))

    tau_mc = np.array(tau_mc)
    tau_sent = np.array(tau_sent)
    tau_tbl = np.array(tau_tbl) if tbl is not None else None

    idx_p15 = int(np.argmin(np.abs(alphas_deg - 15.0)))
    idx_m15 = int(np.argmin(np.abs(alphas_deg + 15.0)))
    da_rad = np.deg2rad(alphas_deg[idx_p15] - alphas_deg[idx_m15])
    ky_mc = -(tau_mc[idx_p15] - tau_mc[idx_m15]) / da_rad
    ky_sent = -(tau_sent[idx_p15] - tau_sent[idx_m15]) / da_rad
    print(f"  Small-angle stiffness k_y (MC ray-traced):      {ky_mc:.3e} N*m/rad")
    print(f"  Small-angle stiffness k_y (Sentman unshadowed): {ky_sent:.3e} N*m/rad")
    print(f"  Ratio MC / Sentman: {ky_mc / max(abs(ky_sent), 1e-30):.3f} (difference due to body shadowing)")

    return alphas_deg, tau_mc, tau_sent, tau_tbl, np.array(drag_mc), np.array(drag_sent), cfg


def plot_results(plate_res, sat_res, args, cfg):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ang_label = f"{args.panel_angle:.0f}°" if args.panel_angle is not None else "YAML"
    sr = cfg["speed_ratio"]

    key_th = f"Thermal (S={sr:.1f})"
    a_p, cd_m, cl_m, cd_s, cl_s = plate_res[key_th]
    axes[0].plot(a_p, cd_s, "k-", lw=2, label="Sentman $C_D$")
    axes[0].plot(a_p, cd_m, "bo", ms=6, label="MC $C_D$")
    axes[0].plot(a_p, cl_s, "r--", lw=2, label="Sentman $C_L$")
    axes[0].plot(a_p, cl_m, "rs", ms=5, label="MC $C_L$")
    axes[0].set_title(f"Flat Plate: MC vs Sentman (S={sr:.1f})")
    axes[0].set_xlabel("Incidence Angle $\\alpha$ (deg)")
    axes[0].set_ylabel("Force Coefficient")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    a_sat, tau_mc, tau_sent, tau_tbl, drag_mc, drag_sent, _ = sat_res
    axes[1].plot(a_sat, tau_sent * 1e6, "k--", lw=1.8, label="Sentman (unshadowed)")
    axes[1].plot(a_sat, tau_mc * 1e6, "b-o", ms=4, lw=1.5, label="MC (ray-traced + shadow)")
    if tau_tbl is not None:
        axes[1].plot(a_sat, tau_tbl * 1e6, "g:", lw=1.8, label="Cached AeroTable")
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set_title(f"{args.sat} ({ang_label}, {cfg['alt_km']:.0f} km, {cfg['solar_label']}) Pitch Torque $\\tau_y$")
    axes[1].set_xlabel("Angle of Attack $\\alpha$ (deg)")
    axes[1].set_ylabel("Pitch Torque ($\\mu$N$\\cdot$m)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].plot(a_sat, drag_sent * 1e6, "k--", lw=1.8, label="Sentman (unshadowed)")
    axes[2].plot(a_sat, drag_mc * 1e6, "b-o", ms=4, lw=1.5, label="MC (ray-traced + shadow)")
    axes[2].set_title(f"{args.sat} ({ang_label}, {cfg['alt_km']:.0f} km, {cfg['solar_label']}) Drag Force")
    axes[2].set_xlabel("Angle of Attack $\\alpha$ (deg)")
    axes[2].set_ylabel("Drag Force ($\\mu$N)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    ang_tag = f"{int(round(args.panel_angle))}deg" if args.panel_angle is not None else "yaml"
    out_path = Path("results") / f"sentman_validation_{args.sat}_{ang_tag}_{int(round(cfg['alt_km']))}km.png"
    out_path.parent.mkdir(exist_ok=True)
    plt.savefig(out_path, dpi=180)
    print(f"\nSaved validation plot to: {out_path}")
    plt.show()


def main():
    p = argparse.ArgumentParser(description="Validate FMF simulator against Sentman's equations.")
    p.add_argument("--sim", default="DefaultSimulator")
    p.add_argument("--sat", default="DefaultSat")
    p.add_argument("--panel-angle", type=float, default=None, help="Override rear panel angles (deg); omit = YAML")
    p.add_argument("--cant", type=float, default=None, help="Override rear panel cant angle (deg); omit = YAML")
    p.add_argument("--alt", type=float, default=None, help="Override altitude (km); omit = YAML")
    p.add_argument("--inc", type=float, default=None, help="Override inclination (deg); omit = YAML")
    p.add_argument("--solar", default=None, choices=["low", "medium", "high"], help="Override solar level; omit = YAML")
    p.add_argument("--speed-ratio", type=float, default=None, help="Override speed ratio S; omit = YAML")
    p.add_argument("--v-re", type=float, default=None, help="Override re-emission speed (m/s); omit = YAML")
    p.add_argument("--n-particles", type=int, default=40000)
    args = p.parse_args()

    plate_res, cfg = validate_flat_plate(args)
    sat_res = validate_cubesat_pitch(args)
    plot_results(plate_res, sat_res, args, cfg)


if __name__ == "__main__":
    main()