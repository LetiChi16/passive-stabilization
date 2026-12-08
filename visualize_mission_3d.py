import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import traceback
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.widgets import TextBox, Button, CheckButtons
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from simulation import (
    PassiveStabilization,
    MU_0,
    RE,
    OMEGA_E_VEC,
    sun_direction_eci,
    in_earth_shadow,
)
from aero_table import AeroTable, build_aero_table
from dynamics_helper_functions import GM, eul_to_quat, quat_to_CTM, CTM_to_quat


def _extract_orbit_from_sim(sim: PassiveStabilization) -> tuple[float, float, float]:
    """Return (alt_km, inc_deg, T_orb_s) derived from the YAML initial ECI state."""
    r_vec = sim.ECI_position
    v_vec = sim.ECI_velocity
    r_mag = float(np.linalg.norm(r_vec))
    alt_km = (r_mag - RE) / 1e3
    h_vec = np.cross(r_vec, v_vec)
    inc_deg = float(np.rad2deg(np.arccos(np.clip(h_vec[2] / np.linalg.norm(h_vec), -1.0, 1.0))))
    T_orb = float(2.0 * np.pi * np.sqrt(r_mag ** 3 / GM))
    return alt_km, inc_deg, T_orb


def compute_wind_frame_rotations(state: np.ndarray):
    """Return R_body_to_wind (N, 3, 3) where +X_wind points into oncoming air and +Z_wind is zenith."""
    R_b2i = quat_to_CTM(state[:, 1:5])
    r = state[:, 8:11]
    flow_b = state[:, 14:17]

    N = len(state)
    R_b2w = np.zeros((N, 3, 3))
    for i in range(N):
        w_in_b = -flow_b[i] / np.linalg.norm(flow_b[i])
        x_w = R_b2i[i] @ w_in_b
        r_hat = r[i] / np.linalg.norm(r[i])
        y_w = np.cross(r_hat, x_w)
        y_w /= np.linalg.norm(y_w)
        z_w = np.cross(x_w, y_w)
        R_b2w[i] = np.vstack([x_w, y_w, z_w]) @ R_b2i[i]
    return R_b2w


class MoleculeStream:
    """Real-time 3D FMF particle stream with Maxwellian thermal spread and diffuse panel reflections."""

    def __init__(self, n_molecules: int = 170, box_lim: float = 0.55,
                 speed_ratio: float = 6.0, step_dist: float = 0.055):
        self.n = n_molecules
        self.lim = box_lim
        self.speed_ratio = speed_ratio
        self.step_dist = step_dist
        self.rng = np.random.default_rng(123)

        self.pos = np.zeros((self.n, 3))
        self.vel = np.zeros((self.n, 3))
        self.state = np.zeros(self.n, dtype=int)
        self.last_hits = np.empty((0, 3))
        self._respawn(np.arange(self.n), random_x=True)

    def _respawn(self, idx: np.ndarray, random_x: bool = False):
        m = len(idx)
        if m == 0:
            return
        if random_x:
            x = self.rng.uniform(-self.lim, self.lim, m)
        else:
            x = self.rng.uniform(0.85 * self.lim, self.lim, m)
        y = self.rng.uniform(-0.85 * self.lim, 0.85 * self.lim, m)
        z = self.rng.uniform(-0.85 * self.lim, 0.85 * self.lim, m)
        self.pos[idx] = np.column_stack([x, y, z])

        sigma = 1.0 / (np.sqrt(2.0) * self.speed_ratio)
        v = np.tile(np.array([-1.0, 0.0, 0.0]), (m, 1)) + self.rng.normal(0.0, sigma, size=(m, 3))
        self.vel[idx] = v
        self.state[idx] = 0

    def step(self, sat, R_b2w: np.ndarray):
        """Advance particles one visual frame and reflect any that strike the CubeSat."""
        com = np.asarray(sat.com, dtype=float)
        speeds = np.linalg.norm(self.vel, axis=1)
        dirs_w = self.vel / np.maximum(speeds[:, None], 1e-9)
        move_dist = self.step_dist * speeds

        inc_idx = np.nonzero(self.state == 0)[0]
        hits_w = np.empty((0, 3))
        if len(inc_idx) > 0:
            orig_b = (R_b2w.T @ self.pos[inc_idx].T).T + com
            dirs_b = (R_b2w.T @ dirs_w[inc_idx].T).T
            p_idx, hit_b, mask = sat.trace_rays(orig_b, dirs_b)

            if np.any(mask):
                cand = inc_idx[mask]
                dist_to_hit = np.linalg.norm(hit_b - orig_b[mask], axis=1)
                collided = dist_to_hit <= move_dist[cand]
                if np.any(collided):
                    hit_particles = cand[collided]
                    hit_panels = p_idx[collided]
                    hit_pts_b = hit_b[collided]
                    hit_dirs_b = dirs_b[mask][collided]

                    normals = np.array([sat.panels[i].body_normal_vector for i in hit_panels])
                    dot_dn = np.einsum("ij,ij->i", hit_dirs_b, normals)
                    n_out = normals * np.where(dot_dn <= 0.0, 1.0, -1.0)[:, None]

                    k = len(hit_particles)
                    u1 = self.rng.uniform(0.0, 1.0, k)
                    u2 = self.rng.uniform(0.0, 2.0 * np.pi, k)
                    r_d = np.sqrt(u1)
                    xl, yl = r_d * np.cos(u2), r_d * np.sin(u2)
                    zl = np.sqrt(np.maximum(0.0, 1.0 - u1))

                    ref = np.where(np.abs(n_out[:, 0:1]) < 0.9,
                                   np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
                    t1 = np.cross(n_out, ref)
                    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
                    t2 = np.cross(n_out, t1)
                    re_b = xl[:, None] * t1 + yl[:, None] * t2 + zl[:, None] * n_out

                    hits_w = (R_b2w @ (hit_pts_b - com).T).T
                    re_w = (R_b2w @ re_b.T).T

                    self.pos[hit_particles] = hits_w + 0.012 * re_w
                    self.vel[hit_particles] = 0.45 * re_w
                    self.state[hit_particles] = 1

        self.pos += dirs_w * move_dist[:, None]
        self.last_hits = hits_w

        out = np.any(np.abs(self.pos) > self.lim, axis=1)
        if np.any(out):
            self._respawn(np.nonzero(out)[0], random_x=False)


class MissionVisualizer3D:
    def __init__(self, args):
        self.args = args
        self.sat_name = args.sat
        self.sim_name = args.sim

        # Probe YAML configs once so UI boxes and initial state match the config files
        probe = PassiveStabilization(self.sim_name)
        probe.create_cubesat(self.sat_name)
        yaml_alt, yaml_inc, yaml_torb = _extract_orbit_from_sim(probe)

        self.panel_angle = float(np.mean(np.rad2deg(probe.sat.panel_angles))) if args.panel_angle is None else float(args.panel_angle)
        self.cant_deg = float(np.mean(probe.sat.panel_cant_angles)) if args.cant is None else float(args.cant)
        self.alt_km = yaml_alt if args.alt is None else float(args.alt)
        self.inc_deg = yaml_inc if args.inc is None else float(args.inc)
        self.solar = args.solar  # None = keep YAML solar_activity & atmosphere mode
        self.alpha0_deg = float(args.alpha0)
        self.tumble_rate_deg_s = float(args.tumble_rate if args.tumble_rate is not None else args.rate0)
        self.orbits = (float(probe.simulation_duration) / yaml_torb) if args.orbits is None else float(args.orbits)
        self.dt = float(probe.dt) if args.dt is None else float(args.dt)

        self.yaml_hyst_model = probe.hyst_model
        self.yaml_tau_hyst_max = float(probe.tau_hyst_max)
        self.damper_on = (probe.hyst_model == "flatley") or (probe.tau_hyst_max > 0.0)
        self.srp_on = bool(probe.use_srp)
        self.zoom_tight = False
        self._orbit_overridden = (args.alt is not None) or (args.inc is not None)
        self._geometry_overridden = (args.panel_angle is not None) or (args.cant is not None)

        sr = getattr(probe, "speed_ratio", None) if args.speed_ratio is None else args.speed_ratio
        mol_sr = 6.0 if sr is None else float(sr)

        self._recompute_timing()
        self.paused = False
        self.frame_idx = 0
        self.updating_ui = False

        self.table_cache = {}
        self.molecules = MoleculeStream(n_molecules=170, box_lim=0.55, speed_ratio=mol_sr)
        self.sim = None
        self.stability_info = {}
        self.data = self.run_sim()

        self._build_ui()
        self.ani = FuncAnimation(
            self.fig, self._update_frame, interval=40, blit=False, cache_frame_data=False
        )

    def _recompute_timing(self):
        r_m = RE + self.alt_km * 1e3
        T_orb = 2.0 * np.pi * np.sqrt(r_m**3 / GM)
        self.duration = max(60.0, self.orbits * T_orb)
        self.step_skip = max(1, int((self.duration / self.dt) / 360))

    def _get_aero_table(self, sim: PassiveStabilization) -> AeroTable:
        ang_tag = "yaml" if not self._geometry_overridden else f"{int(round(self.panel_angle))}deg"
        cant_tag = f"_cant{round(self.cant_deg, 2):.1f}" if (self._geometry_overridden and abs(self.cant_deg) > 1e-6) else ""
        key = f"{ang_tag}{cant_tag}"
        if key in self.table_cache:
            return self.table_cache[key]
        table_dir = Path("tables")
        table_dir.mkdir(exist_ok=True)
        path = table_dir / f"{self.sat_name}_{key}.npz"
        if path.exists():
            tbl = AeroTable.load(str(path))
            if tbl.check_compatible(sim):
                self.table_cache[key] = tbl
                return tbl
        print(f"Building AeroTable ({path.name})...")
        tbl = build_aero_table(sim, n_particles=12000, n_particles_fine=40000, n_particles_damp=80000)
        tbl.save(str(path))
        self.table_cache[key] = tbl
        return tbl

    def _wind_ctm(self, r_vec: np.ndarray, v_vec: np.ndarray) -> np.ndarray:
        """Return rotation matrix R_wind_to_eci with +X_wind along relative flow and +Z_wind near zenith."""
        omega_e = np.asarray(OMEGA_E_VEC, dtype=float)
        v_rel = v_vec - np.cross(omega_e, r_vec)
        x_w = v_rel / np.linalg.norm(v_rel)
        r_hat = r_vec / np.linalg.norm(r_vec)
        y_w = np.cross(r_hat, x_w)
        y_w /= np.linalg.norm(y_w)
        z_w = np.cross(x_w, y_w)
        return np.vstack([x_w, y_w, z_w]).T

    def _estimate_safe_rate_deg_s(self, sim: PassiveStabilization, rho: float, v_rel_norm: float) -> dict:
        """Estimate 'how low is low enough' initial tumble rate from restoring stiffness & potential well."""
        I_yy = float(sim.inertia[1, 1]) if sim.inertia is not None else 0.02
        q_inf = 0.5 * rho * v_rel_norm**2
        tbl = getattr(sim, "aero_table", None)

        k_aero = 0.0
        well_j = 0.0
        if tbl is not None and hasattr(tbl, "potential_well") and hasattr(tbl, "pitch_stiffness"):
            k_aero = float(tbl.pitch_stiffness(q_inf))
            _, u_norm = tbl.potential_well()
            well_j = float(max(np.max(u_norm), 0.0) * q_inf * tbl.A_ref * tbl.L_ref)

        omega_sep_rad = np.sqrt(max(2.0 * well_j / max(I_yy, 1e-6), 0.0))
        omega_safe_deg = np.rad2deg(0.35 * omega_sep_rad)
        nat_freq_hz = (0.5 / np.pi) * np.sqrt(max(k_aero / max(I_yy, 1e-6), 0.0))
        return {
            "k_aero": k_aero,
            "well_uj": well_j * 1e6,
            "omega_sep_deg_s": float(np.rad2deg(omega_sep_rad)),
            "omega_safe_deg_s": float(np.clip(omega_safe_deg, 0.01, 5.0)),
            "nat_freq_hz": float(nat_freq_hz),
        }

    def _summarize_stabilization(self, alpha_deg: np.ndarray, beta_deg: np.ndarray, aoa_deg: np.ndarray, t_s: np.ndarray) -> dict:
        """Compute mission stabilization & capture status relative to ±5°, <45°, and <165°."""
        in_5 = np.abs(aoa_deg) <= 5.0
        pct_in_5 = float(100.0 * np.mean(in_5))

        tail_start = int(0.8 * len(aoa_deg))
        tail_aoa = aoa_deg[tail_start:] if tail_start < len(aoa_deg) else aoa_deg
        max_aoa = float(np.max(aoa_deg))
        tail_max_aoa = float(np.max(tail_aoa))
        tail_rms_aoa = float(np.sqrt(np.mean(tail_aoa**2)))

        unwrapped_pitch = np.unwrap(np.deg2rad(alpha_deg))
        pitch_span_deg = float(np.rad2deg(np.max(unwrapped_pitch) - np.min(unwrapped_pitch)))
        full_flips = pitch_span_deg >= 300.0 or max_aoa >= 165.0

        trapped = not full_flips
        settled_45 = trapped and (tail_max_aoa < 45.0)
        settled_5 = trapped and (tail_max_aoa <= 5.0) and (pct_in_5 >= 50.0)

        if settled_5:
            status = "CAPTURED & SETTLED (±5°)"
            captured_verdict = "CAPTURED"
        elif settled_45:
            status = "CAPTURED (<45°)"
            captured_verdict = "CAPTURED"
        elif trapped:
            status = "CAPTURED / TRAPPED (<165°)"
            captured_verdict = "CAPTURED"
        else:
            status = "NOT CAPTURED (TUMBLED)"
            captured_verdict = "NOT CAPTURED"

        return {
            "pct_in_5": pct_in_5,
            "max_aoa": max_aoa,
            "tail_max_aoa": tail_max_aoa,
            "tail_rms_aoa": tail_rms_aoa,
            "trapped": trapped,
            "settled_45": settled_45,
            "settled_5": settled_5,
            "status": status,
            "captured_verdict": captured_verdict,
        }

    def run_sim(self):
        self._recompute_timing()
        sim = PassiveStabilization(self.sim_name)
        sim.create_cubesat(self.sat_name)
        if self._geometry_overridden:
            sim.sat.panel_cant_angles[:] = self.cant_deg
            sim.set_panel_angles(np.full(4, self.panel_angle))
        sim.use_srp = self.srp_on
        if self.damper_on:
            sim.hyst_model = self.yaml_hyst_model if (self.yaml_hyst_model == "flatley" or self.yaml_tau_hyst_max > 0.0) else "flatley"
            sim.tau_hyst_max = self.yaml_tau_hyst_max
        else:
            sim.hyst_model = "tanh"
            sim.tau_hyst_max = 0.0
        sim.dt = self.dt
        sim.simulation_duration = self.duration

        if self._orbit_overridden:
            r_m = RE + self.alt_km * 1e3
            v_circ = np.sqrt(GM / r_m)
            inc = np.deg2rad(self.inc_deg)
            sim.ECI_position = np.array([r_m, 0.0, 0.0], dtype=float)
            sim.ECI_velocity = np.array([0.0, v_circ * np.cos(inc), v_circ * np.sin(inc)], dtype=float)
            sim.alt_ref = self.alt_km * 1e3
            sim.atm_model.alt_ref_m = sim.alt_ref

        if self.solar is not None:
            sim.set_solar_activity(self.solar)
        if sim.atm_model.mode == "nrlmsise00":
            sim.atm_model.precompute_circular_orbit(self.alt_km, self.inc_deg, self.duration)
        sim.aero_table = self._get_aero_table(sim)

        R_wind = self._wind_ctm(sim.ECI_position, sim.ECI_velocity)
        dt_fd = 0.01
        r_next = sim.ECI_position + sim.ECI_velocity * dt_fd
        a_grav = -GM * sim.ECI_position / np.linalg.norm(sim.ECI_position) ** 3
        v_next = sim.ECI_velocity + a_grav * dt_fd
        R_wind_next = self._wind_ctm(r_next, v_next)
        S_omega = R_wind.T @ ((R_wind_next - R_wind) / dt_fd)
        w_wind_frame = np.array([S_omega[2, 1], S_omega[0, 2], S_omega[1, 0]])

        R_pitch = quat_to_CTM(eul_to_quat(np.deg2rad([0.0, self.alpha0_deg, 0.0])))
        R_body = R_wind @ R_pitch
        sim._set_attitude(CTM_to_quat(R_body))

        tumble_dir_wind = np.array([0.25, 0.90, 0.35], dtype=float)
        tumble_dir_wind /= np.linalg.norm(tumble_dir_wind)
        w_tumble_wind = np.deg2rad(self.tumble_rate_deg_s) * tumble_dir_wind
        sim.omega_ib_b = R_pitch.T @ (w_wind_frame + w_tumble_wind)
        sim.update_flow()
        sim.step = 0
        sim.update_atmosphere()

        rho0 = float(getattr(sim, "air_density", 1e-12))
        v_rel0 = float(getattr(sim, "particle_velocity", np.linalg.norm(sim.ECI_velocity)))
        est = self._estimate_safe_rate_deg_s(sim, rho0, v_rel0)

        times = np.arange(0.0, self.duration, self.dt)
        N = len(times)
        state = np.zeros((N, 18))
        state[:, 0] = times
        eclipse = np.zeros(N, dtype=bool)
        sun_w = np.zeros((N, 3))
        B_w = np.zeros((N, 3))
        H_rods = np.zeros((N, sim.hyst_bank.n_rods))
        B_rods = np.zeros((N, sim.hyst_bank.n_rods))

        for k, t_s in enumerate(times):
            sim.step = k
            st, _ = sim.simulate_timestep()
            state[k, 1:] = st

            q = st[0:4]
            r_eci = st[7:10]
            R_b2i = quat_to_CTM(q / np.linalg.norm(q))
            jd_now = sim.julian_day + t_s / 86400.0
            s_hat_eci = sun_direction_eci(jd_now)
            eclipse[k] = in_earth_shadow(r_eci, s_hat_eci)

            r_norm = np.linalg.norm(r_eci)
            r_hat_eci = r_eci / r_norm
            m_e = np.array([0.0, 0.0, -1.0])
            B_eci = (3.12e-5 * (RE / r_norm) ** 3) * (3.0 * np.dot(m_e, r_hat_eci) * r_hat_eci - m_e)
            B_b = R_b2i.T @ B_eci

            H_rods[k] = (sim.hyst_bank.axes @ B_b) / MU_0
            B_rods[k] = sim.hyst_bank.B_rods.copy()
            sun_w[k] = s_hat_eci
            B_w[k] = B_eci / np.linalg.norm(B_eci)

        R_b2w = compute_wind_frame_rotations(state)
        R_b2i_all = quat_to_CTM(state[:, 1:5])
        for k in range(N):
            R_i2w = R_b2w[k] @ R_b2i_all[k].T
            sun_w[k] = R_i2w @ sun_w[k]
            B_w[k] = R_i2w @ B_w[k]

        bx_in_w = np.einsum("nji,j->ni", R_b2w, np.array([1.0, 0.0, 0.0]))
        alpha_deg = np.rad2deg(np.arctan2(bx_in_w[:, 2], bx_in_w[:, 0]))
        beta_deg = np.rad2deg(np.arcsin(np.clip(bx_in_w[:, 1], -1.0, 1.0)))
        aoa_deg = np.rad2deg(np.arccos(np.clip(bx_in_w[:, 0], -1.0, 1.0)))

        summary = self._summarize_stabilization(alpha_deg, beta_deg, aoa_deg, times)
        self.stability_info = {
            **est,
            **summary,
            "rho_init": rho0,
            "tumble_rate_deg_s": self.tumble_rate_deg_s,
        }
        self.sim = sim

        return dict(
            t=times,
            t_min=times / 60.0,
            r_km=state[:, 8:11] / 1e3,
            w_deg_s=np.rad2deg(state[:, 5:8]),
            rho=state[:, 17],
            R_b2w=R_b2w,
            eclipse=eclipse,
            sun_eci=sun_direction_eci(sim.julian_day),
            sun_w=sun_w,
            B_w=B_w,
            alpha_deg=alpha_deg,
            beta_deg=beta_deg,
            aoa_deg=aoa_deg,
            H_rods=H_rods,
            B_rods=B_rods,
        )

    def _draw_earth_and_orbit(self):
        ax = self.ax_orbit
        ax.cla()
        R_e_km = RE / 1e3
        s_hat = self.data["sun_eci"]

        u = np.linspace(0, 2 * np.pi, 36)
        v = np.linspace(0, np.pi, 22)
        xe = R_e_km * np.outer(np.cos(u), np.sin(v))
        ye = R_e_km * np.outer(np.sin(u), np.sin(v))
        ze = R_e_km * np.outer(np.ones_like(u), np.cos(v))

        nx = 0.25 * (xe[:-1, :-1] + xe[1:, :-1] + xe[:-1, 1:] + xe[1:, 1:]) / R_e_km
        ny = 0.25 * (ye[:-1, :-1] + ye[1:, :-1] + ye[:-1, 1:] + ye[1:, 1:]) / R_e_km
        nz = 0.25 * (ze[:-1, :-1] + ze[1:, :-1] + ze[:-1, 1:] + ze[1:, 1:]) / R_e_km
        illum = np.clip(nx * s_hat[0] + ny * s_hat[1] + nz * s_hat[2], -1.0, 1.0)

        facecolors = np.zeros((*illum.shape, 4))
        lit = illum > 0
        facecolors[lit] = [0.16, 0.45, 0.88, 0.92]
        facecolors[~lit] = [0.06, 0.11, 0.24, 0.92]
        ax.plot_surface(xe, ye, ze, facecolors=facecolors, rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=False)

        ref = np.array([0.0, 0.0, 1.0]) if abs(s_hat[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(s_hat, ref); e1 /= np.linalg.norm(e1)
        e2 = np.cross(s_hat, e1)
        th = np.linspace(0, 2 * np.pi, 28)
        z_sh = np.array([0.0, 1.8 * R_e_km])
        TH, ZS = np.meshgrid(th, z_sh)
        xs = -ZS * s_hat[0] + R_e_km * (np.cos(TH) * e1[0] + np.sin(TH) * e2[0])
        ys = -ZS * s_hat[1] + R_e_km * (np.cos(TH) * e1[1] + np.sin(TH) * e2[1])
        zs = -ZS * s_hat[2] + R_e_km * (np.cos(TH) * e1[2] + np.sin(TH) * e2[2])
        ax.plot_surface(xs, ys, zs, color="#334155", alpha=0.16, linewidth=0, shade=False)

        ax.quiver(0, 0, 0, s_hat[0] * 1.65 * R_e_km, s_hat[1] * 1.65 * R_e_km, s_hat[2] * 1.65 * R_e_km,
                  color="#eab308", lw=2.2, arrow_length_ratio=0.12)

        r_km = self.data["r_km"]
        ecl = self.data["eclipse"]
        r_sun = np.where(~ecl[:, None], r_km, np.nan)
        r_ecl = np.where(ecl[:, None], r_km, np.nan)
        ax.plot(r_sun[:, 0], r_sun[:, 1], r_sun[:, 2], color="#f59e0b", lw=1.6, label="Sunlit Orbit")
        ax.plot(r_ecl[:, 0], r_ecl[:, 1], r_ecl[:, 2], color="#64748b", lw=1.6, ls="--", label="Eclipse")

        eq = np.linspace(0, 2 * np.pi, 90)
        ax.plot(1.01 * R_e_km * np.cos(eq), 1.01 * R_e_km * np.sin(eq), np.zeros_like(eq),
                color="#94a3b8", lw=0.6, alpha=0.45)

        self.sat_orbit_dot, = ax.plot([r_km[0, 0]], [r_km[0, 1]], [r_km[0, 2]],
                                      "o", color="#ef4444", ms=7, markeredgecolor="w", zorder=10)

        lim_o = 1.45 * (R_e_km + self.alt_km)
        ax.set_xlim(-lim_o, lim_o)
        ax.set_ylim(-lim_o, lim_o)
        ax.set_zlim(-lim_o, lim_o)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=24, azim=35)
        ax.set_xlabel("ECI X (km)", fontsize=8)
        ax.set_ylabel("ECI Y (km)", fontsize=8)
        ax.set_zlabel("ECI Z (km)", fontsize=8)
        ax.set_title(f"3D Orbit ({self.alt_km:.0f} km, inc {self.inc_deg:.1f}°) & Earth Shadow", fontsize=10)
        ax.legend(loc="upper right", fontsize=7.5)

    def _build_ui(self):
        self.fig = plt.figure(figsize=(16.0, 10.0))
        self.fig.canvas.manager.set_window_title(
            f"6-DOF CubeSat Capture & Tumble-Rate Visualizer ({self.sat_name})"
        )
        gs = self.fig.add_gridspec(
            2, 2, left=0.05, right=0.97, top=0.91, bottom=0.25,
            width_ratios=[1.15, 1.0], wspace=0.20, hspace=0.30
        )
        self.ax_sat = self.fig.add_subplot(gs[0, 0], projection="3d")
        self.ax_orbit = self.fig.add_subplot(gs[0, 1], projection="3d")
        self.ax_att = self.fig.add_subplot(gs[1, 0])
        self.ax_bh = self.fig.add_subplot(gs[1, 1])

        self.ax_sat.plot([-0.55, 0.55], [0, 0], [0, 0], color="#16a34a", ls="--", lw=1.0, alpha=0.6)
        self.panel_polys = []
        R0 = self.data["R_b2w"][0]
        com = np.asarray(self.sim.sat.com, dtype=float)
        for idx, p in enumerate(self.sim.sat.panels):
            verts = (R0 @ (np.asarray(p.vertices_body_frame, dtype=float) - com).T).T
            color = "#3b82f6" if idx < 6 else "#f59e0b"
            poly = Poly3DCollection([verts], facecolors=color, edgecolors="k", linewidths=0.45, alpha=0.84)
            self.ax_sat.add_collection3d(poly)
            self.panel_polys.append(poly)

        self.scat_inc = self.ax_sat.scatter([], [], [], s=9, color="#0ea5e9", alpha=0.65, label="Incoming FMF")
        self.scat_ref = self.ax_sat.scatter([], [], [], s=14, color="#ef4444", alpha=0.90, label="Reflected")
        self.scat_hit = self.ax_sat.scatter([], [], [], s=32, color="#facc15", alpha=0.95, marker="*")

        self.nose_arrow = self.ax_sat.quiver(0, 0, 0, 0.4, 0, 0, color="#dc2626", lw=2.2, arrow_length_ratio=0.2)
        self.sun_arrow = self.ax_sat.quiver(0, 0, 0, 0, 0, 0.35, color="#eab308", lw=2.0, arrow_length_ratio=0.22)
        self.b_arrow = self.ax_sat.quiver(0, 0, 0, 0, 0.30, 0, color="#9333ea", lw=1.6, arrow_length_ratio=0.22)

        lim = 0.55
        self.ax_sat.set_xlim(-lim, lim)
        self.ax_sat.set_ylim(-lim, lim)
        self.ax_sat.set_zlim(-lim, lim)
        self.ax_sat.set_box_aspect([1, 1, 1])
        self.ax_sat.view_init(elev=16, azim=-72)
        self.ax_sat.set_xlabel("Wind X (m)", fontsize=8)
        self.ax_sat.set_ylabel("Y (m)", fontsize=8)
        self.ax_sat.set_zlabel("Zenith Z (m)", fontsize=8)
        self.hud_text = self.ax_sat.set_title("", fontsize=9.0, fontweight="bold")
        self.ax_sat.legend(loc="upper left", fontsize=7.5)

        self.banner_text = self.fig.suptitle("", fontsize=9.8, fontweight="bold", y=0.975)

        self._draw_earth_and_orbit()
        self._draw_attitude_panel()
        self._draw_bh_panel()
        self._update_stability_banner()

        # --- Number Input Boxes (including Tumble ||ω₀|| (°/s)) ---
        ax_b_alpha = plt.axes([0.13, 0.145, 0.08, 0.036])
        self.box_alpha = TextBox(ax_b_alpha, "Pitch α₀ (°): ", initial=f"{self.alpha0_deg:.1f}")
        self.box_alpha.on_submit(lambda _t: self._apply_inputs())

        ax_b_tumble = plt.axes([0.31, 0.145, 0.08, 0.036])
        self.box_tumble = TextBox(ax_b_tumble, "Tumble ||ω₀||: ", initial=f"{self.tumble_rate_deg_s:.3f}")
        self.box_tumble.on_submit(lambda _t: self._apply_inputs())

        ax_b_cant = plt.axes([0.49, 0.145, 0.08, 0.036])
        self.box_cant = TextBox(ax_b_cant, "Cant (°): ", initial=f"{self.cant_deg:.1f}")
        self.box_cant.on_submit(lambda _t: self._apply_inputs())

        ax_b_alt = plt.axes([0.13, 0.085, 0.08, 0.036])
        self.box_alt = TextBox(ax_b_alt, "Alt (km): ", initial=f"{self.alt_km:.0f}")
        self.box_alt.on_submit(lambda _t: self._apply_inputs())

        ax_b_orb = plt.axes([0.31, 0.085, 0.08, 0.036])
        self.box_orb = TextBox(ax_b_orb, "Orbits: ", initial=f"{self.orbits:.1f}")
        self.box_orb.on_submit(lambda _t: self._apply_inputs())

        ax_apply = plt.axes([0.44, 0.082, 0.13, 0.042])
        self.btn_apply = Button(ax_apply, "Apply Values")
        self.btn_apply.on_clicked(lambda _e: self._apply_inputs())

        ax_chk = plt.axes([0.585, 0.075, 0.155, 0.105], frameon=False)
        self.chk = CheckButtons(ax_chk, ["Flatley B-H Damper", "SRP + Eclipse"], [self.damper_on, self.srp_on])
        self.chk.on_clicked(self._on_check)

        ax_zoom = plt.axes([0.745, 0.135, 0.10, 0.044])
        self.btn_zoom = Button(ax_zoom, "Zoom ±25°")
        self.btn_zoom.on_clicked(self._on_toggle_zoom)

        ax_play = plt.axes([0.855, 0.135, 0.105, 0.044])
        self.btn_play = Button(ax_play, "Pause/Play")
        self.btn_play.on_clicked(self._on_play_pause)

        ax_rep = plt.axes([0.745, 0.080, 0.10, 0.042])
        self.btn_rep = Button(ax_rep, "Replay (t=0)")
        self.btn_rep.on_clicked(self._on_replay)

        ax_gif = plt.axes([0.855, 0.080, 0.105, 0.042])
        self.btn_gif = Button(ax_gif, "Export GIF")
        self.btn_gif.on_clicked(self._on_export_gif)

    def _update_stability_banner(self):
        info = self.stability_info
        if not info:
            return
        rate_flag = "BELOW SAFE" if info["tumble_rate_deg_s"] <= info["omega_safe_deg_s"] else "ABOVE SAFE"
        self.banner_text.set_text(
            f"{info['status']} | Tumble ||ω₀||={info['tumble_rate_deg_s']:.3f}°/s ({rate_flag}) | "
            f"Safe ≤{info['omega_safe_deg_s']:.2f}°/s (Sep ~{info['omega_sep_deg_s']:.2f}°/s) | "
            f"In ±5°: {info['pct_in_5']:.1f}% | Tail Max AoA: {info['tail_max_aoa']:.1f}°"
        )
        self.banner_text.set_color("#15803d" if info["trapped"] else "#b91c1c")

    def _apply_inputs(self):
        if self.updating_ui:
            return
        try:
            new_alpha = float(self.box_alpha.text)
            new_tumble = max(0.0, float(self.box_tumble.text))
            new_cant = float(self.box_cant.text)
            new_alt = max(150.0, float(self.box_alt.text))
            new_orbits = max(0.1, float(self.box_orb.text))
        except ValueError:
            self.hud_text.set_text("Invalid number entered in box.")
            self.fig.canvas.draw_idle()
            return

        if abs(new_cant - self.cant_deg) > 1e-6:
            self._geometry_overridden = True
        if abs(new_alt - self.alt_km) > 1e-6:
            self._orbit_overridden = True

        self.alpha0_deg = new_alpha
        self.tumble_rate_deg_s = new_tumble
        self.cant_deg = new_cant
        self.alt_km = new_alt
        self.orbits = new_orbits

        self.updating_ui = True
        self.box_alpha.set_val(f"{self.alpha0_deg:.1f}")
        self.box_tumble.set_val(f"{self.tumble_rate_deg_s:.3f}")
        self.box_cant.set_val(f"{self.cant_deg:.1f}")
        self.box_alt.set_val(f"{self.alt_km:.0f}")
        self.box_orb.set_val(f"{self.orbits:.1f}")
        self.updating_ui = False
        self._recompute()

    def _draw_attitude_panel(self):
        ax = self.ax_att
        ax.cla()
        t = self.data["t_min"]
        ax.axhspan(-5.0, 5.0, color="#16a34a", alpha=0.14, label="±5° Target")
        ax.plot(t, self.data["alpha_deg"], color="#2563eb", lw=1.6, label="Pitch α")
        ax.plot(t, self.data["beta_deg"], color="#f59e0b", lw=1.2, alpha=0.85, label="Yaw β")
        ax.plot(t, self.data["aoa_deg"], color="#0f172a", lw=1.0, ls=":", alpha=0.75, label="Total AoA")

        ecl = self.data["eclipse"]
        in_e, t0, lab = False, 0.0, False
        for k in range(len(t)):
            if ecl[k] and not in_e:
                t0, in_e = t[k], True
            elif (not ecl[k] or k == len(t) - 1) and in_e:
                ax.axvspan(t0, t[k], color="#64748b", alpha=0.18, label="Eclipse" if not lab else None)
                lab, in_e = True, False

        self.att_cursor = ax.axvline(t[0], color="#dc2626", lw=1.5)
        ax.set_xlim(0, t[-1])
        if self.zoom_tight:
            ax.set_ylim(-25, 25)
        else:
            ax.set_ylim(-185, 185)
        ax.set_xlabel("Time (min)", fontsize=8.5)
        ax.set_ylabel("Angle (deg)", fontsize=8.5)
        info = self.stability_info
        ax.set_title(
            f"Attitude: {info.get('status', '')} ({info.get('pct_in_5', 0.0):.0f}% in ±5°)",
            fontsize=9.6
        )
        ax.grid(True, alpha=0.28)
        ax.legend(loc="upper right", fontsize=7.5, ncol=3)

    def _draw_bh_panel(self):
        ax = self.ax_bh
        ax.cla()
        bank = self.sim.hyst_bank
        H_env = np.linspace(-40.0, 40.0, 300)
        B_asc = (2.0 * bank.Bs / np.pi) * np.arctan(bank.ks * (H_env - bank.Hc))
        B_desc = (2.0 * bank.Bs / np.pi) * np.arctan(bank.ks * (H_env + bank.Hc))
        ax.plot(H_env, B_asc, "k--", lw=0.9, alpha=0.45, label="HyMu-80 Envelope")
        ax.plot(H_env, B_desc, "k--", lw=0.9, alpha=0.45)

        colors = ["#dc2626", "#2563eb"]
        self.bh_trails = []
        self.bh_dots = []
        for i in range(min(2, bank.n_rods)):
            ln, = ax.plot([], [], color=colors[i], lw=1.4, alpha=0.85, label=f"Rod {i + 1}")
            dt, = ax.plot([], [], "o", color=colors[i], ms=6)
            self.bh_trails.append(ln)
            self.bh_dots.append(dt)

        ax.set_xlim(-42, 42)
        ax.set_ylim(-bank.Bs * 1.12, bank.Bs * 1.12)
        ax.set_xlabel("Magnetic Field H (A/m)", fontsize=8.5)
        ax.set_ylabel("Magnetic Induction B (T)", fontsize=8.5)
        ax.set_title("Live Flatley–Henretty B–H Hysteresis Loops", fontsize=10)
        ax.grid(True, alpha=0.28)
        ax.legend(loc="lower right", fontsize=7.8)

    def _recompute(self):
        try:
            self.data = self.run_sim()
            self._draw_earth_and_orbit()
            self._draw_attitude_panel()
            self._draw_bh_panel()
            self._update_stability_banner()
            self.frame_idx = 0
            self.paused = False
            self._update_frame(0)
            self.fig.canvas.draw_idle()
        except Exception as exc:
            traceback.print_exc()
            self.hud_text.set_text(f"Error: {exc}")
            self.fig.canvas.draw_idle()

    def _on_check(self, label):
        if "Flatley" in label:
            self.damper_on = not self.damper_on
        elif "SRP" in label:
            self.srp_on = not self.srp_on
        self._recompute()

    def _on_toggle_zoom(self, _event):
        self.zoom_tight = not self.zoom_tight
        self.btn_zoom.label.set_text("Full ±185°" if self.zoom_tight else "Zoom ±25°")
        self._draw_attitude_panel()
        self.fig.canvas.draw_idle()

    def _on_play_pause(self, _event):
        self.paused = not self.paused

    def _on_replay(self, _event):
        self.frame_idx = 0
        self.paused = False

    def _on_export_gif(self, _event):
        out = Path("results") / "mission_3d.gif"
        out.parent.mkdir(exist_ok=True)
        print(f"Exporting GIF to {out}...")
        self.frame_idx = 0
        was_paused = self.paused
        self.paused = False
        n_frames = min(140, max(30, len(self.data["t"]) // self.step_skip))
        anim = FuncAnimation(self.fig, self._update_frame, frames=n_frames, interval=50, blit=False)
        anim.save(str(out), writer=PillowWriter(fps=20))
        self.paused = was_paused
        print(f"Saved GIF: {out}")

    def _update_frame(self, _anim_step):
        N = len(self.data["t"])
        k = min(self.frame_idx, N - 1)
        R = self.data["R_b2w"][k]
        com = np.asarray(self.sim.sat.com, dtype=float)

        for poly, p in zip(self.panel_polys, self.sim.sat.panels):
            verts = (R @ (np.asarray(p.vertices_body_frame, dtype=float) - com).T).T
            poly.set_verts([verts])

        self.molecules.step(self.sim.sat, R)
        inc = self.molecules.pos[self.molecules.state == 0]
        ref = self.molecules.pos[self.molecules.state == 1]
        hits = self.molecules.last_hits
        self.scat_inc._offsets3d = (inc[:, 0], inc[:, 1], inc[:, 2]) if len(inc) else ([], [], [])
        self.scat_ref._offsets3d = (ref[:, 0], ref[:, 1], ref[:, 2]) if len(ref) else ([], [], [])
        self.scat_hit._offsets3d = (hits[:, 0], hits[:, 1], hits[:, 2]) if len(hits) else ([], [], [])

        self.nose_arrow.remove()
        nose = R @ np.array([0.42, 0.0, 0.0])
        self.nose_arrow = self.ax_sat.quiver(0, 0, 0, nose[0], nose[1], nose[2],
                                             color="#dc2626", lw=2.2, arrow_length_ratio=0.2)

        self.sun_arrow.remove()
        if not self.data["eclipse"][k]:
            sv = 0.42 * self.data["sun_w"][k]
            self.sun_arrow = self.ax_sat.quiver(0, 0, 0, sv[0], sv[1], sv[2],
                                                color="#eab308", lw=2.0, arrow_length_ratio=0.22)
        else:
            self.sun_arrow = self.ax_sat.quiver(0, 0, 0, 0, 0, 0, alpha=0.0)

        self.b_arrow.remove()
        bv = 0.34 * self.data["B_w"][k]
        self.b_arrow = self.ax_sat.quiver(0, 0, 0, bv[0], bv[1], bv[2],
                                          color="#9333ea", lw=1.6, arrow_length_ratio=0.22)

        rk = self.data["r_km"][k]
        self.sat_orbit_dot.set_data_3d([rk[0]], [rk[1]], [rk[2]])
        self.att_cursor.set_xdata([self.data["t_min"][k], self.data["t_min"][k]])

        for i, (ln, dt) in enumerate(zip(self.bh_trails, self.bh_dots)):
            ln.set_data(self.data["H_rods"][:k + 1, i], self.data["B_rods"][:k + 1, i])
            dt.set_data([self.data["H_rods"][k, i]], [self.data["B_rods"][k, i]])

        ecl_tag = "ECLIPSE" if self.data["eclipse"][k] else "SUNLIT"
        self.hud_text.set_text(
            f"t={self.data['t_min'][k]:5.1f}m [{ecl_tag}] | α={self.data['alpha_deg'][k]:+5.1f}° "
            f"β={self.data['beta_deg'][k]:+5.1f}° | ωx={self.data['w_deg_s'][k, 0]:+4.2f}°/s | "
            f"ρ={self.data['rho'][k]:.1e}"
        )

        if not self.paused:
            self.frame_idx += self.step_skip
            if self.frame_idx >= N:
                self.frame_idx = 0
        return []


def main():
    p = argparse.ArgumentParser(description="Interactive 3D Capture & Tumble-Rate Visualizer.")
    p.add_argument("--sat", default="DefaultSat")
    p.add_argument("--sim", default="DefaultSimulator")
    p.add_argument("--panel-angle", type=float, default=None, help="Override rear panel angles (deg); omit = YAML")
    p.add_argument("--cant", type=float, default=None, help="Override panel cant angle (deg); omit = YAML")
    p.add_argument("--alt", type=float, default=None, help="Override altitude (km); omit = YAML")
    p.add_argument("--inc", type=float, default=None, help="Override inclination (deg); omit = YAML")
    p.add_argument("--solar", default=None, choices=["low", "medium", "high"], help="Override solar level; omit = YAML")
    p.add_argument("--alpha0", type=float, default=10.0)
    p.add_argument("--rate0", type=float, default=0.05)
    p.add_argument("--tumble-rate", type=float, default=None, help="Initial 3D tumble rate ||ω₀|| in deg/s")
    p.add_argument("--orbits", type=float, default=None, help="Override duration in orbits; omit = YAML runtime")
    p.add_argument("--dt", type=float, default=None, help="Override timestep (s); omit = YAML timestep")
    p.add_argument("--speed-ratio", type=float, default=None, help="Override molecule speed ratio; omit = YAML")
    args = p.parse_args()

    app = MissionVisualizer3D(args)
    plt.show()


if __name__ == "__main__":
    main()