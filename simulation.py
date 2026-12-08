from pathlib import Path

import numpy as np
from yaml import safe_load

from spacecraft_body import *
from dynamics_helper_functions import *
from transformation_functions import *
from time import time  # keep after the star-imports so nothing shadows it
from transformation_functions import ECI_to_PEF, PEF_to_ECI, PEF_to_LLA, JD_to_datetime
from atmosphere import AtmosphereModel, SOLAR_ACTIVITY_PRESETS

BASE_DIR = Path(__file__).resolve().parent
RE = 6378137.0                                      # Earth equatorial radius (m)
OMEGA_E_VEC = np.array([0.0, 0.0, 7.2921159e-5])    # Earth rotation vector (rad/s)
MU_0 = 4.0 * np.pi * 1e-7       # Vacuum permeability (H/m)
P_SOLAR = 4.56e-6               # Solar radiation pressure at 1 AU (N/m^2)


def sun_direction_eci(jd: float) -> np.ndarray:
    """Low-precision analytical unit vector from Earth to Sun in ECI (~0.01 deg accuracy)."""
    n = jd - 2451545.0
    L = np.deg2rad((280.460 + 0.9856474 * n) % 360.0)
    g = np.deg2rad((357.528 + 0.9856003 * n) % 360.0)
    lam = L + np.deg2rad(1.915 * np.sin(g) + 0.020 * np.sin(2.0 * g))
    eps = np.deg2rad(23.439 - 0.0000004 * n)
    s = np.array([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)])
    return s / np.linalg.norm(s)


def in_earth_shadow(r_eci: np.ndarray, s_hat_eci: np.ndarray) -> bool:
    """Cylindrical Earth umbra check."""
    proj = float(np.dot(r_eci, s_hat_eci))
    if proj >= 0.0:
        return False
    perp = r_eci - proj * s_hat_eci
    return float(np.linalg.norm(perp)) < RE


class HysteresisRodBank:
    """
    Stateful Flatley-Henretty (1995) B-H hysteresis rod model.
    Tracks magnetic induction B_k (T) for each soft-magnetic rod (e.g., HyMu-80).
    """

    def __init__(self, axes_body: np.ndarray, volume_m3: float = 1.0e-7,
                 Hc: float = 1.59, Br: float = 0.35, Bs: float = 0.73,
                 p: float = 2.0, q0: float = 0.01):
        axes = np.atleast_2d(np.asarray(axes_body, dtype=float))
        self.axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        self.n_rods = len(self.axes)
        self.volume = float(volume_m3)
        self.Hc = float(Hc)              # Coercivity (A/m), ~1.59 A/m for HyMu-80
        self.Br = float(Br)              # Remanence (T)
        self.Bs = float(Bs)              # Saturation induction (T)
        self.p = float(p)                # Loop sharpness exponent
        self.q0 = float(q0)              # Minimum reversal slope factor
        self.ks = (1.0 / self.Hc) * np.tan(0.5 * np.pi * self.Br / self.Bs)
        self.B_rods = np.zeros(self.n_rods, dtype=float)

    def dB_dt(self, B_rods: np.ndarray, B_b: np.ndarray, B_b_dot: np.ndarray) -> np.ndarray:
        """Compute dB/dt for each rod along its body axis."""
        H = (self.axes @ B_b) / MU_0
        H_dot = (self.axes @ B_b_dot) / MU_0
        B_clamped = np.clip(B_rods, -0.999 * self.Bs, 0.999 * self.Bs)

        ang = 0.5 * np.pi * B_clamped / self.Bs
        H_center = np.tan(ang) / self.ks
        dB_dH_lim = (2.0 * self.Bs * self.ks / np.pi) * (np.cos(ang) ** 2)

        # Horizontal distance fraction f in [0, 1] from opposite limiting branch
        H_asc = H_center + self.Hc
        H_desc = H_center - self.Hc
        f = np.where(H_dot >= 0.0, (H - H_desc) / (2.0 * self.Hc), (H_asc - H) / (2.0 * self.Hc))
        f = np.clip(f, 0.0, 1.0)

        slope = (self.q0 + (1.0 - self.q0) * (f ** self.p)) * dB_dH_lim
        return slope * H_dot

    def torque(self, B_rods: np.ndarray, B_b: np.ndarray) -> np.ndarray:
        """Net hysteresis torque tau = m_total x B_b (N*m, body frame)."""
        m_total = np.sum((self.volume / MU_0) * B_rods[:, None] * self.axes, axis=0)
        return np.cross(m_total, B_b)

# Column layout of the arrays returned by run_simulation()
STATE_COLS = ("t, q0, q1, q2, q3, wx, wy, wz, rx, ry, rz, vx, vy, vz (ECI), "
              "flow_x, flow_y, flow_z (air velocity rel. to sat, body frame), rho")
IMPACT_COLS = ("t, tau_aero_x/y/z (body), -(w x Iw)_x/y/z, particles_generated, particles_hit, "
               "tau_gravity_gradient_x/y/z (body)")


class PassiveStabilization:
    """
    Class containing the PassiveStabilization simulator

    Conventions: quaternions are scalar-first and describe BODY -> INERTIAL (quat_to_CTM(q) maps body
    vectors to ECI; use R.T to go ECI -> body). The attribute names *_inertial_to_body are historical.

    :param config: Simulator configuration file name, to be placed in SimulatorConfigs folder
    """

    def __init__(self, config: str = "DefaultSimulator"):
        """Create PassiveStabilization object"""
        self.sat = None
        self.step = 0

        ######## LOAD SIMULATOR SETTINGS ########
        with open(BASE_DIR / "SimulatorConfigs" / f"{config}.yaml", "r") as f:
            settings = safe_load(f)
        sim_settings = settings["simulator_settings"]
        state_init = settings["state"]
        print(f"Loaded simulator settings {settings['simulator_id']}")

        self.dt = sim_settings["timestep"]                       # s
        self.simulation_duration = sim_settings["runtime"]       # s
        self.air_density = sim_settings["atmospheric_density"]   # kg/m^3 (at the initial altitude)
        self.rho_ref = self.air_density
        self.n_particles = sim_settings["particle_number"]
        self.scale_height = sim_settings.get("scale_height", 63e3)  # m
        self.drag_on_orbit = bool(sim_settings.get("drag_on_orbit", False))
        self.use_j2 = bool(sim_settings.get("j2", True))
        self.use_gravity_gradient = bool(sim_settings.get("gravity_gradient", True))
        self.m_residual_b = np.asarray(sim_settings.get("residual_dipole", [0.0, 0.0, 0.0]), dtype=float)
        self.tau_hyst_max = float(sim_settings.get("hysteresis_tau_max", 0.0))   # N*m (0 = pure drag)
        self.w_hyst_sat = float(sim_settings.get("hysteresis_w_sat", 0.01))      # rad/s saturation scale
        # Surface accommodation & FMF refinements
        self.sigma_n = float(sim_settings.get("sigma_n", 0.9))
        self.sigma_t = float(sim_settings.get("sigma_t", 0.9))
        self.v_re = float(sim_settings.get("v_re", 450.0))
        self.speed_ratio = sim_settings.get("speed_ratio", None)   # e.g. 6.0 for thermal spread, None = parallel
        self.secondary_bounce = bool(sim_settings.get("secondary_bounce", False))

        # Solar Radiation Pressure (SRP)
        self.use_srp = bool(sim_settings.get("use_srp", False))
        self.srp_cs = float(sim_settings.get("srp_cs", 0.2))       # specular reflectivity
        self.srp_cd = float(sim_settings.get("srp_cd", 0.2))       # diffuse reflectivity

        # Hysteresis mode: 'tanh' (memoryless) or 'flatley' (stateful B-H rods)
        self.hyst_model = str(sim_settings.get("hysteresis_model", "tanh")).lower()
        rod_cfg = sim_settings.get("hysteresis_rods") or {}
        rod_axes = rod_cfg.get("axes", [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])  # 2 orthogonal transverse rods
        self.hyst_bank = HysteresisRodBank(
            axes_body=rod_axes,
            volume_m3=rod_cfg.get("volume_m3", 1.0e-7),
            Hc=rod_cfg.get("Hc", 1.59),
            Br=rod_cfg.get("Br", 0.35),
            Bs=rod_cfg.get("Bs", 0.73),
        )
        
        if sim_settings["impact_type"] == "elastic" or sim_settings["impact_type"] == 2:
            self.impact_type = 2
        elif sim_settings["impact_type"] == "inelastic" or sim_settings["impact_type"] == 1:
            self.impact_type = 1
        else:
            raise ValueError("Impact type is currently limited to elastic or inelastic")

        ######## LOAD INITIAL STATE ########
        self.julian_day = calendar_to_JD(state_init["date"])
        self.ECI_position, self.ECI_velocity = initialise_state(state_init)
        _, _, self.alt_ref = PEF_to_LLA(ECI_to_PEF(self.ECI_position, self.julian_day))
        self._ECI_to_body_quat, self.omega_ib_b = initialise_rotational_state(
            state_init, self.ECI_position, self.ECI_velocity)

        self.atm_model = AtmosphereModel(
            mode=str(sim_settings.get("atmosphere", "constant")),
            solar_level=str(sim_settings.get("solar_activity", "medium")),
            rho_ref=self.rho_ref,
            alt_ref_m=self.alt_ref,
            scale_height_m=self.scale_height,
        )

        # R must exist BEFORE anything uses it
        self.R_inertial_to_body = quat_to_CTM(self._ECI_to_body_quat)  # body -> inertial

        # 'rotation_rates' in the YAML are relative to LVLH by default: add the orbit rate so that
        # (0,0,0) really means "holding the orbit frame". Otherwise the sat starts with a spurious -n error.
        if str(state_init.get("rotation_rates_frame", "LVLH")).upper() == "LVLH":
            h = np.cross(self.ECI_position, self.ECI_velocity)
            n_orbit = np.linalg.norm(h) / np.linalg.norm(self.ECI_position) ** 2
            self.omega_ib_b = self.omega_ib_b + self.R_inertial_to_body.T @ (n_orbit * h / np.linalg.norm(h))

        ######## PREALLOCATE PARAMETERS ########
        self.com = None
        self.inertia = None
        self.inertia_inv = None
        self.particle_mass = None
        self.plane_area = None
        self.mass = None
        self.aero_table = None
        self.update_flow()  # air-relative velocity (sat does not exist yet; create_cubesat pushes it later)

    def create_cubesat(self, config: str = "DefaultSat"):
        """Generate CubeSat object
        :param config: CubeSat yaml configuration file name
        """
        with open(BASE_DIR / "SatelliteGeometries" / f"{config}.yaml", "r") as f:
            sat_config = safe_load(f)
        self.sat = CubeSat(sat_config)
        self.com = self.sat.com
        self.inertia = self.sat.get_inertia()
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.mass = self.sat.body_mass + sum(p.mass for p in self.sat.panels if not p.body)
        # sampling box in the plane normal to the flow is 2a x 2b
        self.plane_area = 4 * self.sat.max_dist_from_geom_center * self.sat.max_dist_from_long_axis
        self.update_particle_mass()
        self.update_flow()  # now also tells the satellite which way the particles come from

    def run_simulation(self, visualise_timesteps=False, interval: int = 100):
        """Execute simulation
        :param visualise_timesteps: unused (3D visualisation not implemented in this version)
        :return: state history (N x 18, see STATE_COLS) and impact history (N x 12, see IMPACT_COLS)
        """
        start = time()
        time_points = np.arange(0, self.simulation_duration, self.dt)
        state = np.zeros((len(time_points), 18))
        impact_history = np.zeros((len(time_points), 12))
        state[:, 0] = time_points
        impact_history[:, 0] = time_points
        for t_idx, t in enumerate(time_points):
            self.step = t_idx
            state[t_idx, 1:], impact_history[t_idx, 1:] = self.simulate_timestep()
        stop = time()
        print(
            f"Simulation took {round(stop - start, 5)}s for a {self.simulation_duration}s simulation, divided into {len(time_points)} timesteps, "
            f"or {round((stop - start) / len(time_points), 6)} s/step")
        return state, impact_history

    def simulate_timestep(self, visualise_timestep=False, interval=10):
        self.update_atmosphere()
        if self.aero_table is not None:
            F_aero, tau_aero = self.aero_table.evaluate(
                self.v_particle_body_frame, self.omega_ib_b, self.air_density
            )
            n_impacts = 0
            a_drag = (self.R_inertial_to_body @ F_aero / self.mass) if self.drag_on_orbit else None
            tau_gg, gyro = self.integrate_attitude(tau_aero=None)  # evaluated inside RK4 stages
        else:
            self.update_particle_mass()
            if getattr(self, "speed_ratio", None) is not None:
                idx, coords, p_vels = self.sat.generate_thermal_particles(
                    n_particles=self.n_particles, speed_ratio=self.speed_ratio
                )
            else:
                idx, coords, _ = self.sat.generate_impacting_particles(n_particles=self.n_particles)
                p_vels = None
            d_p, d_L, n_impacts = self.calculate_momentum_exchange(
                idx, coords, particle_velocity_vectors=p_vels
            )
            tau_aero = d_L / self.dt
            a_drag = (self.R_inertial_to_body @ (d_p / self.dt) / self.mass) if self.drag_on_orbit else None
            tau_gg, gyro = self.integrate_attitude(tau_aero)

        self.integrate_position(a_extra=a_drag)
        state = np.concatenate((self._ECI_to_body_quat, self.omega_ib_b,
                                self.ECI_position, self.ECI_velocity,
                                self.v_particle_body_frame, [self.air_density]))
        impacts = np.concatenate((tau_aero, -gyro, [self.n_particles, n_impacts], tau_gg))
        return state, impacts

    def calculate_momentum_exchange(self,
                                    impact_panel_indices: list[int] = None,
                                    impact_coordinates: np.ndarray = None,
                                    particle_velocity_vectors: np.ndarray = None,
                                    allow_secondary: bool = True,
                                    particle_weights: np.ndarray = None):
        n_hit = len(impact_panel_indices)
        if n_hit == 0:
            return np.zeros(3), np.zeros(3), 0

        all_panel_normals = np.array([p.body_normal_vector for p in self.sat.panels])
        impact_moment_arms = impact_coordinates - self.com
        if particle_velocity_vectors is None:
            base_velocity = np.tile(self.v_particle_body_frame, (n_hit, 1))
        else:
            base_velocity = np.asarray(particle_velocity_vectors, dtype=float)

        local_velocity = base_velocity - np.cross(self.omega_ib_b, impact_moment_arms)
        panel_normals = all_panel_normals[impact_panel_indices]

        if self.impact_type == 2:
            sigma_n, sigma_t, v_re = 0.0, 0.0, 0.0
        else:
            sigma_n = getattr(self, "sigma_n", 0.9)
            sigma_t = getattr(self, "sigma_t", 0.9)
            v_re = getattr(self, "v_re", 450.0)

        v_dot_n = np.einsum("ij,ij->i", local_velocity, panel_normals)[:, None]
        p_normal = self.particle_mass * v_dot_n * panel_normals
        p_tangential = self.particle_mass * local_velocity - p_normal

        p_transferred = (
            sigma_t * p_tangential
            + (2.0 - sigma_n) * p_normal
            + sigma_n * self.particle_mass * v_re * panel_normals * np.sign(v_dot_n)
        )

        # Compute thermal flux/area weights on primary impacts, or reuse parent weights on 2nd bounce
        weights = particle_weights
        if weights is None and particle_velocity_vectors is not None and getattr(self, "speed_ratio", None) is not None:
            d_hat = self.v_particle_body_frame / max(self.particle_velocity, 1e-12)
            flux_w = np.maximum(base_velocity @ d_hat, 0.0) / max(self.particle_velocity, 1e-12)
            area_scale = getattr(self.sat, "thermal_area_scale", 1.0)
            weights = area_scale * flux_w

        if weights is not None:
            p_transferred = p_transferred * weights[:, None]

        lin_p = np.sum(p_transferred, axis=0)
        ang_L = np.sum(np.cross(impact_moment_arms, p_transferred), axis=0)

        # Optional 2nd bounce on concave tail geometry (weighted by diffuse fraction sigma_n)
        if allow_secondary and getattr(self, "secondary_bounce", False) and sigma_n > 0.0 and v_re > 0.0:
            sec_idx, sec_coords, sec_vel, sec_mask = self.sat.trace_secondary_bounces(
                np.asarray(impact_panel_indices), impact_coordinates, local_velocity, v_re
            )
            if len(sec_idx) > 0:
                sec_w = weights[sec_mask] if weights is not None else None
                dp2, dL2, _ = self.calculate_momentum_exchange(
                    sec_idx, sec_coords, particle_velocity_vectors=sec_vel,
                    allow_secondary=False, particle_weights=sec_w
                )
                lin_p += sigma_n * dp2
                ang_L += sigma_n * dL2

        return lin_p, ang_L, n_hit
    
    def _rates(self, q, w, tau_aero, B_rods=None):
        R = quat_to_CTM(q / np.linalg.norm(q))   # body -> ECI
        r_norm = np.linalg.norm(self.ECI_position)
        r_hat_eci = self.ECI_position / r_norm
        r_hat = R.T @ r_hat_eci

        tau_gg = np.zeros(3)
        if self.use_gravity_gradient:
            tau_gg = 3 * GM / (r_norm ** 3) * np.cross(r_hat, self.inertia @ r_hat)

        if tau_aero is None and self.aero_table is not None:
            flow_b = R.T @ self.v_particle_ECI_frame
            _, tau_aero = self.aero_table.evaluate(flow_b, w, self.air_density)

        # Dipole geomagnetic field B_eci and its orbital time derivative B_eci_dot
        m_hat = np.array([0.0, 0.0, -1.0])
        c_B = 3.12e-5 * (RE / r_norm) ** 3
        m_dot_r = float(np.dot(m_hat, r_hat_eci))
        B_eci = c_B * (3.0 * m_dot_r * r_hat_eci - m_hat)
        B_b = R.T @ B_eci

        m_res = getattr(self, "m_residual_b", np.zeros(3))
        tau_mag = np.cross(m_res, B_b)

        # Hysteresis damping: stateful Flatley-Henretty or memoryless tanh
        tau_damp = np.zeros(3)
        B_rods_dot = None
        if self.hyst_model == "flatley" and B_rods is not None:
            # Time derivative of dipole B_eci from orbital velocity + body rotation
            r_dot_hat = (self.ECI_velocity - np.dot(self.ECI_velocity, r_hat_eci) * r_hat_eci) / r_norm
            r_dot_mag = float(np.dot(self.ECI_velocity, r_hat_eci))
            B_eci_dot = (
                (-3.0 * r_dot_mag / r_norm) * B_eci
                + 3.0 * c_B * (np.dot(m_hat, r_dot_hat) * r_hat_eci + m_dot_r * r_dot_hat)
            )
            B_b_dot = R.T @ B_eci_dot - np.cross(w, B_b)
            B_rods_dot = self.hyst_bank.dB_dt(B_rods, B_b, B_b_dot)
            tau_damp = self.hyst_bank.torque(B_rods, B_b)
        elif self.tau_hyst_max > 0.0:
            b_hat = B_b / np.linalg.norm(B_b)
            w_perp = w - np.dot(w, b_hat) * b_hat
            w_perp_mag = np.linalg.norm(w_perp)
            if w_perp_mag > 1e-12:
                tau_mag_hyst = self.tau_hyst_max * np.tanh(w_perp_mag / self.w_hyst_sat)
                tau_damp = -tau_mag_hyst * (w_perp / w_perp_mag)

        jd_now = self.julian_day + (self.step * self.dt) / 86400.0
        tau_srp = self.compute_srp_torque(R, jd_now)

        w_dot = self.inertia_inv @ (
            tau_aero + tau_gg + tau_mag + tau_damp + tau_srp - np.cross(w, self.inertia @ w)
        )
        q_dot = 0.5 * quat_multiply(q, np.concatenate(([0.0], w)))
        return q_dot, w_dot, tau_gg, B_rods_dot

    def integrate_attitude(self, tau_aero):
        """RK4 attitude (and optional Flatley-Henretty B_rods) integration."""
        q, w, h = self._ECI_to_body_quat, self.omega_ib_b, self.dt
        use_flatley = (self.hyst_model == "flatley")
        B0 = self.hyst_bank.B_rods.copy() if use_flatley else None

        k1q, k1w, tau_gg, k1B = self._rates(q, w, tau_aero, B0)
        k2q, k2w, _, k2B = self._rates(
            q + 0.5 * h * k1q, w + 0.5 * h * k1w, tau_aero,
            (B0 + 0.5 * h * k1B) if use_flatley else None
        )
        k3q, k3w, _, k3B = self._rates(
            q + 0.5 * h * k2q, w + 0.5 * h * k2w, tau_aero,
            (B0 + 0.5 * h * k2B) if use_flatley else None
        )
        k4q, k4w, _, k4B = self._rates(
            q + h * k3q, w + h * k3w, tau_aero,
            (B0 + h * k3B) if use_flatley else None
        )

        q_new = q + (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        self.omega_ib_b = w + (h / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
        if use_flatley:
            B_new = B0 + (h / 6.0) * (k1B + 2.0 * k2B + 2.0 * k3B + k4B)
            self.hyst_bank.B_rods = np.clip(B_new, -0.999 * self.hyst_bank.Bs, 0.999 * self.hyst_bank.Bs)

        self._set_attitude(q_new / np.linalg.norm(q_new))
        return tau_gg, np.cross(w, self.inertia @ w)

    
    def integrate_position(self, a_extra=None):
        """Integrate position/velocity with RK4. a_extra: extra acceleration in ECI (e.g. drag), m/s^2."""
        a_extra = np.zeros(3) if a_extra is None else a_extra
        g = lambda r: gravitation_acceleration_ECI(r, self.use_j2) + a_extra
        r, v, h = self.ECI_position, self.ECI_velocity, self.dt
        k1r, k1v = v, g(r)
        k2r, k2v = v + h * k1v / 2, g(r + h * k1r / 2)
        k3r, k3v = v + h * k2v / 2, g(r + h * k2r / 2)
        k4r, k4v = v + h * k3v, g(r + h * k3r)
        self.ECI_position = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        self.ECI_velocity = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        self.update_flow()

    def update_flow(self):
        """Recompute air-relative flow (rotating atmosphere) in ECI and body frames and tell the satellite."""
        v_rel = self.ECI_velocity - np.cross(OMEGA_E_VEC, self.ECI_position)
        self.particle_velocity = np.linalg.norm(v_rel)
        self.v_particle_ECI_frame = -v_rel
        self.v_particle_body_frame = self.R_inertial_to_body.T @ self.v_particle_ECI_frame
        if self.sat is not None:
            self.sat.set_flow_direction(self.v_particle_body_frame)

    def update_particle_mass(self):
        self.particle_mass = (self.plane_area * self.particle_velocity * self.dt * self.air_density) / self.n_particles

    def set_solar_activity(self, level: str = "medium", f107: float = None, f107a: float = None, ap: float = None):
        """Configure solar/geomagnetic indices ('low', 'medium', 'high', or explicit F10.7/Ap)."""
        self.atm_model.set_solar_activity(level, f107=f107, f107a=f107a, ap=ap)

    def get_geodetic_lla(self):
        """Return current WGS-84 (lat_rad, lon_rad, alt_m)."""
        jd_now = self.julian_day + (self.step * self.dt) / 86400.0
        pef_pos = ECI_to_PEF(self.ECI_position, jd_now)
        return PEF_to_LLA(pef_pos), jd_now

    def update_atmosphere(self):
        """Refresh air density via AtmosphereModel (bypasses fixed-altitude cache if drag_on_orbit=True)."""
        t_s = self.step * self.dt
        jd_now = self.julian_day + t_s / 86400.0
        self.air_density = self.atm_model.get_density(
            t_s, self.ECI_position, jd_now, use_cache=not self.drag_on_orbit
        )

    def _set_attitude(self, q):
        self._ECI_to_body_quat = q
        self.R_inertial_to_body = quat_to_CTM(q)

    def _save_flow_state(self):
        return dict(n=self.n_particles, omega=self.omega_ib_b.copy(),
                    v_body=np.array(self.v_particle_body_frame, float), V=self.particle_velocity,
                    m=self.particle_mass, sat_flow=np.array(self.sat.particle_velocity_vector_b, float))

    def _restore_flow_state(self, st):
        self.n_particles, self.omega_ib_b = st["n"], st["omega"]
        self.v_particle_body_frame, self.particle_velocity = st["v_body"], st["V"]
        self.particle_mass = st["m"]
        self.sat.set_flow_direction(st["sat_flow"])

    def aero_force_torque(self, flow_body: np.ndarray, omega: np.ndarray = None, n_particles: int = None):
        """Compute aerodynamic (force, torque) in body frame for a given body-frame air velocity.
        Leaves the simulator state (flow, particle mass, rates) exactly as it found it."""
        st = self._save_flow_state()
        try:
            if n_particles is not None:
                self.n_particles = n_particles
            self.omega_ib_b = np.zeros(3) if omega is None else np.asarray(omega, dtype=float)
            self.v_particle_body_frame = np.asarray(flow_body, dtype=float)
            self.particle_velocity = np.linalg.norm(self.v_particle_body_frame)
            self.sat.set_flow_direction(self.v_particle_body_frame)
            self.update_particle_mass()

            if getattr(self, "speed_ratio", None) is not None:
                panel_idx, coords, p_vels = self.sat.generate_thermal_particles(
                    n_particles=self.n_particles, speed_ratio=self.speed_ratio
                )
            else:
                panel_idx, coords, _ = self.sat.generate_impacting_particles(n_particles=self.n_particles)
                p_vels = None
            d_p, d_L, _ = self.calculate_momentum_exchange(
                panel_idx, coords, particle_velocity_vectors=p_vels
            )
            return d_p / self.dt, d_L / self.dt
        finally:
            self._restore_flow_state(st)

    def aero_torque(self, flow_body: np.ndarray, omega: np.ndarray = None, n_particles: int = None):
        _, tau = self.aero_force_torque(flow_body, omega=omega, n_particles=n_particles)
        return tau

    def load_aero_table(self, filepath: str):
        """Attach a precomputed AeroTable to bypass per-step Monte Carlo."""
        from aero_table import AeroTable
        self.aero_table = AeroTable.load(filepath)
        self.aero_table.check_compatible(self)

    def compute_srp_torque(self, R_b2i: np.ndarray, jd_now: float) -> np.ndarray:
        """Compute Solar Radiation Pressure torque (N*m, body frame) with cylindrical Earth eclipse."""
        if not self.use_srp or self.sat is None:
            return np.zeros(3)
        s_hat_eci = sun_direction_eci(jd_now)
        if in_earth_shadow(self.ECI_position, s_hat_eci):
            return np.zeros(3)

        s_b = R_b2i.T @ s_hat_eci  # unit vector toward Sun in body frame
        tau_srp = np.zeros(3)
        for idx, p in enumerate(self.sat.panels):
            n = p.body_normal_vector
            cos_th = float(np.dot(n, s_b))
            if p.body:
                if cos_th <= 0.0:
                    continue
                n_eff = n
            else:
                if abs(cos_th) < 1e-12:
                    continue
                n_eff = n if cos_th > 0.0 else -n
                cos_th = abs(cos_th)

            # Compute quad panel area from its 4 corner vertices
            v = np.asarray(getattr(p, "vertices", self.sat.panel_vertices[idx]), dtype=float)
            area = 0.5 * (
                np.linalg.norm(np.cross(v[1] - v[0], v[2] - v[0]))
                + np.linalg.norm(np.cross(v[2] - v[0], v[3] - v[0]))
            )

            F_srp = -P_SOLAR * area * cos_th * (
                (1.0 - self.srp_cs) * s_b
                + 2.0 * (self.srp_cs * cos_th + self.srp_cd / 3.0) * n_eff
            )
            r_arm = p.panel_center_body_frame - self.com
            tau_srp += np.cross(r_arm, F_srp)
        return tau_srp
    @property
    def inertial_to_body_quat(self):
        return self._ECI_to_body_quat

    @inertial_to_body_quat.setter
    def inertial_to_body_quat(self, new_quaternion_attitude):
        """Redefines satellite attitude and updates everything that depends on it."""
        self._set_attitude(new_quaternion_attitude)
        self.update_flow()

    def set_panel_angles(self, panel_angles: np.ndarray):
        """Sets new panel angles for rear panels and syncs mass, CoM, inertia, and sampling box."""
        self.sat.panel_angles = panel_angles
        self.com = self.sat.com
        self.inertia = self.sat.get_inertia()
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.mass = self.sat.body_mass + sum(p.mass for p in self.sat.panels if not p.body)
        self.plane_area = 4 * self.sat.max_dist_from_geom_center * self.sat.max_dist_from_long_axis
        self.update_particle_mass()