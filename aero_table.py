import warnings

import numpy as np


class AeroTable:
    """
    2D lookup table of normalized aerodynamic force and torque coefficients over (alpha, beta),
    plus linear rate-damping coefficients C_damp = d(C_tau)/d(omega * L_ref / V).

    Normalization:
        F   = q_inf * A_ref * C_F(alpha, beta)
        tau = q_inf * A_ref * L_ref * (C_tau(alpha, beta) + C_damp * (omega * L_ref / V))
    where q_inf = 0.5 * rho * V^2.

    `meta` holds provenance (panel angles, CoM, inertia, particle counts, seed, impact model) so a table
    can be checked against the geometry it is later used with (see `check_compatible`).
    """

    def __init__(self, alphas_rad, betas_rad, C_F, C_tau, C_damp, A_ref, L_ref, meta=None):
        self.alphas = np.asarray(alphas_rad, dtype=float)
        self.betas = np.asarray(betas_rad, dtype=float)
        self.C_F = np.asarray(C_F, dtype=float)
        self.C_tau = np.asarray(C_tau, dtype=float)
        self.C_damp = np.asarray(C_damp, dtype=float)
        self.A_ref = float(A_ref)
        self.L_ref = float(L_ref)
        self.meta = {} if meta is None else dict(meta)

    # ------------------------------------------------------------------ interpolation / evaluation
    @staticmethod
    def _interp2d(grid_x, grid_y, values, x, y):
        """Fast bilinear interpolation on a rectilinear 2D grid (pure NumPy)."""
        x = np.clip(x, grid_x[0], grid_x[-1])
        y = np.clip(y, grid_y[0], grid_y[-1])

        ix = np.searchsorted(grid_x, x) - 1
        iy = np.searchsorted(grid_y, y) - 1
        ix = np.clip(ix, 0, len(grid_x) - 2)
        iy = np.clip(iy, 0, len(grid_y) - 2)

        tx = (x - grid_x[ix]) / (grid_x[ix + 1] - grid_x[ix])
        ty = (y - grid_y[iy]) / (grid_y[iy + 1] - grid_y[iy])

        v00 = values[ix, iy]
        v10 = values[ix + 1, iy]
        v01 = values[ix, iy + 1]
        v11 = values[ix + 1, iy + 1]
        return ((1 - tx) * (1 - ty) * v00 +
                tx * (1 - ty) * v10 +
                (1 - tx) * ty * v01 +
                tx * ty * v11)

    def evaluate(self, flow_body: np.ndarray, omega_b: np.ndarray, rho: float):
        """Return (F_body, tau_body) in N and N·m for a given body-frame air velocity and rate."""
        V = np.linalg.norm(flow_body)
        if V < 1e-9 or rho <= 0.0:
            return np.zeros(3), np.zeros(3)

        v_in = -flow_body
        alpha = np.arctan2(v_in[2], v_in[0])
        beta = np.arctan2(v_in[1], np.hypot(v_in[0], v_in[2]))

        q_inf = 0.5 * rho * V**2
        cf = self._interp2d(self.alphas, self.betas, self.C_F, alpha, beta)
        ctau = self._interp2d(self.alphas, self.betas, self.C_tau, alpha, beta)
        ctau_damp = self.C_damp * (omega_b * self.L_ref / V)

        F_body = q_inf * self.A_ref * cf
        tau_body = q_inf * self.A_ref * self.L_ref * (ctau + ctau_damp)
        return F_body, tau_body

    # ------------------------------------------------------------------ noise reduction
    def symmetrize(self, mirror_y: bool = True, mirror_z: bool = True):
        """Average the table with its mirror images (returns a NEW table, ~2x less noise per mirror).

        Only valid for a geometry that is mirror-symmetric about the x-z plane (y -> -y, needs left/right panels
        equal) and/or the x-y plane (z -> -z, needs upper/lower panels equal), with the CoM on the x axis.
        Under a reflection forces transform as vectors and torques as pseudovectors:
            z -> -z : alpha -> -alpha,  F -> (Fx, Fy, -Fz),  tau -> (-tx, -ty,  tz)
            y -> -y : beta  -> -beta,   F -> (Fx, -Fy, Fz),  tau -> (-tx,  ty, -tz)
        """
        if not (np.allclose(self.alphas, -self.alphas[::-1]) and np.allclose(self.betas, -self.betas[::-1])):
            raise ValueError("symmetrize() needs alpha and beta grids that are symmetric about 0")
        CF, Ct = self.C_F.copy(), self.C_tau.copy()
        if mirror_z:
            CF = 0.5 * (CF + CF[::-1, :, :] * np.array([1, 1, -1]))
            Ct = 0.5 * (Ct + Ct[::-1, :, :] * np.array([-1, -1, 1]))
        if mirror_y:
            CF = 0.5 * (CF + CF[:, ::-1, :] * np.array([1, -1, 1]))
            Ct = 0.5 * (Ct + Ct[:, ::-1, :] * np.array([-1, 1, -1]))
        meta = dict(self.meta)
        meta["symmetrized"] = np.array([int(mirror_y), int(mirror_z)])
        return AeroTable(self.alphas, self.betas, CF, Ct, self.C_damp, self.A_ref, self.L_ref, meta)

    # ------------------------------------------------------------------ derived quantities (use these everywhere)
    def slope(self, component: int, axis: str = "alpha", window_deg: float = 10.0, orders=(1, 3, 5)):
        """Small-angle slope dC_tau[component]/d(angle) [per rad] from an ODD polynomial least-squares fit.

        axis='alpha': slice at beta ~ 0.   axis='beta': slice at alpha ~ 0.
        Fitting an odd polynomial over the whole window averages out MC noise, unlike a 2-point difference.
        """
        if axis == "alpha":
            x = self.alphas
            y = self.C_tau[:, np.argmin(np.abs(self.betas)), component]
        elif axis == "beta":
            x = self.betas
            y = self.C_tau[np.argmin(np.abs(self.alphas)), :, component]
        else:
            raise ValueError("axis must be 'alpha' or 'beta'")
        m = np.abs(np.rad2deg(x)) <= window_deg
        if m.sum() < len(orders) + 1:
            raise ValueError("too few grid points inside the fit window")
        X = np.stack([x[m] ** k for k in orders], axis=1)
        coef, *_ = np.linalg.lstsq(X, y[m], rcond=None)
        return float(coef[0])

    def pitch_stiffness(self, q_inf: float, window_deg: float = 10.0):
        """k_y = -q A L dC_tau_y/dalpha  [N m / rad] (positive = restoring)."""
        return -self.slope(1, "alpha", window_deg) * q_inf * self.A_ref * self.L_ref

    def yaw_stiffness(self, q_inf: float, window_deg: float = 10.0):
        """k_z = +q A L dC_tau_z/dbeta  [N m / rad] (positive = restoring for table's beta convention)."""
        return self.slope(2, "beta", window_deg) * q_inf * self.A_ref * self.L_ref

    def potential_well(self, beta_deg: float = 0.0, n: int = 721):
        """Normalized potential U(alpha)/(q A L) [rad] at fixed beta on a uniform alpha grid in [-pi, pi].

        U = -integral(C_tau_y dalpha) via the trapezoid rule, using the odd part of C_tau_y (removes MC asymmetry)
        and set to 0 at alpha = 0. Multiply by q*A_ref*L_ref to get Joules.
        Returns (alpha_rad, U). U.max() is the barrier height for the pendulum-like pitch problem.
        """
        a = np.linspace(-np.pi, np.pi, n)
        ib = np.argmin(np.abs(self.betas - np.deg2rad(beta_deg)))
        tau = np.interp(a, self.alphas, self.C_tau[:, ib, 1])
        tau = 0.5 * (tau - tau[::-1])  # odd part
        U = -np.concatenate([[0.0], np.cumsum(0.5 * (tau[1:] + tau[:-1]) * np.diff(a))])
        U -= np.interp(0.0, a, U)
        return a, U

    # ------------------------------------------------------------------ provenance
    def check_compatible(self, sim, rtol: float = 1e-6):
        """Warn if this table was built for a different geometry or FMF model than `sim` currently has."""
        if not self.meta:
            warnings.warn("AeroTable has no provenance metadata (old file); geometry match cannot be verified.")
            return False
        cur = geometry_meta(sim)
        ok = True
        for key in ("panel_angles_deg", "panel_cant_deg", "com", "inertia"):
            if key not in self.meta or not np.allclose(self.meta[key], cur[key], rtol=rtol, atol=1e-9):
                warnings.warn(f"AeroTable '{key}' differs from the simulator's current geometry.")
                ok = False
        for key in ("impact_type", "secondary_bounce"):
            if key not in self.meta or int(self.meta[key]) != int(cur[key]):
                warnings.warn(f"AeroTable '{key}' differs from the simulator's current settings.")
                ok = False
        for key in ("sigma_n", "sigma_t", "v_re", "speed_ratio"):
            if key not in self.meta or not np.isclose(float(self.meta[key]), float(cur[key]), rtol=1e-4, atol=1e-6):
                warnings.warn(f"AeroTable '{key}' differs from the simulator's current FMF settings.")
                ok = False
        if not np.isclose(self.A_ref, sim.sat.y_width * sim.sat.z_width) or not np.isclose(self.L_ref, sim.sat.x_len):
            warnings.warn("AeroTable A_ref/L_ref differ from the satellite's.")
            ok = False
        return ok

    def save(self, filepath: str):
        extra = {f"meta_{k}": np.asarray(v) for k, v in self.meta.items()}
        np.savez(
            filepath,
            alphas=self.alphas,
            betas=self.betas,
            C_F=self.C_F,
            C_tau=self.C_tau,
            C_damp=self.C_damp,
            A_ref=self.A_ref,
            L_ref=self.L_ref,
            **extra,
        )

    @classmethod
    def load(cls, filepath: str):
        d = np.load(filepath)
        meta = {k[5:]: d[k] for k in d.files if k.startswith("meta_")}
        return cls(d["alphas"], d["betas"], d["C_F"], d["C_tau"],
                   d["C_damp"], float(d["A_ref"]), float(d["L_ref"]), meta)


def geometry_meta(sim) -> dict:
    sr = getattr(sim, "speed_ratio", None)
    return dict(
        panel_angles_deg=np.rad2deg(np.asarray(sim.sat.panel_angles, float)),
        panel_cant_deg=np.asarray(getattr(sim.sat, "panel_cant_angles", np.zeros(4)), float),
        com=np.asarray(sim.sat.com, float),
        inertia=np.asarray(sim.sat.get_inertia(), float),
        impact_type=int(sim.impact_type),
        sigma_n=float(getattr(sim, "sigma_n", 0.9)),
        sigma_t=float(getattr(sim, "sigma_t", 0.9)),
        v_re=float(getattr(sim, "v_re", 450.0)),
        speed_ratio=-1.0 if sr is None else float(sr),
        secondary_bounce=int(bool(getattr(sim, "secondary_bounce", False))),
    )


def _default_grids():
    alphas_deg = np.unique(np.concatenate([
        np.linspace(-180, -10, 35),
        np.linspace(-10, 10, 21),
        np.linspace(10, 180, 35),
    ]))
    betas_deg = np.unique(np.concatenate([
        np.linspace(-90, -10, 17),
        np.linspace(-10, 10, 21),
        np.linspace(10, 90, 17),
    ]))
    return alphas_deg, betas_deg


def build_aero_table(sim,
                     alphas_deg=None,
                     betas_deg=None,
                     n_particles: int = 20000,
                     n_particles_fine: int = 100000,
                     fine_window_deg: float = 15.0,
                     n_particles_damp: int = 200000,
                     omega_test: float = 0.5,
                     seed: int = 12345,
                     symmetrize: bool = False):
    """Build an AeroTable by sweeping (alpha, beta) with MC and measuring rate damping at (0, 0).

    Noise control:
      * Common random numbers: the RNG is re-seeded with `seed` at every node, so every (alpha, beta) uses the SAME
        random sample. Errors then vary smoothly between neighbours, which is what matters for slopes/stiffness.
      * Nodes with |alpha|,|beta| <= fine_window_deg (where stiffness is extracted) use n_particles_fine.
      * symmetrize=True additionally mirror-averages the table (only for mirror-symmetric geometries).
    """
    d_a, d_b = _default_grids()
    alphas_deg = d_a if alphas_deg is None else np.asarray(alphas_deg, float)
    betas_deg = d_b if betas_deg is None else np.asarray(betas_deg, float)

    alphas_rad = np.deg2rad(alphas_deg)
    betas_rad = np.deg2rad(betas_deg)

    V = sim.particle_velocity
    rho = sim.air_density
    q_inf = 0.5 * rho * V**2
    A_ref = sim.sat.y_width * sim.sat.z_width
    L_ref = sim.sat.x_len

    C_F = np.zeros((len(alphas_rad), len(betas_rad), 3))
    C_tau = np.zeros((len(alphas_rad), len(betas_rad), 3))

    rng_state = np.random.get_state()  # restore the global RNG afterwards
    print(f"Building {len(alphas_rad)}x{len(betas_rad)} aero table "
          f"({n_particles} particles/pt, {n_particles_fine} within +/-{fine_window_deg} deg, seed={seed})...")
    try:
        for i, a in enumerate(alphas_rad):
            for j, b in enumerate(betas_rad):
                flow_body = V * np.array([
                    -np.cos(a) * np.cos(b),
                    -np.sin(b),
                    -np.sin(a) * np.cos(b),
                ])
                fine = abs(alphas_deg[i]) <= fine_window_deg and abs(betas_deg[j]) <= fine_window_deg
                n = n_particles_fine if fine else n_particles
                np.random.seed(seed)  # common random numbers
                F, tau = sim.aero_force_torque(flow_body, omega=np.zeros(3), n_particles=n)
                C_F[i, j] = F / (q_inf * A_ref)
                C_tau[i, j] = tau / (q_inf * A_ref * L_ref)

        # Measure aerodynamic rate damping at alpha = 0, beta = 0 (same particles for +omega and -omega)
        print(f"Measuring aerodynamic rate damping with omega_test = +/-{omega_test} rad/s...")
        flow_0 = np.array([-V, 0.0, 0.0])
        st = sim._save_flow_state()
        try:
            sim.n_particles = n_particles_damp
            sim.v_particle_body_frame = flow_0
            sim.particle_velocity = V
            sim.sat.set_flow_direction(flow_0)
            sim.update_particle_mass()
            if getattr(sim, "speed_ratio", None) is not None:
                rng_damp = np.random.default_rng(seed)
                panel_idx, coords, p_vels = sim.sat.generate_thermal_particles(
                    n_particles=n_particles_damp, speed_ratio=sim.speed_ratio, rng=rng_damp
                )
            else:
                np.random.seed(seed)
                panel_idx, coords, _ = sim.sat.generate_impacting_particles(n_particles=n_particles_damp)
                p_vels = None

            C_damp = np.zeros(3)
            for axis in range(3):
                w_plus = np.zeros(3)
                w_plus[axis] = omega_test
                sim.omega_ib_b = w_plus
                _, dL_plus, _ = sim.calculate_momentum_exchange(
                    panel_idx, coords, particle_velocity_vectors=p_vels
                )
                sim.omega_ib_b = -w_plus
                _, dL_minus, _ = sim.calculate_momentum_exchange(
                    panel_idx, coords, particle_velocity_vectors=p_vels
                )

                dtau_domega = ((dL_plus[axis] - dL_minus[axis]) / sim.dt) / (2.0 * omega_test)
                C_damp[axis] = dtau_domega / (q_inf * A_ref * L_ref**2 / V)
        finally:
            sim._restore_flow_state(st)
    finally:
        np.random.set_state(rng_state)

    meta = geometry_meta(sim)
    meta.update(n_particles=n_particles, n_particles_fine=n_particles_fine, fine_window_deg=fine_window_deg,
                n_particles_damp=n_particles_damp, seed=seed, omega_test=omega_test)
    table = AeroTable(alphas_rad, betas_rad, C_F, C_tau, C_damp, A_ref, L_ref, meta)
    if symmetrize:
        pa = np.asarray(sim.sat.panel_angles)
        if not (np.isclose(pa[0], pa[1]) and np.isclose(pa[2], pa[3]) and abs(sim.sat.com[1]) < 1e-9
                and abs(sim.sat.com[2]) < 1e-9):
            raise ValueError("symmetrize=True requires left==right and upper==lower panel angles and CoM on the x axis")
        table = table.symmetrize(mirror_y=True, mirror_z=True)
    return table


if __name__ == "__main__":
    from simulation import PassiveStabilization

    sim = PassiveStabilization("DefaultSimulator")
    sim.create_cubesat("DefaultSat")

    table = build_aero_table(sim, n_particles=20000, n_particles_fine=100000, n_particles_damp=200000,
                             seed=12345, symmetrize=False)
    table.save("default_aero.npz")
    print("Saved default_aero.npz")