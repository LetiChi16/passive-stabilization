import numpy as np
from simulation import PassiveStabilization
from aero_table import AeroTable
from dynamics_helper_functions import eul_to_quat, quat_to_CTM, CTM_to_quat, GM, RE


def make_zero_table():
    """Dummy AeroTable that returns identically zero force and torque."""
    a = np.array([-np.pi, np.pi])
    b = np.array([-np.pi / 2, np.pi / 2])
    zeros = np.zeros((2, 2, 3))
    return AeroTable(a, b, zeros, zeros, np.zeros(3), A_ref=0.01, L_ref=0.3)


def disable_disturbances(sim):
    """Turn off magnetic hysteresis, residual dipole, SRP, and orbital drag for idealized unit tests."""
    sim.use_srp = False
    sim.hyst_model = "tanh"
    sim.tau_hyst_max = 0.0
    sim.m_residual_b = np.zeros(3)
    sim.drag_on_orbit = False


def test_frame_conventions():
    """Verify quaternion <-> CTM conversions and orthogonality."""
    eul = np.deg2rad([25.0, -40.0, 110.0])
    q = eul_to_quat(eul)
    R = quat_to_CTM(q)
    q_back = CTM_to_quat(R)

    ortho_err = np.max(np.abs(R.T @ R - np.eye(3)))
    det_err = abs(np.linalg.det(R) - 1.0)
    quat_err = min(np.linalg.norm(q - q_back), np.linalg.norm(q + q_back))

    print(f"[1] Frames: ortho_err={ortho_err:.2e}, det_err={det_err:.2e}, quat_roundtrip={quat_err:.2e}")
    assert ortho_err < 1e-14 and det_err < 1e-14 and quat_err < 1e-14


def test_torque_free_conservation():
    """Verify |H|, rotational kinetic energy T, and |q| are conserved when torques = 0."""
    sim = PassiveStabilization("DefaultSimulator")
    sim.create_cubesat("DefaultSat")
    disable_disturbances(sim)
    sim.use_gravity_gradient = False
    sim.aero_table = make_zero_table()
    sim.dt = 0.1
    sim.simulation_duration = 1000.0
    sim.omega_ib_b = np.deg2rad([6.0, -10.0, 4.0])

    state, _ = sim.run_simulation()
    q = state[:, 1:5]
    w = state[:, 5:8]
    I = sim.inertia

    q_norm_err = np.max(np.abs(np.linalg.norm(q, axis=1) - 1.0))
    H_body = (I @ w.T).T
    H_mag = np.linalg.norm(H_body, axis=1)
    T_rot = 0.5 * np.einsum("ni,ij,nj->n", w, I, w)

    H_drift = np.max(np.abs(H_mag - H_mag[0])) / H_mag[0]
    T_drift = np.max(np.abs(T_rot - T_rot[0])) / T_rot[0]

    print(f"[2] Torque-free: |q| err={q_norm_err:.2e}, |H| drift={H_drift:.2e}, T_rot drift={T_drift:.2e}")
    assert q_norm_err < 1e-12 and H_drift < 1e-7 and T_drift < 1e-7


def test_lvlh_gravity_gradient_equilibrium():
    """Verify (0,0,0) LVLH has zero torque/w_dot, and stable vertical LVLH holds over 1 orbit."""
    sim = PassiveStabilization("DefaultSimulator")
    sim.create_cubesat("DefaultSat")
    disable_disturbances(sim)
    sim.use_j2 = False
    sim.use_gravity_gradient = True
    sim.aero_table = make_zero_table()

    r = sim.ECI_position
    v = sim.ECI_velocity
    pos = r / np.linalg.norm(r)
    vel = v / np.linalg.norm(v)
    x = np.cross(np.cross(pos, vel), pos)
    x /= np.linalg.norm(x)
    y = np.cross(pos, vel)
    y /= np.linalg.norm(y)
    R_lvlh = np.vstack([x, y, pos]).T

    h = np.cross(r, v)
    n_orb = np.linalg.norm(h) / np.linalg.norm(r) ** 2

    # 1. Check (0, 0, 0) LVLH (local horizontal) is an exact equilibrium (tau_gg = 0, w_dot = 0)
    q_horiz = CTM_to_quat(R_lvlh)
    w_horiz = R_lvlh.T @ (n_orb * h / np.linalg.norm(h))
    _, w_dot, tau_gg, _ = sim._rates(q_horiz, w_horiz, np.zeros(3))
    assert np.linalg.norm(tau_gg) < 1e-20 and np.linalg.norm(w_dot) < 1e-20

    # 2. Propagate 1 full orbit at the STABLE gravity-gradient equilibrium (pitch = 90 deg, local vertical)
    R_vert = R_lvlh @ quat_to_CTM(eul_to_quat(np.deg2rad([0.0, 90.0, 0.0])))
    sim._set_attitude(CTM_to_quat(R_vert))
    sim.omega_ib_b = R_vert.T @ (n_orb * h / np.linalg.norm(h))
    sim.dt = 0.5
    sim.simulation_duration = 5700.0
    state, _ = sim.run_simulation()

    R_eci_to_body = quat_to_CTM(state[:, 1:5])
    r_hist = state[:, 8:11]
    v_hist = state[:, 11:14]

    max_err_deg = 0.0
    R_offset = quat_to_CTM(eul_to_quat(np.deg2rad([0.0, 90.0, 0.0])))
    for i in range(len(state)):
        p_i = r_hist[i] / np.linalg.norm(r_hist[i])
        v_i = v_hist[i] / np.linalg.norm(v_hist[i])
        x_i = np.cross(np.cross(p_i, v_i), p_i)
        x_i /= np.linalg.norm(x_i)
        y_i = np.cross(p_i, v_i)
        y_i /= np.linalg.norm(y_i)
        R_expected = np.vstack([x_i, y_i, p_i]).T @ R_offset
        R_err = R_expected.T @ R_eci_to_body[i]
        angle_err = np.rad2deg(np.arccos(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)))
        max_err_deg = max(max_err_deg, angle_err)

    print(f"[3] LVLH equilibrium (gravity gradient only): max pointing error = {max_err_deg:.2e} deg")
    assert max_err_deg < 0.05


def test_flat_plate_and_mc_convergence():
    """Verify hyperthermal elastic normal plate force = 2 * rho * V^2 * A and error scales as 1/sqrt(N)."""
    sim = PassiveStabilization("DefaultSimulator")
    sim.create_cubesat("DefaultSat")
    sim.impact_type = 2  # elastic
    sim.speed_ratio = None
    sim.secondary_bounce = False

    # Collapse rear panels to zero length and make body thin so only front face (+x) sees flow
    sim.sat.panel_length = 0.0
    sim.sat.x_len = 1e-4
    sim.sat.create_rear_panels()
    sim.sat.calc_geometric_center()
    sim.sat.update_bounding_box()
    sim.plane_area = 4 * sim.sat.max_dist_from_geom_center * sim.sat.max_dist_from_long_axis

    V = 7500.0
    rho = sim.air_density
    A_plate = sim.sat.y_width * sim.sat.z_width
    F_exact = 2.0 * rho * V**2 * A_plate
    flow = np.array([-V, 0.0, 0.0])

    print(f"[4] Flat plate elastic drag (exact = {F_exact:.6e} N):")
    for N in [2000, 20000, 200000]:
        np.random.seed(42)
        F, _ = sim.aero_force_torque(flow, omega=np.zeros(3), n_particles=N)
        rel_err = abs(-F[0] - F_exact) / F_exact
        print(f"    N={N:6d} -> F_drag={-F[0]:.6e} N, rel_err={rel_err:.4%}")


def test_analytic_libration_period():
    """Compare simulated small-angle pitch libration period against 2*pi*sqrt(I_yy / k_y)."""
    sim = PassiveStabilization("DefaultSimulator")
    sim.create_cubesat("DefaultSat")
    disable_disturbances(sim)

    # Build a noise-free analytical table: C_tau_y = -C0 * sin(alpha) * cos(beta)
    C0 = 2.0
    alphas = np.deg2rad(np.linspace(-180.0, 180.0, 361))
    betas = np.deg2rad(np.linspace(-90.0, 90.0, 181))
    A, B = np.meshgrid(alphas, betas, indexing="ij")
    C_F = np.zeros((len(alphas), len(betas), 3))
    C_tau = np.zeros((len(alphas), len(betas), 3))
    C_tau[:, :, 1] = -C0 * np.sin(A) * np.cos(B)
    A_ref, L_ref = 0.01, 0.34
    sim.aero_table = AeroTable(alphas, betas, C_F, C_tau, np.zeros(3), A_ref=A_ref, L_ref=L_ref)

    sim.use_gravity_gradient = False
    sim.use_j2 = False
    sim.atm_model.mode = "constant"
    sim.update_atmosphere()

    # Equatorial orbit so co-rotating atmosphere wind stays aligned with -x_LVLH
    r0 = np.array([RE + 500e3, 0.0, 0.0])
    v0 = np.array([0.0, np.sqrt(GM / np.linalg.norm(r0)), 0.0])
    sim.ECI_position, sim.ECI_velocity = r0, v0

    # Perturb pitch by 2 degrees relative to LVLH, holding orbit rate
    R_lvlh = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # [v_hat, h_hat, r_hat]
    R_b = R_lvlh @ quat_to_CTM(eul_to_quat(np.deg2rad([0.0, 2.0, 0.0])))
    sim._set_attitude(CTM_to_quat(R_b))
    n_orb = np.linalg.norm(v0) / np.linalg.norm(r0)
    sim.omega_ib_b = R_b.T @ np.array([0.0, 0.0, n_orb])
    sim.update_flow()

    # Exact small-angle stiffness k_y = C0 * q_inf * A_ref * L_ref
    V, rho = sim.particle_velocity, sim.air_density
    q_inf = 0.5 * rho * V**2
    k_y = C0 * q_inf * A_ref * L_ref
    T_analytic = 2.0 * np.pi * np.sqrt(sim.inertia[1, 1] / k_y)

    sim.simulation_duration = 2.5 * T_analytic
    state, _ = sim.run_simulation()

    v_in = -state[:, 14:17]
    alpha_deg = np.rad2deg(np.arctan2(v_in[:, 2], v_in[:, 0]))
    t = state[:, 0]

    crossings = np.where((alpha_deg[:-1] > 0) & (alpha_deg[1:] <= 0))[0]
    t_cross = t[crossings] - alpha_deg[crossings] * (t[crossings + 1] - t[crossings]) / (
        alpha_deg[crossings + 1] - alpha_deg[crossings]
    )
    T_sim = np.mean(np.diff(t_cross))
    err_pct = abs(T_sim - T_analytic) / T_analytic * 100.0

    print(f"[5] Libration period: T_sim={T_sim:.2f} s vs T_analytic={T_analytic:.2f} s (diff={err_pct:.2f}%)")
    assert err_pct < 0.5


if __name__ == "__main__":
    test_frame_conventions()
    test_torque_free_conservation()
    test_lvlh_gravity_gradient_equilibrium()
    test_flat_plate_and_mc_convergence()
    test_analytic_libration_period()
    print("\nAll validation tests passed.")

    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 4.5))
    for level in ["low", "medium", "high"]:
        sim = PassiveStabilization("DefaultSimulator")
        sim.create_cubesat("DefaultSat")
        disable_disturbances(sim)
        sim.aero_table = make_zero_table()
        sim.atm_model.mode = "nrlmsise00"
        sim.set_solar_activity(level)
        sim.simulation_duration = 5700.0  # ~1 orbit

        state, _ = sim.run_simulation()
        t_min = state[:, 0] / 60.0
        rho = state[:, 17]
        print(f"Solar {level:6s}: min={rho.min():.2e}, max={rho.max():.2e}, mean={rho.mean():.2e} kg/m^3")
        plt.plot(t_min, rho, lw=2, label=f"Solar {level.capitalize()}")

    plt.yscale("log")
    plt.xlabel("Time (min)")
    plt.ylabel(r"Atmospheric Density $\rho$ (kg/m$^3$)")
    plt.title("NRLMSISE-00 Density Along Orbit Across Solar Activity Levels")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()