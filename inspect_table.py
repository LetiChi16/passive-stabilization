import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import matplotlib.pyplot as plt
from aero_table import AeroTable
from simulation import PassiveStabilization

sim = PassiveStabilization("DefaultSimulator")
sim.create_cubesat("DefaultSat")

# Load the cached table from tables/ (default: DefaultSat_yaml.npz)
table_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tables") / "DefaultSat_yaml.npz"
table = AeroTable.load(str(table_path))

V, rho = sim.particle_velocity, sim.air_density
q_inf = 0.5 * rho * V**2
I_yy = sim.sat.get_inertia()[1, 1]

# Pitch stiffness k_y at (alpha=0, beta=0)
table.check_compatible(sim)
k_y = table.pitch_stiffness(q_inf)          # odd-polynomial fit over +/-10 deg (robust to MC noise)

# Damping metrics (Step 8)
c_y = -table.C_damp[1] * (q_inf * table.A_ref * table.L_ref**2 / V)
zeta = c_y / (2.0 * np.sqrt(k_y * I_yy))
t_decay = 2.0 * I_yy / c_y

print("Alpha grid (deg):", np.rad2deg(table.alphas[[0, -1]]), f"({len(table.alphas)} pts)")
print("Beta  grid (deg):", np.rad2deg(table.betas[[0, -1]]), f"({len(table.betas)} pts)")
print("C_damp [x, y, z]:", table.C_damp)
print(f"Stiffness k_y:    {k_y:.3e} N m / rad")
print(f"Damping c_y:      {c_y:.3e} N m s / rad")
print(f"Damping ratio:    {zeta:.3e}")
print(f"1/e Decay Time:   {t_decay / 86400:.1f} days ({t_decay / (365.25 * 86400):.2f} years)")

# 2D heatmap of pitch torque coefficient C_tau_y(alpha, beta)
plt.figure(figsize=(8, 5))
plt.pcolormesh(np.rad2deg(table.alphas), np.rad2deg(table.betas),
               table.C_tau[:, :, 1].T, shading="auto", cmap="RdBu_r")
plt.colorbar(label=r"$C_{\tau,y}$ (pitch torque coeff)")
plt.xlabel(r"$\alpha$ (deg)")
plt.ylabel(r"$\beta$ (deg)")
plt.title("Aerodynamic Pitch Torque Lookup Table")
plt.show()