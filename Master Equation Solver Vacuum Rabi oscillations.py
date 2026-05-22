import matplotlib.pyplot as plt
import numpy as np
from qutip import about, basis, destroy, mesolve, qeye, sigmaz, tensor

# -----------------------------
# Parameters
# -----------------------------

N = 15
wc = 1.0 * 2 * np.pi
wa = 1.0 * 2 * np.pi
g = 0.05 * 2 * np.pi
kappa = 0.005
gamma = 0.05
n_th_a = 0.0
use_rwa = True

tlist = np.linspace(0, 40, 100)

# -----------------------------
# Operators and initial state
# -----------------------------

psi0 = tensor(basis(N, 0), basis(2, 0))

a = tensor(destroy(N), qeye(2))
sm = tensor(qeye(N), destroy(2).dag())
sz = tensor(qeye(N), sigmaz())

# -----------------------------
# Hamiltonian
# -----------------------------

if use_rwa:
    H = wc * a.dag() * a + wa / 2 * sz + g * (a.dag() * sm + a * sm.dag())
else:
    H = wc * a.dag() * a + wa / 2 * sz + g * (a.dag() + a) * (sm + sm.dag())

# -----------------------------
# Collapse operators (T = 0)
# -----------------------------

c_op_list = []

rate = kappa * (1 + n_th_a)
c_op_list.append(np.sqrt(rate) * a)

rate = kappa * n_th_a
c_op_list.append(np.sqrt(rate) * a.dag())

rate = gamma
c_op_list.append(np.sqrt(rate) * sm)

# -----------------------------
# Solve dynamics
# -----------------------------

output = mesolve(
    H, psi0, tlist, c_op_list,
    e_ops=[a.dag() * a, sm.dag() * sm]
)

# -----------------------------
# Plot results (T = 0)
# -----------------------------

plt.figure(figsize=(8, 5))
plt.plot(tlist, output.expect[0], label="Cavity")
plt.plot(tlist, output.expect[1], label="Atom excited state")
plt.legend()
plt.xlabel("Time")
plt.ylabel("Occupation probability")
plt.title(f"Vacuum Rabi oscillations at T={n_th_a}")
plt.show()

# -----------------------------
# Finite temperature case
# -----------------------------

n_th_a = 2.0

c_op_list = []

rate = kappa * (1 + n_th_a)
c_op_list.append(np.sqrt(rate) * a)

rate = kappa * n_th_a
c_op_list.append(np.sqrt(rate) * a.dag())

rate = gamma
c_op_list.append(np.sqrt(rate) * sm)

output_temp = mesolve(
    H, psi0, tlist, c_op_list,
    e_ops=[a.dag() * a, sm.dag() * sm]
)

plt.figure(figsize=(8, 5))
plt.plot(tlist, output_temp.expect[0], label="Cavity")
plt.plot(tlist, output_temp.expect[1], label="Atom excited state")
plt.legend()
plt.xlabel("Time")
plt.ylabel("Occupation probability")
plt.title(f"Vacuum Rabi oscillations at T={n_th_a}")
plt.show()

# -----------------------------
# Software info
# -----------------------------

about()

# -----------------------------
# Testing
# -----------------------------

atom_and_cavity = np.array(output.expect[0]) + np.array(output.expect[1])
assert np.all(np.diff(atom_and_cavity) <= 0.0)

output_no_cops = mesolve(
    H, psi0, tlist, [],
    e_ops=[a.dag() * a, sm.dag() * sm]
)

freq = 1 / 4 * np.sqrt(g**2 * (N + 1))

assert np.allclose(
    output_no_cops.expect[1],
    (np.cos(tlist * freq)) ** 2,
    atol=1e-3
)

# -----------------------------
# Keep window open
# -----------------------------
input("Press Enter to exit...")