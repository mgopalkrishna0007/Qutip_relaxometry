import numpy as np
import matplotlib.pyplot as plt

from qutip import (
    tensor,
    fock,
    qeye,
    destroy,
    mcsolve,
    MCSolver
)

# ============================================================
# Time grid
# ============================================================
times = np.linspace(0.0, 100.0, 200)

# ============================================================
# Initial state
# Atom in |0>
# Cavity in Fock state |8>
# ============================================================
psi0 = tensor(fock(2, 0), fock(10, 8))

# ============================================================
# Operators
# ============================================================
a = tensor(qeye(2), destroy(10))    # cavity annihilation operator
sm = tensor(destroy(2), qeye(10))   # atomic lowering operator

# ============================================================
# Jaynes–Cummings Hamiltonian
# ============================================================
H = (
    2 * np.pi * a.dag() * a
    + 2 * np.pi * sm.dag() * sm
    + 2 * np.pi * 0.25 * (sm * a.dag() + sm.dag() * a)
)

# ============================================================
# Collapse operators
# ============================================================
c_ops = [
    np.sqrt(0.1) * a
]

# ============================================================
# Expectation value operators
# ============================================================
e_ops = [
    a.dag() * a,      # cavity photon number
    sm.dag() * sm     # atom excitation probability
]

# ============================================================
# Single Monte Carlo simulation
# ============================================================
data = mcsolve(
    H,
    psi0,
    times,
    c_ops,
    e_ops=e_ops
)

# ============================================================
# Plot expectation values from Monte Carlo simulation
# ============================================================
plt.figure(figsize=(8, 5))

plt.plot(
    times,
    data.expect[0],
    label="Cavity photon number"
)

plt.plot(
    times,
    data.expect[1],
    label="Atom excitation probability"
)

plt.title("Monte Carlo Time Evolution")
plt.xlabel("Time")
plt.ylabel("Expectation Values")

plt.legend()
plt.grid(True)

plt.show()

# ============================================================
# Monte Carlo convergence test with different trajectories
# ============================================================

# Create solver object
solver = MCSolver(H, c_ops=c_ops)

# ------------------------------------------------------------
# ntraj = 1
# ------------------------------------------------------------
data1 = mcsolve(
    H,
    psi0,
    times,
    c_ops,
    e_ops=e_ops,
    ntraj=1
)

# ------------------------------------------------------------
# Add 9 more trajectories -> total = 10
# ------------------------------------------------------------
data10 = data1 + mcsolve(
    H,
    psi0,
    times,
    c_ops,
    e_ops=e_ops,
    ntraj=9
)

# ------------------------------------------------------------
# Add 90 more trajectories -> total = 100
# ------------------------------------------------------------
data100 = data10 + mcsolve(
    H,
    psi0,
    times,
    c_ops,
    e_ops=e_ops,
    ntraj=90
)

# ============================================================
# Extract expectation values
# ============================================================
expt1 = data1.expect
expt10 = data10.expect
expt100 = data100.expect

# ============================================================
# Plot convergence of cavity photon number
# ============================================================
plt.figure(figsize=(8, 5))

plt.plot(
    times,
    expt1[0],
    label="ntraj = 100"
)

plt.plot(
    times,
    expt10[0],
    label="ntraj = 1000"
)

plt.plot(
    times,
    expt100[0],
    label="ntraj = 2000"
)

plt.title("Monte Carlo Convergence")
plt.xlabel("Time")
plt.ylabel("Cavity Photon Number")

plt.legend()
plt.grid(True)

plt.show()

# ============================================================
# Plot convergence of atom excitation probability
# ============================================================
plt.figure(figsize=(8, 5))

plt.plot(
    times,
    expt1[1],
    label="ntraj = 100"
)

plt.plot(
    times,
    expt10[1],
    label="ntraj = 1000"
)

plt.plot(
    times,
    expt100[1],
    label="ntraj = 2000"
)

plt.title("Atomic Excitation Convergence")
plt.xlabel("Time")
plt.ylabel("Atom Excitation Probability")

plt.legend()
plt.grid(True)

plt.show()