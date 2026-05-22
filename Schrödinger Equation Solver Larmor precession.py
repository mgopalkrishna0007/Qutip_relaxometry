import matplotlib.pyplot as plt
import numpy as np
from qutip import Bloch, QobjEvo, basis, sesolve, sigmay, sigmaz

# -----------------------------
# Initial state on Bloch sphere
# -----------------------------

psi = (2.0 * basis(2, 0) + basis(2, 1)).unit()

fig = plt.figure()
b = Bloch(fig=fig)
b.add_states(psi)
b.title = "Initial State"
b.render()
plt.show()


# -----------------------------
# Part 1: Static Hamiltonian evolution
# -----------------------------

H = sigmaz()
times = np.linspace(0, 10, 100)

result = sesolve(H, psi, times, e_ops=[sigmay()])

plt.figure()
plt.plot(times, result.expect[0])
plt.xlabel("Time")
plt.ylabel("<sigma_y>")
plt.title("Expectation value <sigma_y>")
plt.show()


# -----------------------------
# Bloch trajectory (unitary evolution)
# -----------------------------

res = sesolve(H, psi, times)

fig = plt.figure()
b = Bloch(fig=fig)
b.add_states(res.states[1:30])
b.title = "Bloch Evolution (Static H)"
b.render()
plt.show()


# -----------------------------
# Time-dependent Hamiltonians
# -----------------------------

def linear(t, args):
    return 0.3 * t

def periodic(t, args):
    return np.cos(0.5 * t)

# Define QobjEvo Hamiltonians
H_lin = QobjEvo([[sigmaz(), linear]], tlist=times)
H_per = QobjEvo([[sigmaz(), periodic]], tlist=times)

result_lin = sesolve(H_lin, psi, times, e_ops=[sigmay()])
result_per = sesolve(H_per, psi, times, e_ops=[sigmay()])


# -----------------------------
# Plot: Linear time dependence
# -----------------------------

plt.figure()
plt.plot(times, result_lin.expect[0])
plt.xlabel("Time")
plt.ylabel("<sigma_y>")
plt.title("Linear Time-Dependent Hamiltonian")
plt.show()


# -----------------------------
# Plot: Periodic time dependence
# -----------------------------

plt.figure()
plt.plot(times, result_per.expect[0])
plt.xlabel("Time")
plt.ylabel("<sigma_y>")
plt.title("Periodic Time-Dependent Hamiltonian")
plt.show()


# -----------------------------
# Keep script alive (important)
# -----------------------------
input("Press Enter to exit...")