import matplotlib.pyplot as plt
import numpy as np
from qutip import Bloch, basis, mesolve, sigmam, sigmax, sigmay, sigmaz

# -----------------------------
# Part 1: Damped oscillation
# -----------------------------

delta = 2 * np.pi
g = 0.25

H = delta / 2.0 * sigmax()
c_ops = [np.sqrt(g) * sigmaz()]  # dephasing

psi0 = basis(2, 0)
tlist = np.linspace(0, 5, 100)

res = mesolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()])

# Analytic solution
sz_analytic = np.cos(2 * np.pi * tlist) * np.exp(-tlist * g)

plt.figure()
plt.scatter(tlist, res.expect[0], marker="x", label="mesolve")
plt.plot(tlist, sz_analytic, label="Analytic")
plt.xlabel("Time")
plt.ylabel("<sigma_z>")
plt.legend()
plt.title("Damped Oscillation (Dephasing)")
plt.show()


# -----------------------------
# Part 2: Coherent Bloch evolution
# -----------------------------

theta = 0.2 * np.pi
H = delta * (np.cos(theta) * sigmaz() + np.sin(theta) * sigmax())

tlist = np.linspace(0, 5, 1000)

result = mesolve(H, psi0, tlist, [], e_ops=[sigmax(), sigmay(), sigmaz()])
exp_sx, exp_sy, exp_sz = map(np.array, result.expect)

fig = plt.figure()
sphere = Bloch(fig=fig)
sphere.add_points([exp_sx, exp_sy, exp_sz], meth="l")
sphere.add_states(psi0)
sphere.title = "Coherent Evolution"
sphere.render()
plt.show()


# -----------------------------
# Part 3: Dephasing (T2 decay)
# -----------------------------

gamma_phase = 0.5
c_ops = [np.sqrt(gamma_phase) * sigmaz()]

result = mesolve(H, psi0, tlist, c_ops, e_ops=[sigmax(), sigmay(), sigmaz()])
exp_sx_d, exp_sy_d, exp_sz_d = map(np.array, result.expect)

fig = plt.figure()
sphere = Bloch(fig=fig)
sphere.add_points([exp_sx_d, exp_sy_d, exp_sz_d], meth="l")
sphere.add_states(psi0)
sphere.title = "Dephasing (T2)"
sphere.render()
plt.show()


# -----------------------------
# Part 4: Relaxation (T1 decay)
# -----------------------------

gamma_relax = 0.5
c_ops = [np.sqrt(gamma_relax) * sigmam()]

result = mesolve(H, psi0, tlist, c_ops, e_ops=[sigmax(), sigmay(), sigmaz()])
exp_sx_r, exp_sy_r, exp_sz_r = map(np.array, result.expect)

fig = plt.figure()
sphere = Bloch(fig=fig)
sphere.add_points([exp_sx_r, exp_sy_r, exp_sz_r], meth="l")
sphere.add_states(psi0)
sphere.title = "Relaxation (T1)"
sphere.render()
plt.show()


# -----------------------------
# Keep script alive (important for some environments)
# -----------------------------
input("Press Enter to exit...")