import matplotlib.pyplot as plt
import numpy as np
from qutip import (
    about, basis, bloch_redfield_tensor, brmesolve, expect,
    hinton, liouvillian, mesolve, plot_expectation_values,
    sigmam, sigmax, sigmay, sigmaz, steadystate, anim_hinton
)

# -----------------------------
# Parameters
# -----------------------------

epsilon = 0.5 * 2 * np.pi
gamma = 0.25
times = np.linspace(0, 10, 100)

# -----------------------------
# System setup
# -----------------------------

H = epsilon / 2 * sigmaz()
psi0 = (2 * basis(2, 0) + basis(2, 1)).unit()

c_ops = [np.sqrt(gamma) * sigmam()]
e_ops = [sigmax(), sigmay(), sigmaz()]

# -----------------------------
# Lindblad (mesolve)
# -----------------------------

result_me = mesolve(H, psi0, times, c_ops, e_ops=e_ops)

# -----------------------------
# Bloch-Redfield (brmesolve)
# -----------------------------

a_op = [sigmax(), lambda w: gamma * (w > 0.0)]
result_brme = brmesolve(H, psi0, times, [a_op], e_ops=e_ops)

# -----------------------------
# Compare expectation values
# -----------------------------

fig, axes = plot_expectation_values(
    [result_me, result_brme],
    ylabels=["<X>", "<Y>", "<Z>"]
)

for ax in axes:
    ax.legend(['mesolve', 'brmesolve'], loc='upper right')

plt.show()

# -----------------------------
# Store states instead
# -----------------------------

me_s = mesolve(H, psi0, times, c_ops, e_ops=[])
brme_s = brmesolve(H, psi0, times, [a_op], e_ops=[])

x_me = expect(sigmax(), me_s.states)
x_brme = expect(sigmax(), brme_s.states)

plt.figure()
plt.plot(times, x_me, label="ME")
plt.plot(times, x_brme, label="BRME")
plt.legend()
plt.xlabel("Time")
plt.ylabel("<X>")
plt.title("State-based expectation values")
plt.show()

# -----------------------------
# Animation (VISIBLE + SAVED)
# -----------------------------

fig, ani = anim_hinton(me_s)

# Save animation (always works)
ani.save("hinton_animation.gif", writer="pillow", fps=10)
print("Animation saved as hinton_animation.gif")

# Show animation window
plt.show()

# -----------------------------
# Bloch-Redfield tensor
# -----------------------------

R, H_ekets = bloch_redfield_tensor(H, [a_op])
L = liouvillian(H, c_ops)

# -----------------------------
# Steady states
# -----------------------------

rhoss_br_eigenbasis = steadystate(R)
rhoss_br = rhoss_br_eigenbasis.transform(H_ekets, True)

rhoss_me = steadystate(L)

fig, ax = hinton(rhoss_br)
ax.set_title("Bloch-Redfield steady state")
plt.show()

fig, ax = hinton(rhoss_me)
ax.set_title("Lindblad steady state")
plt.show()

# -----------------------------
# About
# -----------------------------

about()

# -----------------------------
# Testing
# -----------------------------

assert np.allclose(result_me.expect[0], result_brme.expect[0])
assert np.allclose(result_me.expect[1], result_brme.expect[1])
assert np.allclose(result_me.expect[2], result_brme.expect[2])
assert np.allclose(x_me, x_brme)
assert np.allclose(rhoss_br.full(), rhoss_me.full())

# -----------------------------
# Keep script alive
# -----------------------------
input("Press Enter to exit...")