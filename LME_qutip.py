########################################################################
#  the below code is to visualise the bloch vector and expectation values for a single qubit under the influence of a Hamiltonian and collapse operator.
########################################################################

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import curve_fit
from qutip import sigmap, sigmam, basis, mesolve , sigmax, sigmaz , sigmay, SESolver, sesolve

delta = 0.2 * 2 * np.pi
eps0 = 2 * np.pi
# H = 7 * np.pi * 0.1 * sigmay() + 7 * np.pi * 0.1 * sigmax() + 7 * np.pi * 0.1 * sigmaz()
# H = 7 * np.pi * 0.1 * sigmax()
H = -delta / 2.0 * sigmax() - eps0 / 2.0 * sigmaz()
psi0 = basis(2, 0)
times = np.linspace(0.0, 10.0, 1000)


result = mesolve(H, psi0, times, [np.sqrt(0.05) * sigmax()], e_ops=[sigmax(), sigmaz(), sigmay()])

# result = mesolve(H, psi0, times, e_ops=[sigmax(), sigmaz(), sigmay()])

fig, ax = plt.subplots()
ax.plot(result.times, result.expect[0])
ax.plot(result.times, result.expect[1])
ax.plot(result.times, result.expect[2])
ax.set_xlabel('Time')
ax.set_ylabel('Expectation values')
ax.legend(("Sigma-X", "Sigma-Z", "Sigma-Y"))
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from qutip import (
    basis,
    sigmax,
    sigmay,
    sigmaz,
    sesolve,
    Bloch
)

# Expectation values
sx = result.expect[0]
sy = result.expect[1]
sz = result.expect[2]

# -------------------------------
# Create Bloch sphere
# -------------------------------
fig = plt.figure(figsize=(7, 7))
b = Bloch(fig=fig)

# -------------------------------
# Animation function
# -------------------------------
def update(frame):

    # Clear previous frame
    b.clear()

    # Draw trajectory up to current time
    b.add_points([
        sx[:frame + 1],
        sy[:frame + 1],
        sz[:frame + 1]
    ])

    # Current Bloch vector
    b.add_vectors([
        sx[frame],
        sy[frame],
        sz[frame]
    ])

    # Sphere labels
    b.xlabel = ['$x$', '']
    b.ylabel = ['$y$', '']
    b.zlabel = ['$z$', '']

    # Optional title
    b.fig.suptitle(f"Time = {times[frame]:.2f}")

    # Render Bloch sphere
    b.render()

# -------------------------------
# Animate
# -------------------------------
ani = FuncAnimation(
    fig,
    update,
    frames=len(times),
    interval=50,
    repeat=True
)

plt.show()

# #########################################################################
# # the belwo code is for the photon cavity problem
# #########################################################################

# import numpy as np
# import matplotlib.pyplot as plt

# from qutip import (
#     tensor,
#     fock,
#     qeye,
#     destroy,
#     mesolve
# )

# # Time grid
# times = np.linspace(0.0, 10.0, 200)

# # Initial state
# # Atom in ground state |0>
# # Cavity in Fock state |5>
# psi0 = tensor(fock(2, 0), fock(10, 5))

# # Operators
# a = tensor(qeye(2), destroy(10))   # cavity annihilation operator
# sm = tensor(destroy(2), qeye(10))  # atomic lowering operator

# Jaynes–Cummings Hamiltonian
H = (
    2 * np.pi * a.dag() * a
    + 2 * np.pi * sm.dag() * sm
    + 2 * np.pi * 0.25 * (sm * a.dag() + sm.dag() * a)
)

# # Collapse operators
# c_ops = [
#     np.sqrt(0.8) * a
# ]

# # Expectation value operators
# e_ops = [
#     a.dag() * a,      # cavity photon number
#     sm.dag() * sm     # atomic excitation probability
# ]

# # Solve master equation
# result = mesolve(
#     H,
#     psi0,
#     times,
#     c_ops,
#     e_ops=e_ops
# )

# # Plot results
# plt.figure(figsize=(8, 5))

# plt.plot(times, result.expect[0], label="Cavity photon number")
# plt.plot(times, result.expect[1], label="Atom excitation probability")

# plt.xlabel("Time")
# plt.ylabel("Expectation values")
# plt.title("Jaynes–Cummings Dynamics with Cavity Decay")

# plt.legend()
# plt.grid(True)

# plt.show()