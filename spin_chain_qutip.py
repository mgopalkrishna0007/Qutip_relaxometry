import matplotlib.pyplot as plt
import numpy as np

from matplotlib.animation import FuncAnimation

from qutip import (
    about,
    basis,
    expect,
    mesolve,
    qeye,
    sigmax,
    sigmay,
    sigmaz,
    tensor,
    Bloch
)

# ============================================================
# Set the system parameters
# ============================================================

N = 5

# initial state
# state_list = [basis(2, 1)] + [basis(2, 0)] * (N - 1)
from qutip import (basis)

plus = (basis(2,0) + basis(2,1)).unit()

state_list = [plus] + [basis(2,0)]*(N-1)

psi0 = tensor(state_list)

# Energy splitting term
h = 2 * np.pi * np.ones(N)

# Interaction coefficients
Jx = 0.2 * np.pi * np.ones(N)
Jy = 0.2 * np.pi * np.ones(N)
Jz = 0.2 * np.pi * np.ones(N)

# ============================================================
# Setup operators for individual qubits
# ============================================================

sx_list, sy_list, sz_list = [], [], []

for i in range(N):

    op_list = [qeye(2)] * N

    op_list[i] = sigmax()
    sx_list.append(tensor(op_list))

    op_list[i] = sigmay()
    sy_list.append(tensor(op_list))

    op_list[i] = sigmaz()
    sz_list.append(tensor(op_list))

# ============================================================
# Hamiltonian
# ============================================================

H = 0

# Energy splitting terms
for i in range(N):
    H -= 0.5 * h[i] * sz_list[i]

# Interaction terms
for n in range(N - 1):

    H += -0.5 * Jx[n] * sx_list[n] * sx_list[n + 1]
    H += -0.5 * Jy[n] * sy_list[n] * sy_list[n + 1]
    H += -0.5 * Jz[n] * sz_list[n] * sz_list[n + 1]

# ============================================================
# Time evolution
# ============================================================

times = np.linspace(0, 100, 200)

result = mesolve(H, psi0, times, [], e_ops=[])

# ============================================================
# Expectation values
# ============================================================

exp_sz = expect(sz_list, result.states)

# ============================================================
# Plot CLOSED SYSTEM dynamics
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    times,
    exp_sz[0],
    label=r"$\langle \sigma_z^{0} \rangle$"
)

plt.plot(
    times,
    exp_sz[-1],
    label=r"$\langle \sigma_z^{-1} \rangle$"
)

plt.legend(loc="lower right")

plt.xlabel("Time")
plt.ylabel(r"$\langle \sigma_z \rangle$")

plt.title("Dynamics of Spin Chain")

plt.grid(True)

plt.show()

# ============================================================
# DEPHASING
# ============================================================

gamma = 0.02 * np.ones(N)

# collapse operators
c_ops = [
    np.sqrt(gamma[i]) * sz_list[i]
    for i in range(N)
]

# evolution
result_dephase = mesolve(
    H,
    psi0,
    times,
    e_ops=[]
)

# ============================================================
# Expectation values with dephasing
# ============================================================

exp_sz_dephase = expect(
    sz_list,
    result_dephase.states
)

# ============================================================
# Plot OPEN SYSTEM dynamics
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    times,
    exp_sz_dephase[0],
    label=r"$\langle \sigma_z^{0} \rangle$"
)

plt.plot(
    times,
    exp_sz_dephase[-1],
    label=r"$\langle \sigma_z^{-1} \rangle$"
)

plt.legend()

plt.xlabel("Time")
plt.ylabel(r"$\langle \sigma_z \rangle$")

plt.title("Dynamics with Qubit Dephasing")

plt.grid(True)

plt.show()

# ============================================================
# BLOCH VECTOR EXPECTATION VALUES
# ============================================================

# Choose qubit 0
qubit_index = 0

exp_x = expect(sx_list[qubit_index], result_dephase.states)
exp_y = expect(sy_list[qubit_index], result_dephase.states)
exp_z = expect(sz_list[qubit_index], result_dephase.states)

# ============================================================
# STATIC BLOCH TRAJECTORY
# ============================================================

b = Bloch()

b.add_points([exp_x, exp_y, exp_z])

b.title = "Bloch Trajectory of Qubit 0"

b.show()
from qutip import Bloch
from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt

# ============================================================
# BLOCH VECTOR COMPONENTS
# ============================================================

qubit_index = 0

sx = expect(sx_list[qubit_index], result_dephase.states)
sy = expect(sy_list[qubit_index], result_dephase.states)
sz = expect(sz_list[qubit_index], result_dephase.states)

# ============================================================
# CREATE FIGURE
# ============================================================

fig = plt.figure(figsize=(7,7))

b = Bloch(fig=fig)

# ============================================================
# ANIMATION FUNCTION
# ============================================================

def update(frame):

    # clear previous frame
    b.clear()

    # trajectory up to current frame
    b.add_points([
        sx[:frame + 1],
        sy[:frame + 1],
        sz[:frame + 1]
    ])

    # current Bloch vector
    b.add_vectors([
        sx[frame],
        sy[frame],
        sz[frame]
    ])

    # labels
    b.xlabel = [r'$x$', '']
    b.ylabel = [r'$y$', '']
    b.zlabel = [r'$z$', '']

    # title
    b.fig.suptitle(
        f"Bloch Vector Evolution\nTime = {times[frame]:.2f}"
    )

    # IMPORTANT
    b.render()

# ============================================================
# CREATE ANIMATION
# ============================================================

ani = FuncAnimation(
    fig,
    update,
    frames=len(times),
    interval=50,
    repeat=True,
    blit=False
)

plt.show()


# import matplotlib.pyplot as plt
# import numpy as np

# from qutip import (
#     basis,
#     qeye,
#     sigmax,
#     sigmay,
#     sigmaz,
#     tensor,
#     expect
# )

# # ============================================================
# # HEOM IMPORTS
# # ============================================================

# from qutip.solver.heom import (
#     DrudeLorentzBath,
#     DrudeLorentzPadeBath,
#     HEOMSolver
# )

# # ============================================================
# # NUMBER OF SPINS
# # ============================================================

# N = 5

# # ============================================================
# # INITIAL STATE
# # ============================================================

# # |+> state
# plus = (basis(2,0) + basis(2,1)).unit()

# # First qubit in superposition
# # others in ground state
# state_list = [plus] + [basis(2,0)] * (N - 1)

# psi0 = tensor(state_list)

# # density matrix
# rho0 = psi0 * psi0.dag()

# # ============================================================
# # SYSTEM PARAMETERS
# # ============================================================

# # local field strengths
# h = 2 * np.pi * np.ones(N)

# # coupling strengths
# Jx = 0.2 * np.pi * np.ones(N)
# Jy = 0.2 * np.pi * np.ones(N)
# Jz = 0.2 * np.pi * np.ones(N)

# # ============================================================
# # BUILD SINGLE-SPIN OPERATORS
# # ============================================================

# sx_list = []
# sy_list = []
# sz_list = []

# for i in range(N):

#     op_list = [qeye(2)] * N

#     op_list[i] = sigmax()
#     sx_list.append(tensor(op_list))

#     op_list[i] = sigmay()
#     sy_list.append(tensor(op_list))

#     op_list[i] = sigmaz()
#     sz_list.append(tensor(op_list))

# # ============================================================
# # HAMILTONIAN
# # ============================================================

# H_sys = 0

# # local field terms
# for i in range(N):

#     H_sys += -0.5 * h[i] * sz_list[i]

# # nearest-neighbour interactions
# for n in range(N - 1):

#     H_sys += -0.5 * Jx[n] * sx_list[n] * sx_list[n + 1]

#     H_sys += -0.5 * Jy[n] * sy_list[n] * sy_list[n + 1]

#     H_sys += -0.5 * Jz[n] * sz_list[n] * sz_list[n + 1]

# # ============================================================
# # BATH PARAMETERS
# # ============================================================

# gamma = 0.5     # cutoff frequency
# lam = 0.1       # coupling strength
# T = 0.5         # temperature

# Nk = 2

# # ============================================================
# # SYSTEM-BATH COUPLING
# # ============================================================

# # dephasing on first qubit
# Q = sz_list[0]

# # ============================================================
# # BATH
# # ============================================================

# # Matsubara bath
# bath = DrudeLorentzBath(Q, lam, gamma, T, Nk)

# # Padé bath
# bath = DrudeLorentzPadeBath(Q, lam, gamma, T, Nk)

# # ============================================================
# # HEOM SOLVER
# # ============================================================

# max_depth = 5

# options = {
#     "nsteps": 150000
# }

# solver = HEOMSolver(
#     H_sys,
#     bath,
#     max_depth=max_depth,
#     options=options
# )

# # ============================================================
# # TIME LIST
# # ============================================================

# tlist = np.linspace(0, 30, 1000)

# # ============================================================
# # EXPECTATION OPERATORS
# # ============================================================

# e_ops = {
#     "sz0": sz_list[0],
#     "sz1": sz_list[1],
#     "sz2": sz_list[2],
#     "sx0": sx_list[0],
#     "sy0": sy_list[0]
# }

# # ============================================================
# # RUN HEOM
# # ============================================================

# result = solver.run(
#     rho0,
#     tlist,
#     e_ops=e_ops
# )

# # ============================================================
# # PLOT SZ DYNAMICS
# # ============================================================

# plt.figure(figsize=(10,6))

# plt.plot(
#     result.times,
#     result.e_data["sz0"],
#     linewidth=2,
#     label="Qubit 0"
# )

# plt.plot(
#     result.times,
#     result.e_data["sz1"],
#     linewidth=2,
#     label="Qubit 1"
# )

# plt.plot(
#     result.times,
#     result.e_data["sz2"],
#     linewidth=2,
#     label="Qubit 2"
# )

# plt.xlabel("Time", fontsize=14)

# plt.ylabel(r"$\langle \sigma_z \rangle$", fontsize=14)

# plt.title(
#     "Open Quantum Spin Chain Dynamics (HEOM)",
#     fontsize=16
# )

# plt.grid(True)

# plt.legend()

# plt.tight_layout()

# plt.show()

# # ============================================================
# # BLOCH VECTOR OF QUBIT 0
# # ============================================================

# sx = np.real(result.e_data["sx0"])
# sy = np.real(result.e_data["sy0"])
# sz = np.real(result.e_data["sz0"])

# # ============================================================
# # BLOCH COMPONENTS PLOT
# # ============================================================

# plt.figure(figsize=(10,6))

# plt.plot(tlist, sx, label=r"$\langle \sigma_x \rangle$")
# plt.plot(tlist, sy, label=r"$\langle \sigma_y \rangle$")
# plt.plot(tlist, sz, label=r"$\langle \sigma_z \rangle$")

# plt.xlabel("Time", fontsize=14)

# plt.ylabel("Expectation values", fontsize=14)

# plt.title(
#     "Bloch Vector Components of Qubit 0",
#     fontsize=16
# )

# plt.grid(True)

# plt.legend()

# plt.tight_layout()

# plt.show()