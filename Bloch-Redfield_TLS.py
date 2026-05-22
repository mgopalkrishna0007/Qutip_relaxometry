import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation

from qutip import (
    sigmax,
    sigmay,
    sigmaz,
    bloch_redfield_tensor,
    rand_ket,
    Bloch,
    mesolve,basis
)

# ============================================================
# PARAMETERS
# ============================================================

delta = 0.2 * 2*np.pi
eps0  = 1.0 * 2*np.pi
gamma1 = 0.5

# ============================================================
# HAMILTONIAN
# ============================================================

# H = -delta/2.0 * sigmax() - eps0/2.0 * sigmaz()
H = 5 * np.pi * 2 * sigmaz()
# ============================================================
# OHMIC SPECTRUM
# ============================================================

def ohmic_spectrum(w):

    if w == 0.0:
        return gamma1

    else:
        return gamma1 / 2 * (w / (2 * np.pi)) * (w > 0.0)

# ============================================================
# BLOCH-REDFIELD TENSOR
# ============================================================

R, ekets = bloch_redfield_tensor(
    H,
    a_ops=[[sigmax(), ohmic_spectrum]]
)

print(R)

# ============================================================
# TIME GRID
# ============================================================

tlist = np.linspace(0, 15.0, 400)

# ============================================================
# INITIAL STATE
# ============================================================

# psi0 = rand_ket(2, seed=1)
psi0 = (2 * basis(2, 0) + basis(2, 1)).unit()

# ============================================================
# EXPECTATION OPERATORS
# ============================================================

e_ops = [sigmax(), sigmay(), sigmaz()]

# ============================================================
# SOLVE DYNAMICS
# ============================================================

result = mesolve(
    R,
    psi0,
    tlist,
    e_ops=e_ops
)

sx = result.expect[0]
sy = result.expect[1]
sz = result.expect[2]

# ============================================================
# CREATE BLOCH SPHERE
# ============================================================

fig = plt.figure(figsize=(7,7))

sphere = Bloch(fig=fig)

# effective magnetic field direction
B_eff = np.array([
    delta,
    0,
    eps0
])

B_eff = B_eff / np.linalg.norm(B_eff)

# ============================================================
# ANIMATION FUNCTION
# ============================================================

def update(frame):

    sphere.clear()

    # trajectory
    sphere.add_points([
        sx[:frame+1],
        sy[:frame+1],
        sz[:frame+1]
    ])

    # current Bloch vector
    sphere.add_vectors([
        sx[frame],
        sy[frame],
        sz[frame]
    ])

    # effective field axis
    sphere.vector_color = ['r', 'g']

    sphere.add_vectors(B_eff)

    sphere.xlabel = [r'$x$', '']
    sphere.ylabel = [r'$y$', '']
    sphere.zlabel = [r'$z$', '']

    sphere.fig.suptitle(
        f"Bloch-Redfield Dynamics\nTime = {tlist[frame]:.2f}"
    )

    sphere.render()

# ============================================================
# CREATE ANIMATION
# ============================================================

ani = FuncAnimation(
    fig,
    update,
    frames=len(tlist),
    interval=30,
    repeat=True,
    blit=False
)

plt.show()

# ============================================================
# EXPECTATION VALUES
# ============================================================

sx = result.expect[0]
sy = result.expect[1]
sz = result.expect[2]

# ============================================================
# PLOT EXPECTATION VALUES
# ============================================================

plt.figure(figsize=(10,5))

plt.plot(tlist, sx, label=r'$\langle \sigma_x \rangle$')
plt.plot(tlist, sy, label=r'$\langle \sigma_y \rangle$')
plt.plot(tlist, sz, label=r'$\langle \sigma_z \rangle$')

plt.xlabel("Time")
plt.ylabel("Expectation values")

plt.title("Bloch-Redfield Dynamics")

plt.legend()

plt.grid(True)

plt.show()

# ============================================================
# BLOCH SPHERE ANIMATION
# ============================================================

from matplotlib.animation import FuncAnimation

fig = plt.figure(figsize=(7,7))

sphere = Bloch(fig=fig)

# Effective magnetic field direction
B_eff = np.array([delta, 0, eps0])
B_eff = B_eff / np.linalg.norm(B_eff)

# ============================================================
# ANIMATION FUNCTION
# ============================================================

def update(frame):

    sphere.clear()

    # trajectory up to current frame
    sphere.add_points([
        sx[:frame+1],
        sy[:frame+1],
        sz[:frame+1]
    ])

    # current Bloch vector
    sphere.add_vectors([
        sx[frame],
        sy[frame],
        sz[frame]
    ])

    # effective field axis
    sphere.vector_color = ['r', 'g']
    sphere.add_vectors(B_eff)

    sphere.xlabel = [r'$x$', '']
    sphere.ylabel = [r'$y$', '']
    sphere.zlabel = [r'$z$', '']

    sphere.fig.suptitle(
        f"Bloch-Redfield Dynamics\nTime = {tlist[frame]:.2f}"
    )

    sphere.render()

# ============================================================
# CREATE ANIMATION
# ============================================================

ani = FuncAnimation(
    fig,
    update,
    frames=len(tlist),
    interval=30,
    repeat=True,
    blit=False
)

plt.show()