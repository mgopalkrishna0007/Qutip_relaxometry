#!/usr/bin/env python3
"""
Heisenberg XYZ spin chain: closed vs. dephased dynamics
=======================================================

Physics
-------
An open chain of N spins-1/2 with local fields h_i and nearest-neighbour
exchange (Pauli-matrix convention, hbar = 1):

    H = -1/2 sum_i h_i sigma_z^i
        -1/2 sum_{n=0}^{N-2} [ Jx sigma_x^n sigma_x^{n+1}
                             + Jy sigma_y^n sigma_y^{n+1}
                             + Jz sigma_z^n sigma_z^{n+1} ].

With Jx = Jy (XXZ / XXX chain) H conserves total magnetisation, so the
"spin-flip" component of the initial state |+> ⊗ |0>^{⊗(N-1)} propagates
along the chain as a magnon and returns (finite-size revivals), while the
|0...0> component is stationary.

Local pure dephasing on every site,  L_i = sqrt(gamma_i) sigma_z^i,
destroys the phase coherence between these components: the transverse
Bloch components of spin 0 decay at rate 2 gamma and the magnon transport
becomes incoherent/diffusive.

Bug fixes w.r.t. the original ``spin_chain_qutip.py``
------------------------------------------------------
* The "dephasing" run built ``c_ops`` but never passed them to
  ``mesolve``, so the two plots were identical.  Fixed.
* Legend label sigma_z^{-1} -> sigma_z^{N-1} (last spin).
* Duplicate imports / duplicate Bloch blocks removed; the commented-out
  HEOM variant now lives in ``simulations/06_heom/heom_spin_chain.py``.

Outputs (figures/heisenberg_spin_chain/)
----------------------------------------
* ``sz_first_last_closed_vs_dephased.png``
* ``sz_heatmap_closed_vs_dephased.png``   (magnon propagation)
* ``bloch_qubit0.png``                    (spin-0 trajectory with dephasing)
* ``bloch_qubit0_animation.gif``          (with ``--save-anim``)

Run
---
    python simulations/02_lindblad_master_equation/heisenberg_spin_chain.py [--no-show] [--save-anim]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import basis, mesolve, sigmax, sigmay, sigmaz, tensor

from qrelax import embed, make_bloch, print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
N = 5                                    # number of spins
H_FIELD = 2 * np.pi * np.ones(N)         # local fields h_i
JX = 0.2 * np.pi * np.ones(N - 1)        # exchange couplings (bond n, n+1)
JY = 0.2 * np.pi * np.ones(N - 1)
JZ = 0.2 * np.pi * np.ones(N - 1)
GAMMA = 0.02 * np.ones(N)                # local dephasing rates
TIMES = np.linspace(0, 100, 400)
QUBIT = 0                                # spin shown on the Bloch sphere
# Tight ODE tolerances: with QuTiP's defaults (atol=1e-8, rtol=1e-6) the
# conserved total magnetisation drifts by ~1e-2 over t = 100 for this model.
SOLVER_OPTIONS = {"atol": 1e-10, "rtol": 1e-8}


def spin_operators(n_spins):
    """Lists [sigma_x^i], [sigma_y^i], [sigma_z^i] embedded in the chain."""
    dims = [2] * n_spins
    sx = [embed(sigmax(), i, dims) for i in range(n_spins)]
    sy = [embed(sigmay(), i, dims) for i in range(n_spins)]
    sz = [embed(sigmaz(), i, dims) for i in range(n_spins)]
    return sx, sy, sz


def heisenberg_hamiltonian(sx, sy, sz):
    """XYZ Heisenberg chain with local z-fields (open boundary conditions)."""
    H = 0
    for i in range(N):
        H -= 0.5 * H_FIELD[i] * sz[i]
    for n in range(N - 1):
        H -= 0.5 * JX[n] * sx[n] * sx[n + 1]
        H -= 0.5 * JY[n] * sy[n] * sy[n + 1]
        H -= 0.5 * JZ[n] * sz[n] * sz[n + 1]
    return H


def initial_state():
    """First spin in |+>, all others in |0>."""
    plus = (basis(2, 0) + basis(2, 1)).unit()
    return tensor([plus] + [basis(2, 0)] * (N - 1))


def main():
    fm, _ = setup(__file__, __doc__)
    sx, sy, sz = spin_operators(N)
    H = heisenberg_hamiltonian(sx, sy, sz)
    psi0 = initial_state()

    # e_ops: all sigma_z^i, plus sigma_x, sigma_y of the displayed qubit.
    e_ops = sz + [sx[QUBIT], sy[QUBIT]]
    c_ops = [np.sqrt(GAMMA[i]) * sz[i] for i in range(N)]

    closed = mesolve(H, psi0, TIMES, [], e_ops=e_ops, options=SOLVER_OPTIONS)
    dephased = mesolve(H, psi0, TIMES, c_ops, e_ops=e_ops,     # <- c_ops now passed
                       options=SOLVER_OPTIONS)

    sz_closed = np.array(closed.expect[:N])
    sz_deph = np.array(dephased.expect[:N])
    bx, by = (np.asarray(e) for e in dephased.expect[N:])
    bz = sz_deph[QUBIT]

    print_header("Heisenberg spin chain", N=N, h=H_FIELD[0].round(4),
                 J=JX[0].round(4), gamma=GAMMA[0],
                 hilbert_dim=2**N)
    print("  <sigma_z^i>(t_end) closed   :", sz_closed[:, -1].round(4))
    print("  <sigma_z^i>(t_end) dephased :", sz_deph[:, -1].round(4))
    print(f"  total <sum sigma_z> conserved (closed): "
          f"{sz_closed.sum(0)[0]:.4f} -> {sz_closed.sum(0)[-1]:.4f}")
    r0 = np.sqrt(bx**2 + by**2)
    print(f"  spin-0 transverse length |r_perp|: {r0[0]:.3f} -> {r0[-1]:.4f} "
          f"(dephasing envelope e^(-2 gamma t) = {np.exp(-2 * GAMMA[0] * TIMES[-1]):.4f})")

    # ---- first / last spin --------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)
    for ax, data, title in zip(axes, (sz_closed, sz_deph),
                               ("Closed chain (unitary)",
                                rf"Local dephasing $\gamma = {GAMMA[0]}$")):
        ax.plot(TIMES, data[0], label=r"$\langle\sigma_z^{0}\rangle$")
        ax.plot(TIMES, data[-1], label=rf"$\langle\sigma_z^{{{N - 1}}}\rangle$")
        ax.set_ylabel(r"$\langle\sigma_z\rangle$")
        ax.set_title(title)
        ax.legend(loc="lower right")
    axes[-1].set_xlabel("Time")
    fig.tight_layout()
    fm.output(fig, "sz_first_last_closed_vs_dephased")

    # ---- heat map of all spins (magnon propagation) ---------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, data, title in zip(axes, (sz_closed, sz_deph), ("Closed", "Dephased")):
        im = ax.imshow(data, aspect="auto", origin="lower", cmap="RdBu_r",
                       vmin=-1, vmax=1,
                       extent=[TIMES[0], TIMES[-1], -0.5, N - 0.5])
        ax.set_title(rf"{title}: $\langle\sigma_z^i(t)\rangle$")
        ax.set_xlabel("Time")
        ax.grid(False)
    axes[0].set_ylabel("Site i")
    fig.colorbar(im, ax=axes, shrink=0.9)
    fm.output(fig, "sz_heatmap_closed_vs_dephased")

    # ---- Bloch sphere of spin 0 (dephased run) ------------------------------
    fig, sphere = make_bloch(f"Spin {QUBIT} with dephasing")
    sphere.add_points([bx, by, bz], meth="l")
    sphere.render()
    fm.output(fig, "bloch_qubit0")

    fm.bloch_animation(bx, by, bz, TIMES, "bloch_qubit0_animation",
                       title=f"Spin {QUBIT} of the dephased chain")


if __name__ == "__main__":
    main()
