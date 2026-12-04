#!/usr/bin/env python3
"""
Heisenberg spin chain with one spin coupled to a non-Markovian bath (HEOM)
==========================================================================

Physics
-------
Same XYZ Heisenberg chain as ``heisenberg_spin_chain.py``,

    H = -1/2 sum_i h_i sigma_z^i
        -1/2 sum_n [Jx sigma_x^n sigma_x^{n+1} + Jy sigma_y^n sigma_y^{n+1}
                    + Jz sigma_z^n sigma_z^{n+1}],

but now only **spin 0** is coupled, through Q = sigma_z^0, to a structured
Drude–Lorentz bath J(w) = 2 lambda gamma w / (gamma^2 + w^2) at temperature T.
The bath is treated exactly with the Hierarchical Equations of Motion
(Padé expansion, Nk terms, hierarchy depth ``max_depth``), i.e. memory
effects and system–bath correlations are retained.

What to look for
----------------
* The transverse Bloch components <sigma_x^0>, <sigma_y^0> of the coupled
  spin dephase (the bath "measures" sigma_z^0), while its precession at
  frequency h continues.
* The magnon launched from spin 0 still propagates to spins 1, 2, ...,
  but because its phase is scrambled every time it passes spin 0 the
  coherent finite-size revivals of <sigma_z^i> are washed out and the
  magnetisation settles towards a quasi-stationary distribution (although
  Q = sigma_z^0 itself commutes with sigma_z^0, it does not commute with
  the exchange terms that move the magnon).
* Convergence check: the same simulation with a shallower hierarchy.

Origin
------
This model existed only as a commented-out block at the end of
``spin_chain_qutip.py``; it is now a runnable, documented script.

Outputs (figures/heom_spin_chain/)
----------------------------------
* ``heom_sz_dynamics.png``      -- <sigma_z^i>(t) for spins 0, 1, 2
* ``heom_bloch_components.png`` -- <sigma_x,y,z^0>(t), HEOM vs closed chain

Run
---
    python simulations/06_heom/heom_spin_chain.py [--no-show]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import basis, mesolve, sigmax, sigmay, sigmaz, tensor
from qutip.solver.heom import DrudeLorentzPadeBath, HEOMSolver

from qrelax import embed, print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
N = 5                                   # number of spins
H_FIELD = 2 * np.pi * np.ones(N)        # local fields
J = 0.2 * np.pi                         # isotropic exchange (Jx = Jy = Jz)
GAMMA_C = 0.5                           # bath cut-off frequency
LAM = 0.1                               # bath coupling strength
T_BATH = 0.5                            # bath temperature
NK = 2                                  # Padé terms
MAX_DEPTH = 5                           # hierarchy depth
MAX_DEPTH_CHECK = 3                     # shallower hierarchy for convergence check
TLIST = np.linspace(0, 30, 1000)
HEOM_OPTIONS = {"nsteps": 150_000, "store_states": False, "progress_bar": False}


def build_chain():
    dims = [2] * N
    sx = [embed(sigmax(), i, dims) for i in range(N)]
    sy = [embed(sigmay(), i, dims) for i in range(N)]
    sz = [embed(sigmaz(), i, dims) for i in range(N)]
    H = 0
    for i in range(N):
        H += -0.5 * H_FIELD[i] * sz[i]
    for n in range(N - 1):
        H += -0.5 * J * (sx[n] * sx[n + 1] + sy[n] * sy[n + 1] + sz[n] * sz[n + 1])
    psi0 = tensor([(basis(2, 0) + basis(2, 1)).unit()] + [basis(2, 0)] * (N - 1))
    return H, psi0 * psi0.dag(), sx, sy, sz


def main():
    fm, _ = setup(__file__, __doc__)
    H, rho0, sx, sy, sz = build_chain()

    e_ops = {"sz0": sz[0], "sz1": sz[1], "sz2": sz[2], "sx0": sx[0], "sy0": sy[0]}
    bath = DrudeLorentzPadeBath(sz[0], LAM, GAMMA_C, T_BATH, NK)

    def run_heom(depth):
        solver = HEOMSolver(H, bath, max_depth=depth, options=HEOM_OPTIONS)
        res = solver.run(rho0, TLIST, e_ops=e_ops)
        return {k: np.real(np.asarray(v)) for k, v in res.e_data.items()}

    heom = run_heom(MAX_DEPTH)
    heom_check = run_heom(MAX_DEPTH_CHECK)
    closed = mesolve(H, rho0, TLIST, e_ops=list(e_ops.values()),
                     options={"atol": 1e-10, "rtol": 1e-8})
    closed = dict(zip(e_ops, (np.real(np.asarray(v)) for v in closed.expect)))

    conv = max(np.max(np.abs(heom[k] - heom_check[k])) for k in e_ops)
    r_perp = np.hypot(heom["sx0"], heom["sy0"])
    print_header("HEOM spin chain (bath on spin 0)", N=N, J=f"{J:.4f}",
                 lambda_=LAM, gamma=GAMMA_C, T=T_BATH, Nk=NK, max_depth=MAX_DEPTH)
    print(f"  max deviation depth {MAX_DEPTH} vs depth {MAX_DEPTH_CHECK}: {conv:.2e}")
    print(f"  spin-0 transverse |r_perp|: {r_perp[0]:.3f} -> {r_perp[-1]:.4f} "
          f"(closed chain: {np.hypot(closed['sx0'], closed['sy0'])[-1]:.4f})")
    for k in ("sz0", "sz1", "sz2"):
        print(f"  <{k}>(t_end): HEOM = {heom[k][-1]:.4f}, closed = {closed[k][-1]:.4f}")

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, color in zip(range(3), ("C0", "C1", "C2")):
        ax.plot(TLIST, heom[f"sz{i}"], color=color, lw=2, label=f"spin {i} (HEOM)")
        ax.plot(TLIST, closed[f"sz{i}"], color=color, lw=0.8, ls="--",
                label=f"spin {i} (no bath)")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$\langle\sigma_z\rangle$")
    ax.set_title("Open quantum spin chain dynamics (HEOM, bath on spin 0)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fm.output(fig, "heom_sz_dynamics")

    fig, ax = plt.subplots(figsize=(10, 5))
    for k, label in (("sx0", r"$\langle\sigma_x^0\rangle$"),
                     ("sy0", r"$\langle\sigma_y^0\rangle$"),
                     ("sz0", r"$\langle\sigma_z^0\rangle$")):
        ax.plot(TLIST, heom[k], lw=1.4, label=label + " HEOM")
    ax.plot(TLIST, r_perp, "k-", lw=1.5, label=r"$|r_\perp|$ HEOM")
    ax.plot(TLIST, np.hypot(closed["sx0"], closed["sy0"]), "k--", lw=1,
            label=r"$|r_\perp|$ no bath")
    ax.set_xlabel("Time")
    ax.set_ylabel("Expectation value")
    ax.set_title("Bloch-vector components of spin 0")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fm.output(fig, "heom_bloch_components")


if __name__ == "__main__":
    main()
