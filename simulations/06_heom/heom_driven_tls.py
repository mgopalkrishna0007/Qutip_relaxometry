#!/usr/bin/env python3
"""
Driven qubit in a strongly coupled Drude–Lorentz bath (HEOM)
============================================================

Physics
-------
The Hierarchical Equations of Motion (HEOM) solve the reduced dynamics of a
system linearly coupled to a Gaussian bosonic bath **without** the Born,
Markov or secular approximations.  The bath correlation function is expanded
in exponentials,

    C(t) = sum_k c_k exp(-nu_k t),

and the influence of the bath is carried by a hierarchy of auxiliary density
operators (ADOs) truncated at ``max_depth``.

Bath: Drude–Lorentz (overdamped Brownian) spectral density

    J(w) = 2 lambda gamma w / (gamma^2 + w^2),

with reorganisation energy lambda, cut-off gamma and temperature T.  Two
expansions of the Bose function are compared:

* **Matsubara** (``DrudeLorentzBath``): exact poles, slow convergence at low T;
* **Padé** (``DrudeLorentzPadeBath``): rational approximation that converges
  with far fewer terms Nk.

System: a resonantly driven qubit with pure-dephasing coupling Q = sigma_z

    H(t) = (omega/2) sigma_z + A cos(omega_d t) sigma_x ,

starting in |+> = (|0> + |1>)/sqrt(2).  We monitor the populations P_00,
P_11 and the coherence rho_01; the bath damps the Rabi oscillation and the
coherence.  The coupling lambda = 0.8 is far beyond the weak-coupling regime
where a Bloch-Redfield treatment would be justified.

Bug fixes w.r.t. the original ``heom1_1.py``
--------------------------------------------
* ``rho0 = 0.5 * (|0> + |1>).unit()`` followed by ``rho0 * rho0.dag()``
  produced a density matrix with **trace 0.25** (the 0.5 was applied after
  normalisation), so every population was 4x too small.  rho0 is now the
  normalised projector |+><+|.
* The solver was run twice (first on a throw-away 3-point time grid) and the
  Matsubara bath was silently overwritten by the Padé bath; now both
  expansions are run deliberately and compared.
* ~100 lines of commented-out duplicate code removed.

Outputs (figures/heom_driven_tls/)
----------------------------------
* ``heom_populations_coherence.png``

Run
---
    python simulations/06_heom/heom_driven_tls.py [--no-show]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import QobjEvo, basis, mesolve, sigmax, sigmaz
from qutip.solver.heom import DrudeLorentzBath, DrudeLorentzPadeBath, HEOMSolver

from qrelax import print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
OMEGA = 1.0          # qubit splitting
A = 0.5              # drive amplitude
OMEGA_D = 1.0        # drive frequency (resonant)
GAMMA_C = 0.5        # bath cut-off frequency
LAM = 0.8            # bath coupling strength (reorganisation energy)
T_BATH = 0.5         # bath temperature
NK = 2               # number of exponents kept in the expansion
MAX_DEPTH = 5        # hierarchy truncation
TLIST = np.linspace(0, 40, 800)
HEOM_OPTIONS = {"nsteps": 150_000, "store_states": False, "progress_bar": False}


def drive_coeff(t):
    """Classical drive A cos(omega_d t).

    (QuTiP 5 coefficient signature f(t, **kwargs); the old f(t, args) form
    used originally is deprecated and will be removed in QuTiP 5.5.)
    """
    return A * np.cos(OMEGA_D * t)


def main():
    fm, _ = setup(__file__, __doc__)

    H0 = 0.5 * OMEGA * sigmaz()
    H_sys = QobjEvo([H0, [sigmax(), drive_coeff]])

    plus = (basis(2, 0) + basis(2, 1)).unit()
    rho0 = plus * plus.dag()                          # Tr = 1 (bug fix)
    Q = sigmaz()                                      # system–bath coupling

    e_ops = {
        "11": basis(2, 0) * basis(2, 0).dag(),        # P_00  (upper level |0>)
        "22": basis(2, 1) * basis(2, 1).dag(),        # P_11
        "12": basis(2, 0) * basis(2, 1).dag(),        # rho_01 coherence
    }

    baths = {
        "Matsubara": DrudeLorentzBath(Q, LAM, GAMMA_C, T_BATH, NK),
        "Padé": DrudeLorentzPadeBath(Q, LAM, GAMMA_C, T_BATH, NK),
    }
    results = {}
    for name, bath in baths.items():
        solver = HEOMSolver(H_sys, bath, max_depth=MAX_DEPTH, options=HEOM_OPTIONS)
        res = solver.run(rho0, TLIST, e_ops=e_ops)
        results[name] = {k: np.asarray(v) for k, v in res.e_data.items()}

    # Reference without bath (unitary driven dynamics).
    free = mesolve(H_sys, rho0, TLIST, e_ops=list(e_ops.values()))
    free = dict(zip(e_ops, (np.asarray(v) for v in free.expect)))

    m, p = results["Matsubara"], results["Padé"]
    print_header("HEOM: driven qubit in a Drude–Lorentz bath",
                 lambda_=LAM, gamma=GAMMA_C, T=T_BATH, Nk=NK, max_depth=MAX_DEPTH,
                 drive=f"A={A}, omega_d={OMEGA_D}")
    print(f"  Tr(rho0) = {rho0.tr():.3f}")
    for name, r in results.items():
        print(f"  {name:<9s}: P00(t_end) = {r['11'][-1].real:.4f}, "
              f"P11(t_end) = {r['22'][-1].real:.4f}, "
              f"|rho01|(t_end) = {abs(r['12'][-1]):.4f}, "
              f"trace = {(r['11'][-1] + r['22'][-1]).real:.6f}")
    print(f"  max |P00_Matsubara - P00_Pade| = {np.max(np.abs(m['11'] - p['11'])):.2e}")
    print(f"  no bath:   |rho01|(t_end) = {abs(free['12'][-1]):.4f}")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax = axes[0]
    ax.plot(TLIST, p["11"].real, "g", lw=2, label=r"$P_{00}$ (HEOM, Padé)")
    ax.plot(TLIST, p["22"].real, "b", lw=2, label=r"$P_{11}$ (HEOM, Padé)")
    ax.plot(TLIST, m["11"].real, "k--", lw=1, label="Matsubara expansion")
    ax.plot(TLIST, m["22"].real, "k--", lw=1)
    ax.plot(TLIST, free["11"].real, color="gray", lw=0.8, alpha=0.6,
            label=r"$P_{00}$ without bath")
    ax.set_ylabel("Population")
    ax.set_title(rf"HEOM dynamics, $\lambda={LAM}$, $\gamma={GAMMA_C}$, $T={T_BATH}$")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))

    ax = axes[1]
    ax.plot(TLIST, p["12"].real, "r", lw=2, label=r"Re $\rho_{01}$ (Padé)")
    ax.plot(TLIST, np.abs(p["12"]), "r:", lw=1.5, label=r"$|\rho_{01}|$ (Padé)")
    ax.plot(TLIST, np.abs(free["12"]), color="gray", lw=0.8, alpha=0.6,
            label=r"$|\rho_{01}|$ without bath")
    ax.set_xlabel("Time")
    ax.set_ylabel("Coherence")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fm.output(fig, "heom_populations_coherence")


if __name__ == "__main__":
    main()
