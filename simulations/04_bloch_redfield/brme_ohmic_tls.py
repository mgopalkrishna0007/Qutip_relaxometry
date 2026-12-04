#!/usr/bin/env python3
"""
Bloch-Redfield relaxation of a tilted qubit in an Ohmic bath
============================================================

Physics
-------
Qubit Hamiltonian with tunnelling delta and bias eps0,

    H = -(delta/2) sigma_x - (eps0/2) sigma_z ,
    qubit frequency  w_q = sqrt(delta^2 + eps0^2),

coupled through A = sigma_x to a bath with an **Ohmic** zero-temperature
noise spectrum (QuTiP documentation convention)

    S(w) = (gamma1/2) (w / 2 pi) Theta(w)   for w != 0,
    S(0) = gamma1                            (pure-dephasing noise).

In the eigenbasis of H the coupling has both a transverse part
(|A_01| = eps0/w_q, drives relaxation at rate  Gamma_1 = |A_01|^2 S(w_q))
and a longitudinal part (A_00 - A_11 ∝ delta/w_q, which together with S(0)
causes pure dephasing).  Because the bath is at T = 0, the qubit relaxes to
its **ground state**, whose Bloch vector points along  n = (delta, 0, eps0)/w_q.

The Redfield tensor R is built explicitly with ``bloch_redfield_tensor`` and
the dynamics d rho/dt = R rho are integrated with ``mesolve``; the result is
cross-checked against ``brmesolve``.

Bug fixes w.r.t. the original ``Bloch-Redfield_TLS.py``
------------------------------------------------------
* ``bloch_redfield_tensor`` returns R in the **eigenbasis** of H by
  default, but the initial state and the e_ops were given in the
  computational basis.  For the original H = 10 pi sigma_z the eigenbasis
  ordering is swapped, so <sigma_z> came out with the wrong sign (error up to
  2.0).  Now ``fock_basis=True`` is used and the result matches ``brmesolve``
  to ~1e-13.
* The Hamiltonian (10 pi sigma_z) did not use delta and eps0, while the
  "effective field" arrow was computed from them.  H now uses the parameters,
  and the arrow marks the T = 0 steady state (ground state).
* The animation block was duplicated; it now appears once.

Outputs (figures/brme_ohmic_tls/)
---------------------------------
* ``ohmic_spectrum.png``
* ``expectation_values.png``
* ``bloch_trajectory.png``
* ``bloch_animation.gif``  (with ``--save-anim``)

Run
---
    python simulations/04_bloch_redfield/brme_ohmic_tls.py [--no-show] [--save-anim]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import (basis, bloch_redfield_tensor, brmesolve, mesolve, sigmax,
                   sigmay, sigmaz)

from qrelax import make_bloch, print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
DELTA = 0.2 * 2 * np.pi        # tunnelling
EPS0 = 1.0 * 2 * np.pi         # bias
GAMMA1 = 0.5                   # bath coupling strength
TLIST = np.linspace(0, 15.0, 400)
PSI0 = (2 * basis(2, 0) + basis(2, 1)).unit()


def ohmic_spectrum(w):
    """Ohmic T = 0 noise spectrum S(w); S(0) = gamma1 adds pure dephasing."""
    if w == 0.0:
        return GAMMA1
    return GAMMA1 / 2 * (w / (2 * np.pi)) * (w > 0.0)


def main():
    fm, _ = setup(__file__, __doc__)

    H = -DELTA / 2.0 * sigmax() - EPS0 / 2.0 * sigmaz()
    a_ops = [(sigmax(), ohmic_spectrum)]
    e_ops = [sigmax(), sigmay(), sigmaz()]

    # ---- Redfield tensor in the computational (Fock) basis -----------------
    R = bloch_redfield_tensor(H, a_ops, fock_basis=True)
    result = mesolve(R, PSI0, TLIST, e_ops=e_ops)        # d rho/dt = R rho
    sx, sy, sz = (np.asarray(e) for e in result.expect)

    # ---- cross-check with brmesolve ----------------------------------------
    ref = brmesolve(H, PSI0, TLIST, a_ops, e_ops=e_ops)
    dev = max(np.max(np.abs(np.asarray(ref.expect[i]) - c))
              for i, c in enumerate((sx, sy, sz)))

    w_q = np.hypot(DELTA, EPS0)
    n_ground = np.array([DELTA, 0.0, EPS0]) / w_q
    gamma_1 = (EPS0 / w_q) ** 2 * ohmic_spectrum(w_q)    # |A_01|^2 S(w_q)

    print_header("Bloch-Redfield: tilted qubit in an Ohmic bath",
                 delta=f"{DELTA:.4f}", eps0=f"{EPS0:.4f}", gamma1=GAMMA1,
                 w_q=f"{w_q:.4f}", predicted_Gamma1=f"{gamma_1:.4f}",
                 predicted_T1=f"{1 / gamma_1:.3f}")
    print("  Redfield tensor R (Fock basis) =")
    print(np.array2string(R.full(), precision=3, suppress_small=True))
    print(f"  max |mesolve(R) - brmesolve| = {dev:.2e}")
    print(f"  final Bloch vector  = ({sx[-1]:.4f}, {sy[-1]:.4f}, {sz[-1]:.4f})")
    print(f"  ground-state vector = {n_ground.round(4)}")
    assert dev < 1e-6

    # Longitudinal component along n relaxes as 1 - C exp(-Gamma_1 t).
    proj = n_ground[0] * sx + n_ground[2] * sz
    mask = TLIST > 1.0
    slope = np.polyfit(TLIST[mask], np.log(np.abs(1 - proj[mask])), 1)[0]
    print(f"  fitted relaxation rate of <n.sigma> = {-slope:.4f} "
          f"(Fermi golden rule: {gamma_1:.4f})")

    # ---- plots ------------------------------------------------------------------
    w = np.linspace(-2 * w_q, 2 * w_q, 400)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(w, [ohmic_spectrum(x) for x in w], lw=2)
    ax.axvline(w_q, color="r", ls="--", label=rf"$\omega_q = {w_q:.2f}$")
    ax.plot([0], [GAMMA1], "ko", label=r"$S(0)=\gamma_1$ (dephasing)")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$S(\omega)$")
    ax.set_title("Ohmic zero-temperature noise spectrum")
    ax.legend()
    fig.tight_layout()
    fm.output(fig, "ohmic_spectrum")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(TLIST, sx, label=r"$\langle\sigma_x\rangle$")
    ax.plot(TLIST, sy, label=r"$\langle\sigma_y\rangle$")
    ax.plot(TLIST, sz, label=r"$\langle\sigma_z\rangle$")
    ax.plot(TLIST, proj, "k--", lw=1.2, label=r"$\langle\hat n\cdot\vec\sigma\rangle$ (along ground state)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Expectation value")
    ax.set_title("Bloch-Redfield dynamics, Ohmic bath at $T=0$")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fm.output(fig, "expectation_values")

    fig, sphere = make_bloch("Relaxation to the ground state (red)")
    sphere.vector_color = ["#d62728"]
    sphere.add_points([sx, sy, sz], meth="l")
    sphere.add_vectors(n_ground)
    sphere.render()
    fm.output(fig, "bloch_trajectory")

    fm.bloch_animation(sx, sy, sz, TLIST, "bloch_animation",
                       title="Bloch-Redfield dynamics", fixed_vectors=[n_ground])


if __name__ == "__main__":
    main()
