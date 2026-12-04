#!/usr/bin/env python3
"""
Bloch-Redfield with time-dependent system–bath coupling (and a driven qubit)
============================================================================

Physics
-------
A harmonic oscillator H = a†a (frequency 1) couples to a zero-temperature
bath through  A(t) = sqrt(kappa e^{-t}) (a + a†)  -- the coupling is switched
off exponentially in time.  With a flat emission spectrum S(w) = Theta(w)
the Bloch-Redfield equation reduces to amplitude damping with a
time-dependent rate kappa e^{-t}, so

    d<n>/dt = -kappa e^{-t} <n>   =>   <n>(t) = n0 exp[-kappa (1 - e^{-t})].

The occupation therefore does **not** decay to zero but freezes at
n0 e^{-kappa} once the coupling has vanished.  The script verifies this
analytic result (part A), shows the same physics for a truncated two-level
version N = 2 (part B, undriven), and then adds a resonant classical drive
sin(t)(a + a†) to the two-level system (part B, driven) -- a case with no
simple closed form, where ``brmesolve`` re-diagonalises the time-dependent
Hamiltonian at every step.

Both the coupling operator and the Hamiltonian are given in QuTiP's
list format ``[Qobj, coefficient]``; here the coefficients are plain Python
functions (string coefficients such as ``'sqrt(kappa*exp(-t))'`` also work but
need Cython for speed).

Changes w.r.t. the original files
---------------------------------
``BlochRedfield_TLS_timedependent.py`` (N = 10, undriven) and
``Bloch-Redfield_TLS_timedependent.py`` (N = 2, driven) are merged here.
The driven N = 2 version compared its result with the analytic formula for
the *undriven* N = 10 oscillator (prefactor 9 from n0 = 9), which does not
apply; the comparison is now made only where it is valid.  The files were
also misnamed "TLS" although part A is a 10-level oscillator.

Outputs (figures/brme_time_dependent_coupling/)
-----------------------------------------------
* ``damped_oscillator_vs_analytic.png``

Run
---
    python simulations/04_bloch_redfield/brme_time_dependent_coupling.py [--no-show]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import QobjEvo, basis, brmesolve, destroy

from qrelax import print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
KAPPA = 0.2                       # initial coupling strength
TLIST = np.linspace(0, 10, 300)


def coupling_envelope(t):
    """Amplitude of the system–bath coupling, sqrt(kappa e^{-t})."""
    return np.sqrt(KAPPA * np.exp(-t))


def flat_emission_spectrum(w):
    """S(w) = 1 for w >= 0 (emission only: zero temperature)."""
    return 1.0 * (w >= 0)


def drive(t):
    """Resonant classical drive on (a + a†)."""
    return np.sin(t)


def analytic_occupation(n0, t):
    """<n>(t) = n0 exp[-kappa (1 - e^{-t})]."""
    return n0 * np.exp(-KAPPA * (1.0 - np.exp(-t)))


def run(N, n0, driven=False):
    """Solve the Bloch-Redfield equation for an N-level truncated oscillator."""
    a = destroy(N)
    x = a + a.dag()
    H = a.dag() * a
    if driven:
        H = QobjEvo([H, [x, drive]])
    a_ops = [(QobjEvo([x, coupling_envelope]), flat_emission_spectrum)]
    out = brmesolve(H, basis(N, n0), TLIST, a_ops, e_ops=[a.dag() * a],
                    options={"atol": 1e-10, "rtol": 1e-8})
    return np.real(out.expect[0])


def main():
    fm, _ = setup(__file__, __doc__)

    n_osc = run(N=10, n0=9)                       # part A: oscillator from |9>
    n_qb = run(N=2, n0=1)                         # part B: two-level, undriven
    n_qb_drive = run(N=2, n0=1, driven=True)      # part B: two-level, driven

    exact_osc = analytic_occupation(9, TLIST)
    exact_qb = analytic_occupation(1, TLIST)
    err_osc = np.max(np.abs(n_osc - exact_osc))
    err_qb = np.max(np.abs(n_qb - exact_qb))

    print_header("Bloch-Redfield with time-dependent coupling", kappa=KAPPA)
    print(f"  A) N=10, n0=9: <n>(t_end) = {n_osc[-1]:.5f}, "
          f"analytic = {exact_osc[-1]:.5f}, max error = {err_osc:.2e}")
    print(f"     frozen limit n0*exp(-kappa) = {9 * np.exp(-KAPPA):.5f}")
    print(f"  B) N=2 undriven: max error vs analytic = {err_qb:.2e}")
    print(f"     N=2 driven:   <n>(t_end) = {n_qb_drive[-1]:.4f}, "
          f"min/max over run = {n_qb_drive.min():.3f}/{n_qb_drive.max():.3f}")
    assert err_osc < 1e-4 and err_qb < 1e-4

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    ax.plot(TLIST, n_osc, lw=2.5, alpha=0.7, label="Bloch-Redfield (numerical)")
    ax.plot(TLIST, exact_osc, "k--", lw=1.2, label=r"$n_0\,e^{-\kappa(1-e^{-t})}$")
    ax.axhline(9 * np.exp(-KAPPA), color="gray", ls=":",
               label=r"frozen limit $n_0 e^{-\kappa}$")
    ax.set_title(r"A) Oscillator $N=10$, $|n_0=9\rangle$")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$\langle a^\dagger a\rangle$")
    ax.legend()

    ax = axes[1]
    ax.plot(TLIST, n_qb, lw=2.5, alpha=0.7, label="undriven (numerical)")
    ax.plot(TLIST, exact_qb, "k--", lw=1.2, label="undriven (analytic)")
    ax.plot(TLIST, n_qb_drive, lw=1.5, label=r"driven, $+\sin(t)(a+a^\dagger)$")
    ax.set_title(r"B) Two-level truncation $N=2$, $|1\rangle$")
    ax.set_xlabel("Time")
    ax.set_ylabel("Excited-state population")
    ax.legend()
    fig.tight_layout()
    fm.output(fig, "damped_oscillator_vs_analytic")


if __name__ == "__main__":
    main()
