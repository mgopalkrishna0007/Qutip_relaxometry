#!/usr/bin/env python3
"""
Time-dependent Hamiltonian: single-photon source from a Λ-atom in a cavity
==========================================================================

Physics
-------
A three-level Λ atom (e.g. 87Rb) with two ground states |u>, |g> and an
excited state |e> sits in a single-mode cavity:

* a classical **pump pulse** Omega(t) = 9 exp(-(t/5)^2) drives |u> <-> |e>,
* the **cavity** (coupling g) connects |e, n> <-> |g, n+1>.

    H(t) = -g ( sigma_ge† a + a† sigma_ge ) + Omega(t) ( sigma_ue† + sigma_ue ),
    sigma_ge = |g><e|,   sigma_ue = |u><e|.

The system starts in |u, 0>.  The pulse transfers the population to
|g, 1> via the excited state (vacuum-stimulated Raman adiabatic passage,
vSTIRAP); the photon then leaks out of the cavity at rate kappa, producing a
single photon on demand.  Spontaneous emission from |e> (rate gamma,
branching 5/9 to |u> and 4/9 to |g> as for Rb) competes with the process.

Dissipators:   sqrt(kappa) a,  sqrt(5 gamma/9) sigma_ue,  sqrt(4 gamma/9) sigma_ge.

The probability that the photon is emitted through the cavity is

    P_photon = kappa * integral <a†a>(t) dt.

This script is the completed version of ``timedependHam_qutip.py`` (which
solved the model but never plotted or analysed the result).

Outputs (figures/lambda_atom_photon_source/)
--------------------------------------------
* ``vstirap_populations.png`` -- pump pulse, populations and photon emission

Run
---
    python simulations/02_lindblad_master_equation/lambda_atom_photon_source.py [--no-show]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import basis, destroy, mesolve, num, qeye, tensor

from qrelax import print_header, setup

# --------------------------------------------------------------------------- #
# Parameters (arbitrary units, as in the QuTiP documentation example)
# --------------------------------------------------------------------------- #
N = 2              # cavity truncation: 0 or 1 photon is enough here
KAPPA = 1.5        # cavity decay rate
GAMMA = 6.0        # atomic spontaneous-emission rate from |e>
G = 5.0            # atom–cavity coupling (e <-> g)
OMEGA0 = 9.0       # peak pump Rabi amplitude (u <-> e)
T_PULSE = 5.0      # pump pulse width
TLIST = np.linspace(-15, 15, 600)

# Atomic levels (3-dimensional Hilbert space)
USTATE = basis(3, 0)     # initial ground state |u>
EXCITED = basis(3, 1)    # excited state |e>
GROUND = basis(3, 2)     # final ground state |g>


def pump(t):
    """Gaussian pump-pulse envelope Omega(t)."""
    return OMEGA0 * np.exp(-(t / T_PULSE) ** 2)


def main():
    fm, _ = setup(__file__, __doc__)

    # ---- operators on cavity ⊗ atom ----------------------------------------
    sigma_ge = tensor(qeye(N), GROUND * EXCITED.dag())     # |g><e|
    sigma_ue = tensor(qeye(N), USTATE * EXCITED.dag())     # |u><e|
    a = tensor(destroy(N), qeye(3))
    ada = tensor(num(N), qeye(3))

    c_ops = [
        np.sqrt(KAPPA) * a,                      # cavity output (the photon)
        np.sqrt(5 * GAMMA / 9) * sigma_ue,       # e -> u spontaneous emission
        np.sqrt(4 * GAMMA / 9) * sigma_ge,       # e -> g spontaneous emission
    ]

    # ---- time-dependent Hamiltonian  H = H0 + Omega(t) H1 ------------------
    H0 = -G * (sigma_ge.dag() * a + a.dag() * sigma_ge)
    H1 = sigma_ue.dag() + sigma_ue
    H = [H0, [H1, pump]]

    psi0 = tensor(basis(N, 0), USTATE)
    proj = lambda ket: ket * ket.dag()
    e_ops = {
        "n": ada,
        "u0": proj(tensor(basis(N, 0), USTATE)),     # |u, 0>
        "e0": proj(tensor(basis(N, 0), EXCITED)),    # |e, 0>
        "g1": proj(tensor(basis(N, 1), GROUND)),     # |g, 1>
        "g0": proj(tensor(basis(N, 0), GROUND)),     # |g, 0>  (photon gone)
    }
    out = mesolve(H, psi0, TLIST, c_ops, e_ops=e_ops,
                  options={"atol": 1e-10, "rtol": 1e-8})
    ex = {k: np.real(v) for k, v in out.e_data.items()}

    # ---- photon-emission probability ----------------------------------------
    rate = KAPPA * ex["n"]                                  # photon flux
    p_photon = np.concatenate([[0.0], np.cumsum(
        0.5 * (rate[1:] + rate[:-1]) * np.diff(TLIST))])    # trapezoid rule

    print_header("Λ-atom single-photon source (vSTIRAP)",
                 kappa=KAPPA, gamma=GAMMA, g=G, Omega0=OMEGA0)
    print(f"  photon emitted through cavity : P = {p_photon[-1]:.4f}")
    print(f"  final populations: |u,0> = {ex['u0'][-1]:.4f}, "
          f"|g,0> = {ex['g0'][-1]:.4f}, |e,0> = {ex['e0'][-1]:.2e}")
    print(f"  peak photon flux kappa<n> = {rate.max():.4f} at t = "
          f"{TLIST[np.argmax(rate)]:.2f}")

    # ---- plots ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2, 1.5]})
    axes[0].plot(TLIST, pump(TLIST), color="purple")
    axes[0].set_ylabel(r"$\Omega(t)$")
    axes[0].set_title("Pump pulse")

    ax = axes[1]
    ax.plot(TLIST, ex["u0"], label=r"$|u,0\rangle$")
    ax.plot(TLIST, ex["e0"], label=r"$|e,0\rangle$")
    ax.plot(TLIST, ex["g1"], label=r"$|g,1\rangle$ (photon in cavity)")
    ax.plot(TLIST, ex["g0"], label=r"$|g,0\rangle$ (photon emitted)")
    ax.plot(TLIST, ex["n"], "k:", label=r"$\langle a^\dagger a\rangle$")
    ax.set_ylabel("Population")
    ax.set_title("Atom–cavity populations")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))

    ax = axes[2]
    ax.plot(TLIST, rate, label=r"photon flux $\kappa\langle a^\dagger a\rangle$")
    ax.plot(TLIST, p_photon, "--", label=r"emitted probability $\int\kappa\langle n\rangle dt$")
    ax.set_xlabel("Time")
    ax.set_ylabel("Emission")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fm.output(fig, "vstirap_populations")


if __name__ == "__main__":
    main()
