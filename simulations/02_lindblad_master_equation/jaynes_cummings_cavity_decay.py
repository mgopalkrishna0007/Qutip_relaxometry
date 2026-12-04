#!/usr/bin/env python3
"""
Jaynes–Cummings dynamics with cavity decay (``mesolve``)
=========================================================

Physics
-------
A two-level atom coupled to a single cavity mode (rotating-wave
approximation, hbar = 1):

    H = w_c a†a + w_a sigma_+ sigma_- + g (sigma_- a† + sigma_+ a).

H conserves the excitation number  N = a†a + sigma_+ sigma_-  and couples
|g, n> <-> |e, n-1>  with Rabi frequency 2 g sqrt(n).  Starting from
|g, n0> on resonance (w_c = w_a), the lossless atomic excitation is

    P_e(t) = sin^2(g sqrt(n0) t).

Cavity loss is added with the Lindblad operator  L = sqrt(kappa) a, which
removes photons one at a time; the Rabi oscillation is damped and its
frequency drifts downwards as the photon number decreases (sqrt(n) scaling).

This script is the cleaned-up version of the former ``learning_qutip.py``.

Outputs (figures/jaynes_cummings_cavity_decay/)
-----------------------------------------------
* ``jc_cavity_decay.png`` -- <n>(t) and P_e(t) with and without cavity loss,
  lossless case compared with the analytic sin^2 law.

Run
---
    python simulations/02_lindblad_master_equation/jaynes_cummings_cavity_decay.py [--no-show]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import destroy, fock, mesolve, qeye, tensor

from qrelax import print_header, setup

# --------------------------------------------------------------------------- #
# Parameters (angular frequencies, hbar = 1)
# --------------------------------------------------------------------------- #
N_CAV = 10                 # cavity Fock-space truncation (0 ... 9 photons)
N0 = 5                     # initial photon number
WC = 2 * np.pi * 1.0       # cavity frequency
WA = 2 * np.pi * 1.0       # atomic frequency (resonant)
G = 2 * np.pi * 0.25       # atom–cavity coupling
KAPPA = 0.8                # cavity energy-decay rate
TIMES = np.linspace(0.0, 10.0, 500)


def build_operators():
    """Atom ⊗ cavity operators.  Atom basis: |0> = ground, |1> = excited."""
    a = tensor(qeye(2), destroy(N_CAV))      # cavity annihilation
    sm = tensor(destroy(2), qeye(N_CAV))     # atomic lowering |e> -> |g>
    return a, sm


def main():
    fm, _ = setup(__file__, __doc__)
    a, sm = build_operators()

    # Jaynes–Cummings Hamiltonian (RWA)
    H = WC * a.dag() * a + WA * sm.dag() * sm + G * (sm * a.dag() + sm.dag() * a)
    psi0 = tensor(fock(2, 0), fock(N_CAV, N0))     # atom in |g>, cavity in |n0>
    e_ops = [a.dag() * a, sm.dag() * sm]

    lossy = mesolve(H, psi0, TIMES, [np.sqrt(KAPPA) * a], e_ops=e_ops)
    lossless = mesolve(H, psi0, TIMES, [], e_ops=e_ops,
                       options={"atol": 1e-10, "rtol": 1e-8})

    pe_exact = np.sin(G * np.sqrt(N0) * TIMES) ** 2
    err = np.max(np.abs(lossless.expect[1] - pe_exact))
    total_exc = lossy.expect[0] + lossy.expect[1]
    print_header("Jaynes–Cummings with cavity decay",
                 n0=N0, g=f"{G:.4f}", kappa=KAPPA,
                 vacuum_rabi_period=f"{np.pi / (G * np.sqrt(N0)):.4f}",
                 lossless_max_err_vs_sin2=f"{err:.2e}")
    print(f"  lossy:  <n>(t_end) = {lossy.expect[0][-1]:.4f},"
          f"  P_e(t_end) = {lossy.expect[1][-1]:.4f}")
    print(f"  excitation number N(t) decays from {total_exc[0]:.2f} "
          f"to {total_exc[-1]:.4f}")
    assert err < 1e-5

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax = axes[0]
    ax.plot(TIMES, lossless.expect[0], label=r"$\langle a^\dagger a\rangle$")
    ax.plot(TIMES, lossless.expect[1], label=r"$P_e$ (mesolve)")
    ax.plot(TIMES, pe_exact, "k--", lw=1, label=r"$\sin^2(g\sqrt{n_0}\,t)$")
    ax.set_title(rf"Lossless ($\kappa=0$), initial state $|g, {N0}\rangle$")
    ax.set_ylabel("Expectation value")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))

    ax = axes[1]
    ax.plot(TIMES, lossy.expect[0], label=r"$\langle a^\dagger a\rangle$")
    ax.plot(TIMES, lossy.expect[1], label=r"$P_e$")
    ax.plot(TIMES, total_exc, "k:", label=r"$N = \langle a^\dagger a\rangle + P_e$")
    ax.set_title(rf"With cavity decay $\kappa = {KAPPA}$")
    ax.set_xlabel("Time")
    ax.set_ylabel("Expectation value")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fm.output(fig, "jc_cavity_decay")


if __name__ == "__main__":
    main()
