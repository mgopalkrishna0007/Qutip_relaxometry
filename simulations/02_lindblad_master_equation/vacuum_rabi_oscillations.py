#!/usr/bin/env python3
"""
Vacuum Rabi oscillations of an atom in a leaky cavity at T = 0 and T > 0
=========================================================================

Physics
-------
Resonant atom–cavity system (w_a = w_c) with coupling g, cavity decay kappa
and atomic spontaneous emission gamma:

    H_RWA = w_c a†a + (w_a/2) sigma_z + g (a† sigma_- + a sigma_+)
    H_full = w_c a†a + (w_a/2) sigma_z + g (a† + a)(sigma_- + sigma_+)

Dissipators for a cavity in contact with a bath of mean occupation n_th:

    L_1 = sqrt(kappa (1 + n_th)) a        (photon loss)
    L_2 = sqrt(kappa n_th) a†             (thermal photon gain)
    L_3 = sqrt(gamma) sigma_-             (spontaneous emission)

Starting from |e, 0> the single excitation is exchanged coherently between
atom and cavity at the vacuum Rabi frequency 2g; without dissipation

    P_e(t) = cos^2(g t)    (checked numerically below).

At finite temperature thermal photons enter the cavity, so the atom and
cavity no longer relax to the vacuum: <n> tends to n_th and the atom is
re-excited.

Note on the atomic basis: QuTiP's ``sigmaz()`` has |0> as its +1 eigenstate,
so here |0> is the *excited* atomic state and the lowering operator is
``destroy(2).dag() = |1><0|``.

Bug fixes / clean-up w.r.t. the original script
-----------------------------------------------
* The analytic check used ``freq = 1/4*sqrt(g**2*(N+1))`` which equals g
  only by coincidence for N = 15; it is now simply ``g``.
* Plot titles said "T = n_th"; they now report the thermal occupation n_th.
* ``input("Press Enter")`` removed so the script runs unattended.

Outputs (figures/vacuum_rabi_oscillations/)
-------------------------------------------
* ``vacuum_rabi_T0_vs_thermal.png``

Run
---
    python simulations/02_lindblad_master_equation/vacuum_rabi_oscillations.py [--no-show]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import basis, destroy, mesolve, qeye, sigmaz, tensor

from qrelax import print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
N = 15                      # cavity Fock-space truncation
WC = 1.0 * 2 * np.pi        # cavity frequency
WA = 1.0 * 2 * np.pi        # atom frequency
G = 0.05 * 2 * np.pi        # coupling strength
KAPPA = 0.005               # cavity dissipation rate
GAMMA = 0.05                # atom dissipation rate
USE_RWA = True              # rotating-wave approximation for the coupling
N_TH_VALUES = (0.0, 2.0)    # thermal photon numbers to compare
TLIST = np.linspace(0, 40, 400)


def build_system():
    """Operators, Hamiltonian and initial state |cavity=0> ⊗ |atom excited>."""
    a = tensor(destroy(N), qeye(2))
    sm = tensor(qeye(N), destroy(2).dag())    # atomic lowering |0>=e -> |1>=g
    sz = tensor(qeye(N), sigmaz())
    if USE_RWA:
        H = WC * a.dag() * a + WA / 2 * sz + G * (a.dag() * sm + a * sm.dag())
    else:
        H = WC * a.dag() * a + WA / 2 * sz + G * (a.dag() + a) * (sm + sm.dag())
    psi0 = tensor(basis(N, 0), basis(2, 0))
    return a, sm, H, psi0


def collapse_operators(a, sm, n_th):
    """Thermal cavity bath (occupation n_th) + zero-temperature atomic decay."""
    return [
        np.sqrt(KAPPA * (1 + n_th)) * a,      # photon emission into the bath
        np.sqrt(KAPPA * n_th) * a.dag(),      # photon absorption from the bath
        np.sqrt(GAMMA) * sm,                  # spontaneous emission
    ]


def main():
    fm, _ = setup(__file__, __doc__)
    a, sm, H, psi0 = build_system()
    e_ops = [a.dag() * a, sm.dag() * sm]

    print_header("Vacuum Rabi oscillations",
                 N=N, g=f"{G:.4f}", kappa=KAPPA, gamma=GAMMA, RWA=USE_RWA,
                 vacuum_Rabi_period=f"{np.pi / G:.3f}")

    results = {}
    for n_th in N_TH_VALUES:
        res = mesolve(H, psi0, TLIST, collapse_operators(a, sm, n_th), e_ops=e_ops)
        results[n_th] = res
        print(f"  n_th = {n_th:3.1f}: <n>(t_end) = {res.expect[0][-1]:.4f}, "
              f"P_e(t_end) = {res.expect[1][-1]:.4f}")

    # ---- sanity checks (as in the QuTiP documentation example) ------------
    # (1) At T = 0 the total excitation number can only decrease.
    total = np.asarray(results[0.0].expect[0]) + np.asarray(results[0.0].expect[1])
    monotone = bool(np.all(np.diff(total) <= 1e-12))
    # (2) Without dissipation P_e(t) = cos^2(g t).
    closed = mesolve(H, psi0, TLIST, [], e_ops=e_ops,
                     options={"atol": 1e-10, "rtol": 1e-8})
    err = np.max(np.abs(closed.expect[1] - np.cos(G * TLIST) ** 2))
    print(f"  check: excitation number non-increasing at T=0 : {monotone}")
    print(f"  check: closed system max |P_e - cos^2(gt)|     : {err:.2e}")
    assert monotone and err < 1e-3

    # ---- plot -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (n_th, res) in zip(axes, results.items()):
        ax.plot(TLIST, res.expect[0], label=r"Cavity $\langle a^\dagger a\rangle$")
        ax.plot(TLIST, res.expect[1], label=r"Atom $P_e$")
        if n_th == 0.0:
            ax.plot(TLIST, closed.expect[1], "k:", lw=1,
                    label=r"$P_e$ without loss $=\cos^2(gt)$")
        ax.set_title(rf"Vacuum Rabi oscillations, $n_{{\rm th}} = {n_th}$")
        ax.set_xlabel("Time")
        ax.legend(loc="upper right")
    axes[0].set_ylabel("Occupation probability")
    fig.tight_layout()
    fm.output(fig, "vacuum_rabi_T0_vs_thermal")


if __name__ == "__main__":
    main()
