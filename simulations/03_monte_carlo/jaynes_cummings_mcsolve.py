#!/usr/bin/env python3
"""
Quantum-trajectory (Monte Carlo wave-function) simulation with ``mcsolve``
===========================================================================

Physics
-------
Instead of evolving the density matrix, the Monte Carlo wave-function (MCWF)
method evolves pure states |psi(t)> under the non-Hermitian effective
Hamiltonian

    H_eff = H - (i/2) sum_k L_k† L_k

and interrupts the evolution with random **quantum jumps** |psi> -> L_k|psi>
whose probability per time step is  dt <psi|L_k† L_k|psi>.  Averaging any
observable over many trajectories reproduces the Lindblad master-equation
result, with a statistical error that falls as 1/sqrt(ntraj).  For large
Hilbert spaces this is cheaper than ``mesolve`` (state vectors of size d
instead of density matrices of size d^2).

Model: resonant Jaynes–Cummings atom–cavity system with cavity loss,

    H = w a†a + w sigma_+ sigma_- + g (sigma_- a† + sigma_+ a),   L = sqrt(kappa) a,

starting from |g> ⊗ |8 photons>.

What the script shows
---------------------
1. ``mcsolve`` (500 trajectories) vs the exact ``mesolve`` result.
2. Three *individual* trajectories of the conserved excitation number
   N = a†a + sigma_+ sigma_-: it is constant between jumps and drops by one
   at every photon emission (a staircase), unlike the smooth ensemble average.
3. Convergence: 1, 10, 100 trajectories (built incrementally by **adding**
   ``McResult`` objects), and the RMS deviation from ``mesolve`` versus
   ntraj compared with the 1/sqrt(ntraj) law.

Bug fixes w.r.t. the original ``MCsolver_qutip.py``
---------------------------------------------------
* Curves for 1, 10 and 100 trajectories were labelled "100", "1000" and
  "2000"; labels now match the actual trajectory counts.
* An unused ``MCSolver`` object was created; removed.
* Seeds are now fixed so the figures are reproducible.

Outputs (figures/jaynes_cummings_mcsolve/)
------------------------------------------
* ``mcsolve_vs_mesolve.png``
* ``single_trajectories.png``
* ``convergence.png``

Run
---
    python simulations/03_monte_carlo/jaynes_cummings_mcsolve.py [--no-show]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import destroy, fock, mcsolve, mesolve, qeye, tensor

from qrelax import print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
N_CAV = 10                     # cavity truncation
N0 = 8                         # initial photon number
W = 2 * np.pi                  # atom and cavity frequency
G = 2 * np.pi * 0.25           # coupling
KAPPA = 0.1                    # cavity decay rate
TIMES = np.linspace(0.0, 100.0, 200)
NTRAJ_MAIN = 500
MC_OPTIONS = {"progress_bar": False}


def build_model():
    a = tensor(qeye(2), destroy(N_CAV))     # cavity annihilation
    sm = tensor(destroy(2), qeye(N_CAV))    # atomic lowering
    H = W * a.dag() * a + W * sm.dag() * sm + G * (sm * a.dag() + sm.dag() * a)
    c_ops = [np.sqrt(KAPPA) * a]
    e_ops = [a.dag() * a, sm.dag() * sm]
    psi0 = tensor(fock(2, 0), fock(N_CAV, N0))
    return H, psi0, c_ops, e_ops


def main():
    fm, _ = setup(__file__, __doc__)
    H, psi0, c_ops, e_ops = build_model()

    # ---- reference: Lindblad master equation ---------------------------------
    me = mesolve(H, psi0, TIMES, c_ops, e_ops=e_ops)
    n_me, pe_me = (np.asarray(e) for e in me.expect)

    # ---- 1. ensemble average with many trajectories ---------------------------
    mc = mcsolve(H, psi0, TIMES, c_ops, e_ops=e_ops, ntraj=NTRAJ_MAIN,
                 seeds=1, options=MC_OPTIONS)
    n_mc, pe_mc = (np.asarray(e) for e in mc.expect)
    print_header("Monte Carlo wave-function method (mcsolve)",
                 cavity_N=N_CAV, n0=N0, g=f"{G:.4f}", kappa=KAPPA,
                 ntraj=NTRAJ_MAIN)
    print(f"  max |<n>_mc - <n>_me|   = {np.max(np.abs(n_mc - n_me)):.4f}")
    print(f"  max |P_e,mc - P_e,me|   = {np.max(np.abs(pe_mc - pe_me)):.4f}")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(TIMES, n_mc, label=rf"$\langle a^\dagger a\rangle$ mcsolve ({NTRAJ_MAIN} traj.)")
    ax.plot(TIMES, pe_mc, label=rf"$P_e$ mcsolve ({NTRAJ_MAIN} traj.)")
    ax.plot(TIMES, n_me, "k--", lw=1, label="mesolve (exact)")
    ax.plot(TIMES, pe_me, "k--", lw=1)
    ax.set_xlabel("Time")
    ax.set_ylabel("Expectation value")
    ax.set_title("Monte Carlo time evolution vs master equation")
    ax.legend()
    fig.tight_layout()
    fm.output(fig, "mcsolve_vs_mesolve")

    # ---- 2. individual quantum trajectories -----------------------------------
    # The excitation number N = a†a + sigma_+ sigma_- commutes with H, so along
    # a single trajectory it is constant between jumps and drops by exactly one
    # at every jump (photon leaving the cavity): a clean staircase.
    n_exc = e_ops[0] + e_ops[1]
    t_fine = np.linspace(0.0, 100.0, 2000)
    single = mcsolve(H, psi0, t_fine, c_ops, e_ops=[n_exc], ntraj=3, seeds=7,
                     options={**MC_OPTIONS, "keep_runs_results": True})
    runs_n = np.asarray(single.runs_expect[0])          # shape (ntraj, ntimes)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k, run in enumerate(runs_n):
        ax.plot(t_fine, run, lw=1.4, label=f"trajectory {k + 1}")
        jumps = np.asarray(single.col_times[k])
        print(f"  trajectory {k + 1}: {len(jumps)} jumps at t = {jumps.round(1)}")
    ax.plot(TIMES, n_me + pe_me, "k--", lw=1.2, label="ensemble average (mesolve)")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"Excitation number $\langle a^\dagger a + \sigma_+\sigma_-\rangle$")
    ax.set_title("Single quantum trajectories: photons leave one by one")
    ax.legend()
    fig.tight_layout()
    fm.output(fig, "single_trajectories")

    # ---- 3. convergence with the number of trajectories ----------------------
    # McResult objects can be added: 1 + 9 = 10, 10 + 90 = 100 trajectories.
    data1 = mcsolve(H, psi0, TIMES, c_ops, e_ops=e_ops, ntraj=1, seeds=11,
                    options=MC_OPTIONS)
    data10 = data1 + mcsolve(H, psi0, TIMES, c_ops, e_ops=e_ops, ntraj=9,
                             seeds=12, options=MC_OPTIONS)
    data100 = data10 + mcsolve(H, psi0, TIMES, c_ops, e_ops=e_ops, ntraj=90,
                               seeds=13, options=MC_OPTIONS)
    datasets = {1: data1, 10: data10, 100: data100}

    ntraj_list = [1, 3, 10, 30, 100, 300, 1000]
    rms = []
    for i, nt in enumerate(ntraj_list):
        res = mcsolve(H, psi0, TIMES, c_ops, e_ops=e_ops, ntraj=nt,
                      seeds=100 + i, options=MC_OPTIONS)
        rms.append(np.sqrt(np.mean((np.asarray(res.expect[0]) - n_me) ** 2)))
    print("  RMS error of <n> vs ntraj:")
    for nt, err in zip(ntraj_list, rms):
        print(f"    ntraj = {nt:5d}:  RMS = {err:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for nt, res in datasets.items():
        assert res.num_trajectories == nt
        axes[0].plot(TIMES, res.expect[0], label=f"ntraj = {nt}")
        axes[1].plot(TIMES, res.expect[1], label=f"ntraj = {nt}")
    for ax, ref, ylabel in ((axes[0], n_me, "Cavity photon number"),
                            (axes[1], pe_me, "Atom excitation probability")):
        ax.plot(TIMES, ref, "k--", lw=1, label="mesolve")
        ax.set_xlabel("Time")
        ax.set_ylabel(ylabel)
        ax.legend()
    axes[0].set_title("Photon number convergence")
    axes[1].set_title("Atomic excitation convergence")

    ax = axes[2]
    ax.loglog(ntraj_list, rms, "o-", label="RMS error of $\\langle n\\rangle$")
    ax.loglog(ntraj_list, rms[0] / np.sqrt(ntraj_list), "k--",
              label=r"$\propto 1/\sqrt{n_{\rm traj}}$")
    ax.set_xlabel("Number of trajectories")
    ax.set_ylabel("RMS deviation from mesolve")
    ax.set_title("Statistical error")
    ax.legend()
    fig.tight_layout()
    fm.output(fig, "convergence")


if __name__ == "__main__":
    main()
