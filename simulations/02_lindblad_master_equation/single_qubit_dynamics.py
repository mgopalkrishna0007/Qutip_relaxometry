#!/usr/bin/env python3
"""
Single-qubit open dynamics with the Lindblad master equation (``mesolve``)
==========================================================================

Physics
-------
The Lindblad (GKSL) master equation for a density matrix rho reads

    d rho/dt = -i [H, rho] + sum_k ( L_k rho L_k^† - 1/2 {L_k^† L_k, rho} ).

For a qubit this is equivalent to the optical Bloch equations for the Bloch
vector r = (<sigma_x>, <sigma_y>, <sigma_z>).  Two textbook channels are used:

* **pure dephasing** (T2):  L = sqrt(g) sigma_z  -> transverse components
  decay at rate 2g, populations are untouched;
* **energy relaxation** (T1): L = sqrt(gamma) sigma_-  -> the qubit decays
  to |1> (south pole) at rate gamma; coherences decay at gamma/2.

Part 1 -- damped Rabi oscillation (with exact solution)
    H = (delta/2) sigma_x, L = sqrt(g) sigma_z, |psi0> = |0>.
    z = <sigma_z> obeys  z'' + 2 g z' + delta^2 z = 0,  z(0) = 1, z'(0) = 0:

        z(t) = e^{-g t} [ cos(w' t) + (g/w') sin(w' t) ],  w' = sqrt(delta^2 - g^2).

    The commonly quoted form  cos(delta t) e^{-g t}  is only its leading-order
    approximation for g << delta; both are plotted.

Parts 2-4 -- precession about a tilted axis
    H = delta [cos(theta) sigma_z + sin(theta) sigma_x] with
    (2) no dissipation, (3) dephasing, (4) relaxation.
    The Bloch-sphere trajectories visualise how T2 shrinks the precession cone
    towards the field axis while T1 pulls the state towards the south pole.

Outputs (figures/single_qubit_dynamics/)
----------------------------------------
* ``damped_rabi_oscillation.png``
* ``bloch_coherent_dephasing_relaxation.png``
* ``bloch_components_vs_time.png``

Run
---
    python simulations/02_lindblad_master_equation/single_qubit_dynamics.py [--no-show]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import basis, mesolve, sigmam, sigmax, sigmay, sigmaz

from qrelax import make_bloch, print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
DELTA = 2 * np.pi          # Rabi / precession angular frequency
G_DEPH_RABI = 0.25         # dephasing rate in part 1
THETA = 0.2 * np.pi        # tilt of the field axis from z in parts 2-4
GAMMA_PHASE = 0.5          # dephasing rate (part 3)
GAMMA_RELAX = 0.5          # relaxation rate (part 4)
PSI0 = basis(2, 0)         # start at the north pole |0>
E_OPS = [sigmax(), sigmay(), sigmaz()]


def damped_rabi(fm):
    """Part 1: Rabi oscillation with pure dephasing vs the exact solution."""
    H = DELTA / 2.0 * sigmax()
    c_ops = [np.sqrt(G_DEPH_RABI) * sigmaz()]
    tlist = np.linspace(0, 5, 200)

    res = mesolve(H, PSI0, tlist, c_ops, e_ops=[sigmaz()],
                  options={"atol": 1e-10, "rtol": 1e-8})
    z_num = res.expect[0]

    g = G_DEPH_RABI
    w_p = np.sqrt(DELTA**2 - g**2)
    z_exact = np.exp(-g * tlist) * (np.cos(w_p * tlist) + g / w_p * np.sin(w_p * tlist))
    z_approx = np.cos(DELTA * tlist) * np.exp(-g * tlist)

    err_exact = np.max(np.abs(z_num - z_exact))
    err_approx = np.max(np.abs(z_num - z_approx))
    print_header("Part 1: damped Rabi oscillation",
                 delta=f"{DELTA:.4f}", g=g,
                 max_err_vs_exact=f"{err_exact:.2e}",
                 max_err_vs_approx=f"{err_approx:.2e}")
    assert err_exact < 1e-5

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tlist, z_num, "o", ms=3, mfc="none", label="mesolve")
    ax.plot(tlist, z_exact, "k-", lw=1.2, label="exact solution")
    ax.plot(tlist, z_approx, "r--", lw=1, label=r"$\cos(\delta t)e^{-gt}$ (approx.)")
    ax.plot(tlist, np.exp(-g * tlist), color="gray", ls=":", label=r"envelope $e^{-gt}$")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$\langle\sigma_z\rangle$")
    ax.set_title(r"Rabi oscillation with pure dephasing $L=\sqrt{g}\,\sigma_z$")
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    fm.output(fig, "damped_rabi_oscillation")


def tilted_axis_cases():
    """Parts 2-4: coherent, dephasing and relaxation about a tilted axis."""
    H = DELTA * (np.cos(THETA) * sigmaz() + np.sin(THETA) * sigmax())
    tlist = np.linspace(0, 5, 1000)
    cases = {
        "Coherent (no dissipation)": [],
        "Dephasing ($T_2$)": [np.sqrt(GAMMA_PHASE) * sigmaz()],
        "Relaxation ($T_1$)": [np.sqrt(GAMMA_RELAX) * sigmam()],
    }
    results = {}
    print_header("Parts 2-4: precession about a tilted axis",
                 theta_over_pi=THETA / np.pi,
                 gamma_phase=GAMMA_PHASE, gamma_relax=GAMMA_RELAX)
    for label, c_ops in cases.items():
        res = mesolve(H, PSI0, tlist, c_ops, e_ops=E_OPS)
        xyz = np.array(res.expect)
        results[label] = xyz
        r_final = np.linalg.norm(xyz[:, -1])
        print(f"  {label:<28s} final Bloch vector = {xyz[:, -1].round(4)}, "
              f"|r| = {r_final:.4f}")
    return tlist, results


def plot_tilted(fm, tlist, results):
    # Three Bloch spheres side by side (green: initial state, red: field axis).
    field_axis = [np.sin(THETA), 0.0, np.cos(THETA)]
    fig = plt.figure(figsize=(15, 5.6))
    for i, (label, xyz) in enumerate(results.items()):
        _, sphere = make_bloch(label, fig=fig, rect=[i / 3, 0.0, 1 / 3, 0.86])
        sphere.vector_color = ["#2ca02c", "#d62728"]
        sphere.add_points(list(xyz), meth="l")
        sphere.add_states(PSI0)
        sphere.add_vectors(field_axis)
        sphere.render()
    fm.output(fig, "bloch_coherent_dephasing_relaxation")

    # Bloch components versus time.
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for ax, (label, xyz) in zip(axes, results.items()):
        for comp, name in zip(xyz, ("x", "y", "z")):
            ax.plot(tlist, comp, label=rf"$\langle\sigma_{name}\rangle$")
        ax.plot(tlist, np.linalg.norm(xyz, axis=0), "k:", label=r"$|\vec r|$")
        ax.set_title(label)
        ax.set_ylim(-1.05, 1.05)
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axes[-1].set_xlabel("Time")
    fig.tight_layout()
    fm.output(fig, "bloch_components_vs_time")


def main():
    fm, _ = setup(__file__, __doc__)
    damped_rabi(fm)
    tlist, results = tilted_axis_cases()
    plot_tilted(fm, tlist, results)


if __name__ == "__main__":
    main()
