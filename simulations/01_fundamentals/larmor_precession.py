#!/usr/bin/env python3
"""
Larmor precession with the Schrödinger-equation solver (``sesolve``)
=====================================================================

Physics
-------
A spin-1/2 in a static field along z,  H = omega * sigma_z  (hbar = 1),
precesses about the z axis at angular frequency 2*omega.  For the initial state

    |psi(0)> = (2|0> + |1>)/sqrt(5)

the state at time t is  (2 e^{-i phi(t)} |0> + e^{+i phi(t)} |1>)/sqrt(5) with
accumulated phase phi(t) = integral_0^t omega(t') dt', so

    <sigma_y>(t) = (4/5) * sin(2 phi(t)).

Three cases are simulated and compared with this closed form:

=================  ==================  =========================
Hamiltonian        omega(t)            phi(t)
=================  ==================  =========================
static             1                   t
linear ramp        0.3 t               0.15 t^2
periodic           cos(0.5 t)          2 sin(0.5 t)
=================  ==================  =========================

Time-dependent Hamiltonians are built with ``QobjEvo`` from a constant
operator and a Python coefficient function f(t).

Outputs (figures/larmor_precession/)
------------------------------------
* ``initial_state_bloch.png``        -- initial state on the Bloch sphere
* ``sigma_y_vs_analytic.png``        -- <sigma_y>(t) for the three cases
* ``bloch_trajectory_static.png``    -- precession cone for the static case

Run
---
    python simulations/01_fundamentals/larmor_precession.py [--no-show]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import QobjEvo, basis, expect, sesolve, sigmax, sigmay, sigmaz

from qrelax import make_bloch, print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
PSI0 = (2.0 * basis(2, 0) + basis(2, 1)).unit()     # initial state
TIMES = np.linspace(0.0, 10.0, 400)                 # time grid
SOLVER_OPTIONS = {"atol": 1e-10, "rtol": 1e-8}      # tight ODE tolerances


# Coefficient functions omega(t) and their analytic phase phi(t) = ∫ omega dt
def omega_linear(t):
    return 0.3 * t


def omega_periodic(t):
    return np.cos(0.5 * t)


CASES = {
    #  label        H (Qobj or QobjEvo)                      phi(t)
    "static":   (sigmaz(),                                  lambda t: t),
    "linear":   (QobjEvo([[sigmaz(), omega_linear]]),       lambda t: 0.15 * t**2),
    "periodic": (QobjEvo([[sigmaz(), omega_periodic]]),     lambda t: 2 * np.sin(0.5 * t)),
}


def sigma_y_analytic(phi):
    """Closed-form <sigma_y> for the initial state (2|0> + |1>)/sqrt(5)."""
    return 0.8 * np.sin(2.0 * phi)


def main():
    fm, _ = setup(__file__, __doc__)

    # ---- initial state on the Bloch sphere --------------------------------
    fig, b = make_bloch("Initial state $(2|0\\rangle + |1\\rangle)/\\sqrt{5}$")
    b.add_states(PSI0)
    b.render()
    fm.output(fig, "initial_state_bloch")

    # ---- solve the three cases and compare with the analytic result -------
    print_header("Larmor precession: sesolve vs analytic <sigma_y>")
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for ax, (label, (H, phi)) in zip(axes, CASES.items()):
        result = sesolve(H, PSI0, TIMES, e_ops=[sigmay()], options=SOLVER_OPTIONS)
        numeric = result.expect[0]
        exact = sigma_y_analytic(phi(TIMES))
        err = np.max(np.abs(numeric - exact))
        print(f"  {label:<9s} max |numeric - analytic| = {err:.2e}")
        assert err < 1e-4, f"{label}: sesolve disagrees with analytic result"

        ax.plot(TIMES, numeric, lw=2, label="sesolve")
        ax.plot(TIMES, exact, "k--", lw=1.2, label="analytic")
        ax.set_ylabel(r"$\langle\sigma_y\rangle$")
        ax.set_title(f"{label} Hamiltonian")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axes[-1].set_xlabel("Time")
    fig.tight_layout()
    fm.output(fig, "sigma_y_vs_analytic")

    # ---- Bloch-sphere trajectory for the static case ----------------------
    states = sesolve(sigmaz(), PSI0, TIMES[:60]).states
    fig, b = make_bloch("Precession about $z$ (static $H=\\sigma_z$)")
    b.add_points([expect(sigmax(), states), expect(sigmay(), states),
                  expect(sigmaz(), states)], meth="l")
    b.add_states(PSI0)
    b.render()
    fm.output(fig, "bloch_trajectory_static")


if __name__ == "__main__":
    main()
