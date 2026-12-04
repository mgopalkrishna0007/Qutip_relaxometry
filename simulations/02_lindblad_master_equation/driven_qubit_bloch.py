#!/usr/bin/env python3
"""
Qubit with transverse (bit-flip) noise: expectation values and Bloch animation
==============================================================================

Physics
-------
A qubit with tunnelling (delta) and bias (eps0) terms,

    H = -(delta/2) sigma_x - (eps0/2) sigma_z ,

precesses about the tilted field axis n ∝ (delta, 0, eps0) at the angular
frequency  Omega = sqrt(delta^2 + eps0^2).  A Lindblad operator

    L = sqrt(gamma) sigma_x

models bit-flip noise (equivalently: a transverse classical noise field, or a
bosonic bath at infinite temperature).  It drives the qubit towards the
maximally mixed state rho = I/2, so the Bloch vector shrinks to the origin;
the length |r| = sqrt(2 Tr(rho^2) - 1) is a direct measure of purity.

This script is the cleaned-up version of the former ``LME_qutip.py`` (part 1).

Bug fixes w.r.t. the original
-----------------------------
* ``e_ops`` were ordered (sigma_x, sigma_z, sigma_y) but unpacked as
  (x, y, z) for the Bloch animation, so the y and z axes were swapped.
  The operators are now ordered (sigma_x, sigma_y, sigma_z).
* The file used ``a`` and ``sm`` that were never defined (NameError at the
  end of the script); the cavity part now lives in
  ``jaynes_cummings_cavity_decay.py``.

Outputs (figures/driven_qubit_bloch/)
-------------------------------------
* ``expectation_values.png``  -- <sigma_x,y,z>(t) and |r|(t)
* ``bloch_trajectory.png``    -- full trajectory on the Bloch sphere
* ``bloch_animation.gif``     -- (with ``--save-anim``)

Run
---
    python simulations/02_lindblad_master_equation/driven_qubit_bloch.py [--no-show] [--save-anim]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import basis, mesolve, sigmax, sigmay, sigmaz

from qrelax import make_bloch, print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
DELTA = 0.2 * 2 * np.pi    # tunnelling (transverse field)
EPS0 = 1.0 * 2 * np.pi     # bias (longitudinal field)
GAMMA = 0.05               # bit-flip (sigma_x) noise rate
PSI0 = basis(2, 0)         # north pole
TIMES = np.linspace(0.0, 10.0, 1000)


def main():
    fm, _ = setup(__file__, __doc__)

    H = -DELTA / 2.0 * sigmax() - EPS0 / 2.0 * sigmaz()
    c_ops = [np.sqrt(GAMMA) * sigmax()]
    result = mesolve(H, PSI0, TIMES, c_ops, e_ops=[sigmax(), sigmay(), sigmaz()])
    sx, sy, sz = (np.asarray(e) for e in result.expect)
    r = np.sqrt(sx**2 + sy**2 + sz**2)
    purity = (1 + r**2) / 2            # Tr(rho^2) for a qubit

    axis = np.array([DELTA, 0.0, EPS0]) / np.hypot(DELTA, EPS0)
    print_header("Qubit with sigma_x noise",
                 delta=f"{DELTA:.4f}", eps0=f"{EPS0:.4f}", gamma=GAMMA,
                 precession_freq=f"{np.hypot(DELTA, EPS0):.4f} rad/time",
                 field_axis=axis.round(4))
    print(f"  final Bloch vector = ({sx[-1]:.4f}, {sy[-1]:.4f}, {sz[-1]:.4f})")
    print(f"  final |r| = {r[-1]:.4f},  final purity Tr(rho^2) = {purity[-1]:.4f}")

    # ---- expectation values ------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(TIMES, sx, label=r"$\langle\sigma_x\rangle$")
    ax.plot(TIMES, sy, label=r"$\langle\sigma_y\rangle$")
    ax.plot(TIMES, sz, label=r"$\langle\sigma_z\rangle$")
    ax.plot(TIMES, r, "k--", lw=1.2, label=r"$|\vec r|$ (purity)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Expectation value")
    ax.set_title(r"$H=-\frac{\delta}{2}\sigma_x-\frac{\epsilon_0}{2}\sigma_z$,"
                 r"  $L=\sqrt{\gamma}\,\sigma_x$")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fm.output(fig, "expectation_values")

    # ---- static Bloch trajectory -------------------------------------------
    fig, sphere = make_bloch("Bloch trajectory (red: field axis)")
    sphere.vector_color = ["#d62728"]
    sphere.add_points([sx, sy, sz], meth="l")
    sphere.add_vectors(axis)
    sphere.render()
    fm.output(fig, "bloch_trajectory")

    # ---- animation ---------------------------------------------------------
    fm.bloch_animation(sx, sy, sz, TIMES, "bloch_animation",
                       title="Qubit with $\\sigma_x$ noise",
                       fixed_vectors=[axis])


if __name__ == "__main__":
    main()
