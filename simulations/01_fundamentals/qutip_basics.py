#!/usr/bin/env python3
"""
QuTiP basics: states, operators and the Bloch sphere
=====================================================

A quick "hello world" / installation check for QuTiP.  It replaces the old
one-line ``QuTip_scripts.py`` and introduces the objects that every other
script in this repository relies on.

Conventions used throughout the repository
------------------------------------------
* ``basis(2, 0) = |0>`` is the **+1 eigenstate of sigma_z** (north pole of the
  Bloch sphere), ``basis(2, 1) = |1>`` is the -1 eigenstate (south pole).
* ``sigmap()`` = |0><1| raises |1> -> |0>,  ``sigmam()`` = |1><0| lowers
  |0> -> |1>  (i.e. "lowering" means "towards the south pole").
* ``destroy(N)`` is the bosonic annihilation operator on an N-level Fock
  space truncated at N-1 quanta.

What the script does
--------------------
1. Prints the QuTiP / NumPy / SciPy versions (``qutip.about``).
2. Builds kets, bras, density matrices and Pauli operators and checks the
   commutation relation  [sigma_x, sigma_y] = 2 i sigma_z.
3. Builds a two-qubit Bell state, computes its reduced density matrix with
   a partial trace and its entanglement entropy (= ln 2).
4. Draws the six cardinal states on the Bloch sphere.

Run
---
    python simulations/01_fundamentals/qutip_basics.py [--no-show]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import numpy as np
from qutip import (about, basis, commutator, entropy_vn, expect, ket2dm,
                   ptrace, qeye, sigmax, sigmay, sigmaz, tensor)

from qrelax import make_bloch, print_header, setup


def single_qubit_demo():
    """States, operators, expectation values and a commutator check."""
    ket0, ket1 = basis(2, 0), basis(2, 1)
    plus = (ket0 + ket1).unit()                 # |+> = (|0> + |1>)/sqrt(2)

    print_header("Single-qubit objects")
    print("|0> =\n", ket0.full())
    print("|+><+| (density matrix) =\n", ket2dm(plus).full().round(3))
    print("<+|sigma_x|+> =", round(expect(sigmax(), plus), 6))
    print("<0|sigma_z|0> =", round(expect(sigmaz(), ket0), 6))

    # [sigma_x, sigma_y] = 2 i sigma_z
    comm = commutator(sigmax(), sigmay())
    ok = (comm - 2j * sigmaz()).norm() < 1e-12
    print("[sigma_x, sigma_y] == 2i sigma_z :", ok)
    assert ok


def bell_state_demo():
    """Two-qubit entanglement: partial trace and von-Neumann entropy."""
    bell = (tensor(basis(2, 0), basis(2, 0)) +
            tensor(basis(2, 1), basis(2, 1))).unit()
    rho_a = ptrace(bell, 0)                      # trace out qubit B
    s_vn = entropy_vn(rho_a)                     # natural log

    print_header("Bell state |Phi+> = (|00> + |11>)/sqrt(2)")
    print("Reduced state of qubit A =\n", rho_a.full().round(3))
    print(f"Entanglement entropy S(rho_A) = {s_vn:.6f}  (ln 2 = {np.log(2):.6f})")
    assert np.isclose(rho_a.full(), 0.5 * qeye(2).full()).all()
    assert np.isclose(s_vn, np.log(2))


def plot_cardinal_states(fm):
    """Six eigenstates of sigma_x, sigma_y, sigma_z on the Bloch sphere."""
    ket0, ket1 = basis(2, 0), basis(2, 1)
    states = [
        ket0, ket1,                               # +z, -z
        (ket0 + ket1).unit(), (ket0 - ket1).unit(),          # +x, -x
        (ket0 + 1j * ket1).unit(), (ket0 - 1j * ket1).unit(),  # +y, -y
    ]
    fig, sphere = make_bloch("Eigenstates of $\\sigma_x$ (red), "
                             "$\\sigma_y$ (green), $\\sigma_z$ (blue)")
    sphere.add_states(states)
    sphere.vector_color = ["#1f77b4", "#1f77b4", "#d62728", "#d62728",
                           "#2ca02c", "#2ca02c"]
    sphere.render()
    fm.output(fig, "bloch_cardinal_states")


def main():
    fm, _ = setup(__file__, __doc__)
    about()
    single_qubit_demo()
    bell_state_demo()
    plot_cardinal_states(fm)
    print("\nAll basic checks passed.")


if __name__ == "__main__":
    main()
