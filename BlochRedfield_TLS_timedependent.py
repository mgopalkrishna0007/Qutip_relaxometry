import numpy as np
import matplotlib.pyplot as plt

from qutip import (
    basis,
    brmesolve,
    destroy
)

# ============================================================
# SYSTEM PARAMETERS
# ============================================================

N = 10                  # Hilbert-space truncation
kappa = 0.2             # coupling strength

# ============================================================
# OPERATORS
# ============================================================

a = destroy(N)

H = a.dag() * a

# initial Fock state |9>
psi0 = basis(N, 9)

# ============================================================
# BLOCH-REDFIELD COUPLING OPERATORS
# ============================================================

a_ops = [
    (
        [a + a.dag(), f'sqrt({kappa}*exp(-t))'],
        '(w>=0)'
    )
]

# ============================================================
# TIME GRID
# ============================================================

tlist = np.linspace(0, 10, 300)

# ============================================================
# SOLVE DYNAMICS
# ============================================================

out = brmesolve(
    H,
    psi0,
    tlist,
    a_ops,
    e_ops=[a.dag() * a]
)

# ============================================================
# EXPECTATION VALUE
# ============================================================

n_expect = np.real(out.expect[0])

# analytical result
actual_answer = 9.0 * np.exp(
    -kappa * (1.0 - np.exp(-tlist))
)

# ============================================================
# PLOT
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    tlist,
    n_expect,
    linewidth=2,
    label='Bloch-Redfield Numerical'
)

plt.plot(
    tlist,
    actual_answer,
    '--',
    linewidth=2,
    label='Analytical Result'
)

plt.xlabel("Time", fontsize=12)

plt.ylabel(
    r'$\langle a^\dagger a \rangle$',
    fontsize=12
)

plt.title(
    "Damped Quantum Harmonic Oscillator",
    fontsize=14
)

plt.grid(True)

plt.legend(fontsize=11)

plt.tight_layout()

plt.show()