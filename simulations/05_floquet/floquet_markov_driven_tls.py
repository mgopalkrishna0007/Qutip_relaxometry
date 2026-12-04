#!/usr/bin/env python3
"""
Floquet–Markov master equation for a periodically driven qubit (``fmmesolve``)
===============================================================================

Physics
-------
For a Hamiltonian with period T = 2 pi / omega, Floquet's theorem gives
quasi-periodic solutions  |psi_a(t)> = e^{-i eps_a t} |phi_a(t)>  with
T-periodic **Floquet modes** |phi_a(t)> and **quasi-energies** eps_a.
When such a driven system is weakly coupled to a bath, the correct Markovian
master equation is formulated in the Floquet basis: the bath can exchange
energy eps_a - eps_b + k omega (k ∈ Z, sidebands of the drive), and the
transition rates are

    gamma_ab = 2 pi sum_k S(eps_b - eps_a + k omega) |X_ab,k|^2 ,

where X_ab,k are Fourier components of the coupling operator in the Floquet
basis and S is the bath noise spectrum.  This is the Floquet–Markov master
equation (``fmmesolve``); it respects detailed balance for the *dressed*
states, which a naive Lindblad equation in the bare basis does not.

Model
-----
    H(t) = -(delta/2) sigma_x - (eps0/2) sigma_z + (A/2) sin(omega t) sigma_x,
    coupling operator  X = sigma_x,   Ohmic T = 0 spectrum
    S(w) = (gamma1/2) (w / 2 pi) Theta(w).

Here omega = eps0 (resonant drive) and |0> is the ground state of the bare
Hamiltonian; we monitor P_1 = <1|rho|1>.

Comparison curves
-----------------
1. ``fmmesolve`` (Floquet–Markov, T = 0 Ohmic bath).
2. Lindblad with sqrt(gamma2) sigma_x -- a phenomenological, effectively
   *infinite-temperature* noise model (kept from the original script).
3. Lindblad with sqrt(Gamma) sigma_-, Gamma = 2 pi S(eps0) -- the naive
   zero-temperature model in the bare (undriven) basis.  It ignores that the
   drive dresses the states, damps the Rabi oscillation faster and saturates
   below P_1 = 1/2.

Convention note: QuTiP's ``fmmesolve`` builds its rates as
2 pi S(Delta) |X|^2, whereas ``brmesolve`` uses S(Delta) |A|^2 (no 2 pi).
The same spectrum function therefore gives rates 2 pi larger in fmmesolve.

Clean-up w.r.t. ``floquet_form.py``
-----------------------------------
* Removed the dead code that computed each state twice (from the Floquet
  basis and then again from ``output.states``); the Floquet-basis route is
  kept and cross-checked against ``output.states``.
* Added the noise spectrum / quasi-energy printout and the bare-basis
  T = 0 Lindblad reference.

Outputs (figures/floquet_markov_driven_tls/)
--------------------------------------------
* ``floquet_vs_lindblad.png``

Run
---
    python simulations/05_floquet/floquet_markov_driven_tls.py [--no-show]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import (FloquetBasis, basis, destroy, expect, fmmesolve, mesolve,
                   num, sigmax, sigmaz)

from qrelax import print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
DELTA = 0.0 * 2 * np.pi        # tunnelling (zero: bare eigenstates are |0>, |1>)
EPS0 = 1.0 * 2 * np.pi         # qubit splitting
A = 0.25 * 2 * np.pi           # drive amplitude
OMEGA = 1.0 * 2 * np.pi        # drive frequency (resonant)
T_DRIVE = 2 * np.pi / OMEGA    # drive period
GAMMA1 = 0.1                   # Ohmic bath strength (Floquet–Markov)
GAMMA2 = 0.15                  # phenomenological sigma_x Lindblad rate
TLIST = np.linspace(0.0, 20 * T_DRIVE, 301)
PSI0 = basis(2, 0)


def noise_spectrum(w):
    """Ohmic zero-temperature noise spectrum S(w)."""
    return (w > 0) * 0.5 * GAMMA1 * w / (2 * np.pi)


def drive(t, w):
    return np.sin(w * t)


def main():
    fm, _ = setup(__file__, __doc__)

    H0 = -DELTA / 2.0 * sigmax() - EPS0 / 2.0 * sigmaz()
    H1 = A / 2.0 * sigmax()
    H = [H0, [H1, drive]]
    args = {"w": OMEGA}

    # ---- Floquet–Markov master equation -------------------------------------
    out = fmmesolve(H, PSI0, tlist=TLIST, c_ops=[sigmax()],
                    spectra_cb=[noise_spectrum], T=T_DRIVE, args=args,
                    options={"store_floquet_states": True, "store_states": True,
                             "progress_bar": False})

    # P_1 computed from the Floquet-basis states (transformed back to the lab
    # basis) and, as a cross-check, directly from out.states.
    p_floquet = np.array([
        expect(num(2), out.floquet_basis.from_floquet_basis(fs, t))
        for fs, t in zip(out.floquet_states, TLIST)
    ])
    p_states = expect(num(2), out.states)
    consistency = np.max(np.abs(p_floquet - p_states))

    # ---- Lindblad references --------------------------------------------------
    p_sigx = mesolve(H, PSI0, TLIST, [np.sqrt(GAMMA2) * sigmax()],
                     e_ops=[num(2)], args=args).expect[0]
    # QuTiP's Floquet rates are gamma = 2 pi S(Delta) |X|^2 (note the 2 pi,
    # absent in brmesolve), so the matching bare-basis T = 0 rate is
    # 2 pi S(eps0) |<0|sigma_x|1>|^2 = 2 pi S(eps0).
    gamma_bare = 2 * np.pi * noise_spectrum(EPS0)
    p_t0 = mesolve(H, PSI0, TLIST, [np.sqrt(gamma_bare) * destroy(2)],
                   e_ops=[num(2)], args=args).expect[0]

    fb = FloquetBasis(H, T_DRIVE, args=args)
    print_header("Floquet–Markov driven qubit",
                 eps0=f"{EPS0:.4f}", A=f"{A:.4f}", omega=f"{OMEGA:.4f}",
                 gamma1=GAMMA1, gamma2=GAMMA2,
                 quasienergies=np.round(fb.e_quasi, 4),
                 Gamma_bare=f"2*pi*S(eps0) = {gamma_bare:.4f}")
    print(f"  max |P1(Floquet basis) - P1(out.states)| = {consistency:.2e}")
    print(f"  long-time averages (last 5 periods):")
    last = TLIST > 15 * T_DRIVE
    for name, p in (("Floquet–Markov", p_floquet), ("Lindblad sigma_x", p_sigx),
                    ("Lindblad sigma_- (T=0)", p_t0)):
        print(f"    {name:<24s} <P1> = {np.mean(np.real(p)[last]):.4f}")
    assert consistency < 1e-6

    # ---- plot -------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(TLIST, np.real(p_floquet), "r", lw=2, label=r"Floquet–Markov $P_1$")
    ax.plot(TLIST, 1 - np.real(p_floquet), "b", lw=2, label=r"Floquet–Markov $P_0$")
    ax.plot(TLIST, np.real(p_sigx), "r--", lw=1.2,
            label=rf"Lindblad $\sqrt{{\gamma_2}}\sigma_x$ $P_1$ ($\gamma_2={GAMMA2}$)")
    ax.plot(TLIST, 1 - np.real(p_sigx), "b--", lw=1.2, label=r"Lindblad $\sigma_x$ $P_0$")
    ax.plot(TLIST, np.real(p_t0), "k:", lw=1.5,
            label=r"Lindblad $\sqrt{2\pi S(\epsilon_0)}\,\sigma_-$ $P_1$ (bare basis, $T=0$)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Occupation probability")
    ax.set_title("Resonantly driven qubit coupled to an Ohmic bath")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fm.output(fig, "floquet_vs_lindblad")


if __name__ == "__main__":
    main()
