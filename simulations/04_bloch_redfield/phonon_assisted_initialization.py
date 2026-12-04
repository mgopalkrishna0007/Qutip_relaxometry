#!/usr/bin/env python3
"""
Phonon-assisted initialisation of a quantum-dot exciton (time-dependent BR)
============================================================================

Physics
-------
A semiconductor quantum dot is modelled as a two-level system
{|g> = |1>, |X> = |0>} (exciton) driven by a Gaussian laser pulse in the
frame rotating at the laser frequency:

    H(t) = -Delta sigma_+ sigma_-  +  Omega(t) (sigma_+ + sigma_-),

with laser detuning Delta and pulse envelope Omega(t) whose area is
A = ∫ 2 Omega dt (in units of pi).  Longitudinal-acoustic phonons couple to
the exciton occupation, A_bath = sigma_+ sigma_-, through the deformation
potential.  Their spectral density (super-Ohmic, with an electron/hole form
factor) is

    J(w) ∝ w^3 [ D_e exp(-w^2 a_e^2 / 4 v^2) - D_h exp(-w^2 a_h^2 / 4 v^2) ]^2,

and the thermal noise spectrum used by the Bloch-Redfield solver is

    S(w) = J(|w|) [1 + n(|w|)]  for w > 0  (phonon emission),
    S(w) = J(|w|) n(|w|)        for w < 0  (phonon absorption),
    n(w) = 1/(exp(hbar w / k_B T) - 1).

Because H(t) changes during the pulse, the Bloch-Redfield tensor has to be
re-evaluated in the instantaneous (laser-dressed) eigenbasis at every step;
``BRSolver`` does this automatically for a ``QobjEvo`` Hamiltonian.

Result: for **positive detuning** (+1 meV, laser above the exciton) the
dressed system relaxes by phonon *emission* into the upper dressed state,
which adiabatically becomes |X> after the pulse -> robust population
inversion (> 0.9) that grows monotonically with pulse area.  For negative
detuning phonon absorption at 4.2 K is weak, so almost no population is
transferred; on resonance one sees damped Rabi rotations.

Units: time in ps, frequencies in rad/ps (1.5 rad/ps ≈ 1 meV),
hbar = 0.6582 meV ps, k_B = 0.08617 meV/K.  Material parameters for GaAs.

Clean-up w.r.t. ``Bloch-Redfield Solver Phonon-assisted initialization.py``
--------------------------------------------------------------------------
* The spectrum was assembled as a string and evaluated with ``eval`` after
  textual substitution of the constants (fragile: e.g. ``"t1"`` contains
  ``"t"``).  It is now a vectorised NumPy function used both for plotting
  and by the solver; the Hamiltonian coefficients are Python functions.
* The QuTiP-docs assertions are kept as explicit, printed checks.

Outputs (figures/phonon_assisted_initialization/)
-------------------------------------------------
* ``phonon_spectrum.png``
* ``exciton_population_vs_pulse_area.png``

Run
---
    python simulations/04_bloch_redfield/phonon_assisted_initialization.py [--no-show] [--quick]
"""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import BRSolver, QobjEvo, coefficient, fock, sigmam

from qrelax import print_header, setup

# --------------------------------------------------------------------------- #
# Material / bath parameters (GaAs quantum dot, as in the QuTiP documentation)
# --------------------------------------------------------------------------- #
A_H = 1.9e-9          # hole confinement length (m)
A_E = 3.5e-9          # electron confinement length (m)
D_E = 7.0             # electron deformation potential (eV)
D_H = -3.5            # hole deformation potential (eV)
V_S = 5110.0          # longitudinal sound velocity (m/s)
RHO_M = 5370.0        # mass density (kg/m^3)
HBAR_SI = 1.05457173e-34   # J s
T_K = 4.2             # temperature (K)
HBAR_MEV_PS = 0.6582119    # hbar in meV ps
KB_MEV_K = 0.086173        # k_B in meV / K

# --------------------------------------------------------------------------- #
# Pulse / sweep parameters
# --------------------------------------------------------------------------- #
FWHM = 17.0                                   # pulse FWHM (ps)
SIGMA_T = FWHM / (2 * np.sqrt(2 * np.log(2)))  # Gaussian standard deviation
T_CENTER = 24.0                               # pulse centre (ps)
PULSE_NORM = 0.0867   # makes Om = pulse area in units of pi: 2*0.0867*sqrt(2 pi)*SIGMA_T ≈ pi
DETUNINGS = np.array([-1, 0, 1]) * 1.5        # rad/ps  (≈ -1, 0, +1 meV)
TLIST = np.linspace(0, 50, 40)


def phonon_J(w):
    """Phonon spectral density J(w) in rad/ps for w in rad/ps (any sign).

    The numerical prefactor 1.6e-13 combines the unit conversions used in the
    QuTiP documentation example (eV^2 -> J^2, rad/s -> rad/ps).
    """
    w = np.asarray(w, dtype=float)
    w_si = w * 1e12                                   # rad/s
    form = (D_E * np.exp(-(w_si * A_E * 0.5 / V_S) ** 2)
            - D_H * np.exp(-(w_si * A_H * 0.5 / V_S) ** 2))
    return 1.6e-13 * w**3 / (4 * np.pi**2 * RHO_M * HBAR_SI * V_S**5) * form**2


def noise_spectrum(w):
    """Thermal noise-power spectrum S(w) for the Bloch-Redfield solver."""
    w = np.asarray(w, dtype=float)
    aw = np.abs(w)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        n_th = 1.0 / np.expm1(HBAR_MEV_PS * aw / (KB_MEV_K * T_K))
        s = np.where(w > 0, phonon_J(aw) * (1 + n_th), phonon_J(aw) * n_th)
    s = np.where(aw < 1e-4, 0.0, s)                    # S(0) = 0: no pure dephasing
    return float(s) if s.ndim == 0 else s


def pulse_envelope(t):
    """Normalised Gaussian envelope (area = pi for Om = 1)."""
    return PULSE_NORM * np.exp(-(t - T_CENTER) ** 2 / (2 * SIGMA_T**2))


def detuning_coeff(t, wd):
    return wd


def pulse_coeff(t, Om):
    return Om * pulse_envelope(t)


def main():
    fm, args = setup(__file__, __doc__, configure=lambda p: p.add_argument(
        "--quick", action="store_true", help="coarser pulse-area grid (fast test)"))
    om_list = np.linspace(0.001, 13, 25 if args.quick else 80)   # pulse areas (pi)

    sm = sigmam()
    psi0 = fock(2, 1)                      # ground state |g> = |1>
    H_S = -sm.dag() * sm                   # detuning term (times wd)
    H_I = sm + sm.dag()                    # laser coupling (times Omega(t))
    a_op = sm.dag() * sm                   # phonons couple to exciton occupation
    e_ops = [sm.dag() * sm]                # exciton population

    # ---- spectrum plot -------------------------------------------------------
    w = np.linspace(-5, 10, 400)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(w, noise_spectrum(w), lw=2, label=r"$S(\omega)$ at $T=4.2$ K")
    ax.plot(w[w > 0], phonon_J(w[w > 0]), "k--", lw=1, label=r"$J(\omega)$ ($T=0$)")
    ax.set_xlim(-5, 10)
    ax.set_xlabel(r"$\omega$ [rad/ps]")
    ax.set_ylabel(r"$S(\omega)$ [1/ps]")
    ax.set_title("Quantum-dot – LA-phonon noise spectrum")
    ax.legend()
    fig.tight_layout()
    fm.output(fig, "phonon_spectrum")

    # ---- sweep detuning and pulse area ----------------------------------------
    H = QobjEvo([[H_S, detuning_coeff], [H_I, pulse_coeff]],
                args={"wd": 0.0, "Om": 0.0})
    # The BRSolver class needs the spectrum as a Coefficient that receives the
    # Bohr frequency through the argument 'w' (brmesolve does this wrapping
    # automatically for plain functions).
    spectrum = coefficient(lambda t, w: noise_spectrum(w), args={"w": 0.0})
    solver = BRSolver(H, [(a_op, spectrum)])

    final_pop = np.zeros((len(DETUNINGS), len(om_list)))
    for (i, wd), (j, om) in itertools.product(enumerate(DETUNINGS), enumerate(om_list)):
        res = solver.run(psi0, TLIST, e_ops=e_ops, args={"wd": wd, "Om": om})
        final_pop[i, j] = np.real(res.expect[0][-1])

    w_peak = w[np.argmax(phonon_J(np.clip(w, 0, None)))]
    print_header("Phonon-assisted exciton initialisation",
                 T=f"{T_K} K", pulse_FWHM=f"{FWHM} ps",
                 detunings_meV=(DETUNINGS * HBAR_MEV_PS).round(2),
                 n_pulse_areas=len(om_list),
                 J_peak=f"{w_peak:.2f} rad/ps (≈ {w_peak * HBAR_MEV_PS:.2f} meV)")
    for wd, pops in zip(DETUNINGS, final_pop):
        print(f"  detuning {wd * HBAR_MEV_PS:+.2f} meV: final exciton population "
              f"at area 13 pi = {pops[-1]:.4f}  (max {pops.max():.4f})")

    checks = {
        "+1 meV: population increases monotonically": bool(np.all(np.diff(final_pop[2]) > 0)),
        "+1 meV: inversion > 0.9 at large area": bool(final_pop[2][-1] > 0.9),
        "-1 meV: population < 0.1 at large area": bool(final_pop[0][-1] < 0.1),
    }
    for name, ok in checks.items():
        print(f"  check: {name:<45s} {ok}")
    assert all(checks.values())

    fig, ax = plt.subplots(figsize=(8, 4.8))
    labels = ["laser detuning −1 meV", "laser detuning 0 meV", "laser detuning +1 meV"]
    for pops, label in zip(final_pop, labels):
        ax.plot(om_list, pops, lw=2, label=label)
    ax.set_xlim(0, 13)
    ax.set_xlabel(r"Pulse area [$\pi$]")
    ax.set_ylabel("Final exciton population")
    ax.set_title("Phonon-assisted population inversion for different detunings")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.06))
    fig.tight_layout()
    fm.output(fig, "exciton_population_vs_pulse_area")


if __name__ == "__main__":
    main()
