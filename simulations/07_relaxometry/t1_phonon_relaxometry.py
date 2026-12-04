#!/usr/bin/env python3
"""
T1 relaxometry of a spin coupled to explicit, damped phonon modes
=================================================================

Physics
-------
A spin-1/2 (Larmor frequency F_s) exchanges energy with a few discrete
phonon modes, which are themselves damped into a Markovian thermal reservoir
at temperature T.  Treating the phonons as explicit quantum degrees of
freedom (Fock spaces) instead of a structureless bath lets the model cover
both limits of spin–lattice relaxation:

* **overdamped** (g << kappa): the modes act as a broad Lorentzian bath; the
  spin decays exponentially with the Fermi-golden-rule (Purcell) rate below;
* **underdamped** (g >~ kappa/2): the spin and the resonant phonon exchange
  the excitation coherently (vacuum-Rabi-like oscillations / "revivals" of
  P_up) before the phonon leaks away.

Hamiltonian (hbar = 1; every frequency below is quoted as f = omega/2pi in GHz,
the code multiplies by 2 pi; time is in ns):

    H    = H_S + H_P + H_SP
    H_S  = w_s S_z                                    (Zeeman, S = sigma/2)
    H_P  = sum_a W_a b_a† b_a                         (phonon modes)
    H_SP = sum_a g_a S_x (b_a + b_a†)                 (transverse -> T1)

Phonon damping (Lindblad, thermal occupation n_a = 1/(exp(hW_a/k_B T) - 1)):

    L_a,down = sqrt(kappa_a (n_a + 1)) b_a ,   L_a,up = sqrt(kappa_a n_a) b_a†.

Rotating-wave approximation (default)
-------------------------------------
With S_x (b + b†) ≈ (sigma_+ b + sigma_- b†)/2 and a frame rotating at w_s for
spin *and* phonons, the Larmor frequency drops out:

    H_rot = sum_a (W_a - w_s) b_a† b_a + sum_a (g_a/2)(sigma_+ b_a + sigma_- b_a†),

and the dissipators are unchanged.  The counter-rotating terms are suppressed
by g/(2 w_s) ~ 0.006, so the error is negligible, but the solver no longer has
to resolve the 5 GHz precession: ~50x faster.  The script verifies the RWA
against the full lab-frame model on a reduced Fock space (``--lab-frame``
runs everything in the lab frame).

Fermi-golden-rule (Purcell) estimate
------------------------------------
For g << kappa each mode is a Lorentzian bath of FWHM kappa_a:

    Gamma_down = sum_a (g_a/2)^2 kappa_a (n_a + 1) / (Delta_a^2 + kappa_a^2/4)
    Gamma_up   = sum_a (g_a/2)^2 kappa_a  n_a      / (Delta_a^2 + kappa_a^2/4)
    1/T1 = Gamma_down + Gamma_up,   P_eq = Gamma_up / (1/T1),

with Delta_a = W_a - w_s (all angular).  In the underdamped regime this rate
is not applicable (the decay is not exponential); the fitted "T1" is then
only an envelope time.

Bug fixes w.r.t. the original ``t1_new.py``
------------------------------------------
* ``from qutip import Options`` fails in QuTiP 5 (ImportError: the script
  never ran).  Solver options are now passed as a dict.
* The thermal spin-up population was 1/(1 + exp(-F_s/kT)) ≈ 0.92, i.e. the
  population of the *ground* state.  |up> (S_z = +1/2) is the excited level,
  so P_up,eq = 1/(1 + exp(+F_s/kT)) ≈ 0.083.
* Unit mismatch: frequencies quoted in GHz were used directly as angular
  frequencies in H while kT was computed in GHz (cycles); everything is now
  converted consistently with 2 pi.
* The golden-rule estimate used 2 pi J(w)(2n+1) with a Lorentzian of
  half-width kappa instead of kappa/2 and without the 1/2 from S_x; replaced
  by the formula above, which agrees with the simulation in the overdamped
  regime.
* Both regimes are simulated, so the "tune g/kappa" advice is demonstrated.

Outputs (figures/t1_phonon_relaxometry/)
----------------------------------------
* ``t1_underdamped.png``, ``t1_overdamped.png``  -- P_up(t) + fit, residual
  oscillations ("revivals"), effective phonon spectral density
* ``t1_regime_comparison.png``

Run
---
    python simulations/07_relaxometry/t1_phonon_relaxometry.py [--no-show]
        [--n-fock 4] [--lab-frame] [--skip-validation]
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import basis, destroy, ket2dm, mesolve, qeye, sigmap, sigmax, sigmaz, tensor, thermal_dm
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from qrelax import bose_einstein, embed, print_header, setup

TWO_PI = 2 * np.pi

# --------------------------------------------------------------------------- #
# Global parameters
# --------------------------------------------------------------------------- #
FS = 5.0                    # spin Larmor frequency F_s (GHz)
KB_H = 20.836               # k_B / h (GHz / K)
T_K = 0.1                   # bath temperature (K)
KT = KB_H * T_K             # thermal energy (GHz)
OMEGA_MODES = np.array([0.97, 1.00, 1.03]) * FS   # phonon frequencies (GHz)
SOLVER_OPTIONS = {"nsteps": 100_000, "rtol": 1e-8, "atol": 1e-10,
                  "store_states": False, "progress_bar": False}


@dataclass
class Regime:
    """Coupling / damping parameters of one simulation (all in GHz)."""
    name: str
    g: np.ndarray          # spin–phonon couplings g_a / 2pi
    kappa: np.ndarray      # phonon linewidths kappa_a / 2pi
    t_end: float           # simulated time (ns)
    n_t: int = 800         # number of output times


REGIMES = [
    # Original parameters: g/kappa = 7.5  -> coherent spin–phonon exchange.
    Regime("underdamped", g=np.array([0.03, 0.06, 0.03]),
           kappa=np.array([0.008, 0.008, 0.008]), t_end=400.0),
    # Weak coupling to broad modes: g/kappa = 0.1 -> exponential T1 decay.
    Regime("overdamped", g=np.array([0.01, 0.02, 0.01]),
           kappa=np.array([0.2, 0.2, 0.2]), t_end=300.0),
]


# --------------------------------------------------------------------------- #
# Model construction
# --------------------------------------------------------------------------- #
def build_model(reg: Regime, n_fock: int, lab_frame: bool):
    """Return H, collapse operators, initial state and P_up projector."""
    m = len(OMEGA_MODES)
    dims = [2] + [n_fock] * m                       # spin ⊗ phonon_1 ⊗ ...
    b = [embed(destroy(n_fock), i + 1, dims) for i in range(m)]
    n_th = bose_einstein(OMEGA_MODES, KT)
    w_s, w_ph = TWO_PI * FS, TWO_PI * OMEGA_MODES
    g, kappa = TWO_PI * reg.g, TWO_PI * reg.kappa

    if lab_frame:
        sz = embed(sigmaz() / 2, 0, dims)
        sx = embed(sigmax() / 2, 0, dims)
        H = w_s * sz
        H += sum(w_ph[i] * b[i].dag() * b[i] for i in range(m))
        H += sum(g[i] * sx * (b[i] + b[i].dag()) for i in range(m))
    else:
        sp = embed(sigmap(), 0, dims)               # |up><down|
        H = sum((w_ph[i] - w_s) * b[i].dag() * b[i] for i in range(m))
        H += sum(g[i] / 2 * (sp * b[i] + sp.dag() * b[i].dag()) for i in range(m))

    c_ops = []
    for i in range(m):
        c_ops.append(np.sqrt(kappa[i] * (n_th[i] + 1)) * b[i])   # phonon emission
        c_ops.append(np.sqrt(kappa[i] * n_th[i]) * b[i].dag())   # phonon absorption

    rho0 = tensor([ket2dm(basis(2, 0))] + [thermal_dm(n_fock, n) for n in n_th])
    p_up = embed(basis(2, 0).proj(), 0, dims)
    return H, c_ops, rho0, p_up


def simulate(reg: Regime, n_fock: int, lab_frame: bool, tlist=None):
    tlist = np.linspace(0, reg.t_end, reg.n_t) if tlist is None else tlist
    H, c_ops, rho0, p_up = build_model(reg, n_fock, lab_frame)
    res = mesolve(H, rho0, tlist, c_ops=c_ops, e_ops=[p_up], options=SOLVER_OPTIONS)
    return tlist, np.real(np.asarray(res.expect[0]))


# --------------------------------------------------------------------------- #
# Analysis helpers
# --------------------------------------------------------------------------- #
def golden_rule(reg: Regime):
    """Purcell / Fermi-golden-rule rates (1/ns) from Lorentzian phonon modes."""
    n_th = bose_einstein(OMEGA_MODES, KT)
    g, kappa = TWO_PI * reg.g, TWO_PI * reg.kappa
    delta = TWO_PI * (OMEGA_MODES - FS)
    lor = (g / 2) ** 2 * kappa / (delta**2 + kappa**2 / 4)
    gamma_down = np.sum(lor * (n_th + 1))
    gamma_up = np.sum(lor * n_th)
    return gamma_down, gamma_up


def spectral_density(reg: Regime, f):
    """Spin relaxation rate a spin at frequency f would see (T = 0 part)."""
    g, kappa = TWO_PI * reg.g, TWO_PI * reg.kappa
    delta = TWO_PI * (OMEGA_MODES[:, None] - f[None, :])
    return np.sum(((g / 2) ** 2 * kappa)[:, None] /
                  (delta**2 + (kappa**2 / 4)[:, None]), axis=0)


def exp_decay(t, A, T1, P_eq):
    return A * np.exp(-t / T1) + P_eq


def analyse(reg: Regime, tlist, pop_up, p_eq_thermal):
    """Exponential fit, revival detection and regime classification."""
    out = {"fit_ok": False}
    try:
        p0 = [pop_up[0] - p_eq_thermal, reg.t_end / 4, p_eq_thermal]
        bounds = ([0.0, 0.1, 0.0], [1.5, reg.t_end * 20, 1.0])
        popt, pcov = curve_fit(exp_decay, tlist, pop_up, p0=p0,
                               bounds=bounds, maxfev=20_000)
        out.update(fit_ok=True, popt=popt, perr=np.sqrt(np.diag(pcov)))
        envelope = exp_decay(tlist, *popt)
    except (RuntimeError, ValueError) as exc:
        print(f"  exponential fit failed: {exc}")
        envelope = np.full_like(pop_up, p_eq_thermal)
    out["residual"] = pop_up - envelope
    min_sep = max(1, int(5.0 / (tlist[1] - tlist[0])))        # >= 5 ns apart
    peaks, _ = find_peaks(out["residual"], height=0.005, distance=min_sep)
    out["peaks"] = peaks
    out["ratio"] = np.max(reg.g) / np.min(reg.kappa)
    out["underdamped"] = out["ratio"] > 0.5      # g > kappa/2 (vacuum-Rabi splitting resolved)
    return out


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def plot_regime(fm, reg, tlist, pop_up, ana, p_eq_thermal, t1_fgr):
    label = "UNDERDAMPED" if ana["underdamped"] else "OVERDAMPED"
    fig, axes = plt.subplots(3, 1, figsize=(10, 10),
                             gridspec_kw={"height_ratios": [2.5, 1, 1]})
    ax = axes[0]
    ax.plot(tlist, pop_up, color="steelblue", lw=1.8, label=r"$P_\uparrow(t)$ (simulation)")
    if ana["fit_ok"]:
        T1 = ana["popt"][1]
        ax.plot(tlist, exp_decay(tlist, *ana["popt"]), "r--", lw=1.6,
                label=rf"exponential fit, $T_1$ = {T1:.1f} ns")
    if not ana["underdamped"]:          # golden rule only meaningful for g << kappa
        ax.plot(tlist, (1 - p_eq_thermal) * np.exp(-tlist / t1_fgr) + p_eq_thermal,
                color="k", ls=":", lw=1.4, label=rf"golden rule, $T_1$ = {t1_fgr:.1f} ns")
    ax.axhline(p_eq_thermal, color="gray", ls="-.", lw=1, label="thermal equilibrium")
    ax.set_ylabel(r"$P_\uparrow(t)$")
    ax.set_xlabel("Time (ns)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"$T_1$ relaxometry with explicit phonon modes — {label}\n"
                 rf"$g_{{max}}/2\pi$ = {np.max(reg.g):.3f} GHz, "
                 rf"$\kappa/2\pi$ = {reg.kappa[0]:.3f} GHz, "
                 rf"$g/\kappa$ = {ana['ratio']:.2f}")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(tlist, ana["residual"], color="mediumseagreen", lw=1.2)
    if len(ana["peaks"]):
        ax.plot(tlist[ana["peaks"]], ana["residual"][ana["peaks"]], "v",
                color="crimson", ms=6, label="revival peaks")
        ax.legend(loc="upper right")
    ax.axhline(0, color="k", ls="--", lw=0.8)
    ax.set_ylabel("Residual")
    ax.set_xlabel("Time (ns)")
    ax.set_title("Oscillations after subtracting the exponential envelope")

    ax = axes[2]
    f = np.linspace(FS * 0.9, FS * 1.1, 1000)
    ax.semilogy(f, spectral_density(reg, f), color="darkorange", lw=1.8,
                label=r"$\Gamma_\downarrow(\omega)$ at $T=0$ (Lorentzian modes)")
    ax.axvline(FS, color="steelblue", ls="--", lw=1.2, label=r"spin $F_s$")
    for om in OMEGA_MODES:
        ax.axvline(om, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel(r"rate (ns$^{-1}$)")
    ax.set_title("Effective phonon spectral density (dotted: mode frequencies)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fm.output(fig, f"t1_{reg.name}")


# --------------------------------------------------------------------------- #
def validate_rwa():
    """Compare rotating-frame RWA with the full lab-frame model (small Fock space)."""
    reg = REGIMES[0]
    tlist = np.linspace(0, 150, 301)
    t0 = time.time()
    _, p_rwa = simulate(reg, n_fock=3, lab_frame=False, tlist=tlist)
    t_rwa = time.time() - t0
    t0 = time.time()
    _, p_lab = simulate(reg, n_fock=3, lab_frame=True, tlist=tlist)
    t_lab = time.time() - t0
    dev = np.max(np.abs(p_rwa - p_lab))
    print(f"  RWA validation (N_fock = 3, 0-150 ns): max |P_rwa - P_lab| = {dev:.2e}; "
          f"runtime RWA {t_rwa:.1f} s vs lab frame {t_lab:.1f} s")
    return dev


def main():
    def configure(p):
        p.add_argument("--n-fock", type=int, default=4,
                       help="Fock truncation per phonon mode (default 4)")
        p.add_argument("--lab-frame", action="store_true",
                       help="full lab-frame Hamiltonian without RWA (slow)")
        p.add_argument("--skip-validation", action="store_true",
                       help="skip the RWA-vs-lab-frame check")

    fm, args = setup(__file__, __doc__, configure=configure)
    n_th = bose_einstein(OMEGA_MODES, KT)
    p_eq_thermal = 1.0 / (1.0 + np.exp(FS / KT))        # excited level |up>

    print_header("T1 relaxometry: spin + explicit phonon modes",
                 F_s=f"{FS} GHz", T=f"{T_K * 1e3:.0f} mK",
                 kT_over_h=f"{KT:.4f} GHz",
                 phonon_modes=f"{OMEGA_MODES} GHz",
                 n_th=n_th.round(4), N_fock=args.n_fock,
                 hilbert_dim=2 * args.n_fock ** len(OMEGA_MODES),
                 frame="lab (full coupling)" if args.lab_frame else "rotating (RWA)",
                 P_up_thermal=f"{p_eq_thermal:.5f}")

    if not args.skip_validation and not args.lab_frame:
        validate_rwa()

    traces = {}
    for reg in REGIMES:
        t0 = time.time()
        tlist, pop_up = simulate(reg, args.n_fock, args.lab_frame)
        runtime = time.time() - t0
        ana = analyse(reg, tlist, pop_up, p_eq_thermal)
        g_down, g_up = golden_rule(reg)
        t1_fgr = 1.0 / (g_down + g_up)
        traces[reg.name] = (tlist, pop_up, ana, t1_fgr)

        print_header(f"Regime: {reg.name}",
                     g=f"{reg.g} GHz", kappa=f"{reg.kappa} GHz",
                     g_over_kappa=f"{ana['ratio']:.2f} -> "
                                  f"{'UNDERDAMPED (revivals)' if ana['underdamped'] else 'OVERDAMPED (exponential)'}",
                     runtime=f"{runtime:.1f} s")
        print(f"  T1 (golden rule)        = {t1_fgr:8.2f} ns   "
              f"[Gamma_down = {g_down:.4e}, Gamma_up = {g_up:.4e} 1/ns]"
              + ("  <- NOT valid here (g > kappa/2)" if ana["underdamped"] else ""))
        print(f"  P_eq (golden rule)      = {g_up / (g_down + g_up):.5f}")
        if ana["fit_ok"]:
            A, T1, P_eq = ana["popt"]
            print(f"  T1 (exponential fit)    = {T1:8.2f} ± {ana['perr'][1]:.2f} ns")
            print(f"  P_eq (fit)              = {P_eq:.5f}")
        print(f"  P_eq (thermal)          = {p_eq_thermal:.5f}")
        print(f"  P_up(t_end)             = {pop_up[-1]:.5f}")
        if ana["underdamped"]:
            G = TWO_PI * np.max(reg.g) / 2
            print(f"  vacuum-Rabi period pi/(g/2) = {np.pi / G:.2f} ns")
            # Envelope of the coherent exchange from the maxima of P_up - P_eq.
            excess = pop_up - p_eq_thermal
            pk, _ = find_peaks(excess, distance=max(1, int(5.0 / (tlist[1] - tlist[0]))))
            pk = pk[excess[pk] > 1e-3]
            tau_env = -1.0 / np.polyfit(tlist[pk], np.log(excess[pk]), 1)[0]
            print(f"  envelope decay time     = {tau_env:.2f} ns (from {len(pk)} maxima; "
                  f"resonant mode alone: 2/kappa = {2 / (TWO_PI * reg.kappa[1]):.2f} ns)")
        if len(ana["peaks"]):
            pk = tlist[ana["peaks"]]
            print(f"  revival peaks detected  = {len(pk)}; first at {pk[:6].round(1)} ns")
            if len(pk) > 1:
                print(f"  mean revival spacing    = {np.mean(np.diff(pk)):.2f} ns")
        plot_regime(fm, reg, tlist, pop_up, ana, p_eq_thermal, t1_fgr)

    # ---- comparison of both regimes -------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for name, (tlist, pop_up, ana, t1_fgr) in traces.items():
        axes[0].plot(tlist, pop_up, lw=1.5, label=name)
        excess = np.clip(pop_up - p_eq_thermal, 1e-6, None)
        axes[1].semilogy(tlist, excess, lw=1.5, label=name)
        if not ana["underdamped"]:
            axes[1].semilogy(tlist, (1 - p_eq_thermal) * np.exp(-tlist / t1_fgr),
                             "k--", lw=1, label=f"golden rule ($T_1$ = {t1_fgr:.1f} ns)")
    axes[0].axhline(p_eq_thermal, color="gray", ls=":", label="thermal equilibrium")
    axes[0].set_ylabel(r"$P_\uparrow(t)$")
    axes[0].set_title("Spin-up population")
    axes[1].set_ylabel(r"$P_\uparrow(t) - P_{\rm eq}$")
    axes[1].set_title("Approach to equilibrium (log scale)")
    axes[1].set_ylim(1e-4, 1.2)
    for ax in axes:
        ax.set_xlabel("Time (ns)")
        ax.legend(loc="upper right")
    fig.tight_layout()
    fm.output(fig, "t1_regime_comparison")


if __name__ == "__main__":
    main()
