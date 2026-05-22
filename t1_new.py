#!/usr/bin/env python3
"""
T1 Relaxometry via Explicit Phonon Fock Space
==============================================
Spin-phonon Hamiltonian with phonon modes treated as explicit quantum DOF.
Revivals emerge naturally when g/κ > 0.5 (underdamped spin-phonon exchange).

Hamiltonian (spindy notation):
    H = H_S + H_P + H_SP

    H_S  = Fs * Sz                              (Zeeman; D=0 for S=1/2)
    H_P  = Σ_α Ω_α a†_α a_α                   (explicit phonon modes)
    H_SP = Σ_α g_α * Sx ⊗ (a_α + a†_α)        (transverse spin-phonon → T1)

Phonon dissipation (residual Markovian bath on phonons only):
    L_α↓ = sqrt(κ_α (n_th+1))  a_α             (phonon emission)
    L_α↑ = sqrt(κ_α  n_th   )  a†_α            (phonon absorption)

Key physics:
    g/κ >> 1  → underdamped  → revivals in P_↑(t)
    g/κ << 1  → overdamped   → clean exponential T1 decay
    Detuning Δ = Ω - Fs shifts revival frequency

Hilbert space: C² ⊗ C^{N_fock} ⊗ ... (one factor per phonon mode)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from qutip import (
    tensor, qeye, destroy, sigmax, sigmaz,
    basis, thermal_dm, ket2dm, mesolve, Options
)

# ============================================================================
# Parameters  — tune g_modes / kappa_modes ratio to switch regimes
# ============================================================================
Fs      = 5.0          # spin Larmor frequency (GHz)
kB_h    = 20.836       # kB/h  (GHz/K)
T_K     = 0.1          # bath temperature (K)
kT      = kB_h * T_K   # thermal energy (GHz)

N_fock  = 6            # Fock truncation per mode (raise to 10 for high T)

# Phonon mode frequencies (GHz) — straddle spin resonance
Omega_modes = np.array([Fs * 0.97, Fs, Fs * 1.03])

# Spin-phonon couplings (GHz) — increase for stronger revivals
g_modes = np.array([0.03, 0.06, 0.03])

# Phonon decay into residual Markovian bath (GHz)
# Reduce kappa → more revivals;  increase kappa → Markovian / exponential T1
kappa_modes = np.array([0.008, 0.008, 0.008])

# Derived
n_th_modes = 1.0 / (np.exp(Omega_modes / kT) - 1.0)
N_modes    = len(Omega_modes)

# ============================================================================
# Hilbert space embedding helpers
# ============================================================================
def spin_op(op):
    """Spin operator → full space C² ⊗ C^N ⊗ ..."""
    return tensor([op] + [qeye(N_fock)] * N_modes)

def phonon_op(op, idx):
    """Phonon operator for mode idx → full space."""
    ops = [qeye(2)] + [qeye(N_fock)] * N_modes
    ops[idx + 1] = op
    return tensor(ops)

# ============================================================================
# Operators
# ============================================================================
Sz_f = spin_op(sigmaz() / 2.0)
Sx_f = spin_op(sigmax() / 2.0)

a = [destroy(N_fock) for _ in range(N_modes)]

# ============================================================================
# Hamiltonian
# ============================================================================
H_S  = Fs * Sz_f

H_P  = sum(
    Omega_modes[i] * phonon_op(a[i].dag() * a[i], i)
    for i in range(N_modes)
)

# Transverse (Sx) coupling drives spin flips → T1
# Using rotating-wave approximation sub-terms only reduces off-resonant noise:
#   g * (S+ a + S- a†)   — energy-conserving (RWA)
# Full coupling (no RWA) kept here for generality; comment out for RWA version.
H_SP = sum(
    g_modes[i] * Sx_f * (phonon_op(a[i], i) + phonon_op(a[i].dag(), i))
    for i in range(N_modes)
)

H = H_S + H_P + H_SP

# ============================================================================
# Collapse operators (phonon ↔ Markovian reservoir)
# ============================================================================
c_ops = []
for i in range(N_modes):
    a_i = phonon_op(a[i], i)
    n   = n_th_modes[i]
    k   = kappa_modes[i]
    c_ops.append(np.sqrt(k * (n + 1.0)) * a_i)          # phonon loss
    c_ops.append(np.sqrt(k * n)         * a_i.dag())     # phonon gain

# ============================================================================
# Initial state: spin |↑⟩ ⊗ thermal phonons (density matrix)
# ============================================================================
rho0 = ket2dm(basis(2, 0))                               # |↑⟩⟨↑|
for i in range(N_modes):
    rho0 = tensor(rho0, thermal_dm(N_fock, n_th_modes[i]))

# ============================================================================
# Observable: P_↑ = ⟨↑|ρ_S|↑⟩  (traced over phonons)
# ============================================================================
proj_up = spin_op(basis(2, 0) * basis(2, 0).dag())

# ============================================================================
# Time evolution
# ============================================================================
t_end = 400.0
N_t   = 600
tlist = np.linspace(0, t_end, N_t)

opts  = Options(nsteps=8000, rtol=1e-8, atol=1e-10, store_states=False)
print("Running mesolve …  (Hilbert space dim =",
      2 * N_fock**N_modes, ")")

result = mesolve(H, rho0, tlist, c_ops=c_ops, e_ops=[proj_up], options=opts)
pop_up = np.array(result.expect[0])

# ============================================================================
# T1 extraction: fit P_↑(t) = A exp(-t/T1) + P_eq
# ============================================================================
P_up_thermal = 1.0 / (1.0 + np.exp(-Fs / kT))   # spin-up at thermal eq

def exp_decay(t, A, T1, P_eq):
    return A * np.exp(-t / T1) + P_eq

fit_ok = False
try:
    p0     = [pop_up[0] - P_up_thermal, t_end / 4, P_up_thermal]
    bounds = ([0, 1.0, 0.0], [1.0, t_end * 20, 1.0])
    popt, pcov = curve_fit(exp_decay, tlist, pop_up, p0=p0, bounds=bounds,
                           maxfev=10000)
    T1_fit  = popt[1]
    perr    = np.sqrt(np.diag(pcov))
    fit_ok  = True
except Exception as exc:
    print(f"Exponential fit failed: {exc}")

# ============================================================================
# Analytic T1 estimate (Fermi golden rule from effective spectral density)
# J_eff(Fs) = Σ_α g_α² κ_α / ((Ω_α - Fs)² + κ_α²)   [Lorentzian modes]
# ============================================================================
J_eff = sum(
    g_modes[i]**2 * kappa_modes[i] /
    ((Omega_modes[i] - Fs)**2 + kappa_modes[i]**2)
    for i in range(N_modes)
)
n_th_eff     = np.mean(n_th_modes)
gamma_analytic = 2 * np.pi * J_eff * (2 * n_th_eff + 1)
T1_analytic  = 1.0 / gamma_analytic if gamma_analytic > 0 else np.inf

# ============================================================================
# Revival detection
# ============================================================================
residual = pop_up - (exp_decay(tlist, *popt) if fit_ok else np.full_like(pop_up, P_up_thermal))
revival_peaks, _ = find_peaks(residual, height=0.005, distance=20)
revival_times    = tlist[revival_peaks] if len(revival_peaks) > 0 else []

# ============================================================================
# Regime classification
# ============================================================================
g_max = np.max(g_modes)
k_min = np.min(kappa_modes)
ratio = g_max / k_min
regime = "UNDERDAMPED (revivals expected)" if ratio > 0.5 else "OVERDAMPED (exponential decay)"

# ============================================================================
# Print summary
# ============================================================================
print(f"\n{'='*55}")
print(f"  Spin frequency          Fs  = {Fs:.2f} GHz")
print(f"  Temperature             T   = {T_K*1e3:.0f} mK")
print(f"  Phonon modes  Ω (GHz)       = {Omega_modes}")
print(f"  Couplings     g (GHz)       = {g_modes}")
print(f"  Phonon decay  κ (GHz)       = {kappa_modes}")
print(f"  Thermal occ   n_th          = {n_th_modes.round(4)}")
print(f"  g_max / κ_min               = {ratio:.2f}   →  {regime}")
print(f"{'='*55}")
print(f"  T1  (Fermi golden rule)     = {T1_analytic:.1f} ns")
if fit_ok:
    print(f"  T1  (exponential fit)       = {T1_fit:.1f} ± {perr[1]:.1f} ns")
    print(f"  P_eq (fit)                  = {popt[2]:.5f}")
print(f"  P_eq (thermal)              = {P_up_thermal:.5f}")
if len(revival_times) > 0:
    print(f"  Revival times detected (ns) = {revival_times.round(1)}")
print(f"{'='*55}\n")

# ============================================================================
# Plot
# ============================================================================
fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True,
                         gridspec_kw={'height_ratios': [2.5, 1, 1]})

# Panel 1: P_↑(t) + T1 fit
ax = axes[0]
ax.plot(tlist, pop_up, color='steelblue', lw=1.8, label='$P_\\uparrow(t)$  (simulation)')
if fit_ok:
    ax.plot(tlist, exp_decay(tlist, *popt), 'r--', lw=1.6,
            label=f'Exp. fit   $T_1$ = {T1_fit:.0f} ns')
ax.axhline(P_up_thermal, color='gray', ls=':', lw=1.2, label='Thermal eq.')
ax.set_ylabel('$P_\\uparrow(t)$', fontsize=13)
ax.set_title(
    f'$T_1$ Relaxometry: Explicit Phonon Bath\n'
    f'$g_{{\\rm max}}$ = {g_max:.3f} GHz,   '
    f'$\\kappa$ = {kappa_modes[0]:.3f} GHz,   '
    f'$g/\\kappa$ = {ratio:.1f}  [{regime.split()[0]}]',
    fontsize=12
)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
ax.set_ylim(-0.05, 1.05)

# Panel 2: Residual oscillations (revivals)
ax2 = axes[1]
ax2.plot(tlist, residual, color='mediumseagreen', lw=1.3)
if len(revival_times) > 0:
    ax2.plot(revival_times, residual[revival_peaks], 'v', color='crimson',
             ms=7, label='Revival peaks')
    ax2.legend(fontsize=10)
ax2.axhline(0, color='k', ls='--', lw=0.8)
ax2.set_ylabel('Residual\n(revivals)', fontsize=11)
ax2.grid(alpha=0.3)
ax2.set_title('Oscillations after subtracting $T_1$ envelope', fontsize=11)

# Panel 3: Effective spectral density J(ω)
ax3 = axes[2]
omega_plot = np.linspace(Fs * 0.7, Fs * 1.3, 500)
J_plot = sum(
    g_modes[i]**2 * kappa_modes[i] /
    ((omega_plot - Omega_modes[i])**2 + kappa_modes[i]**2)
    for i in range(N_modes)
)
ax3.plot(omega_plot, J_plot, color='darkorange', lw=1.8, label='$J(\\omega)$')
ax3.axvline(Fs, color='steelblue', ls='--', lw=1.2, label='$\\omega_S = F_s$')
for i, Om in enumerate(Omega_modes):
    ax3.axvline(Om, color='gray', ls=':', lw=0.8)
ax3.set_xlabel('Frequency (GHz)', fontsize=12)
ax3.set_ylabel('$J(\\omega)$', fontsize=12)
ax3.set_title('Effective phonon spectral density', fontsize=11)
ax3.legend(fontsize=10)
ax3.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('t1_phonon_relaxometry.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved → t1_phonon_relaxometry.png")