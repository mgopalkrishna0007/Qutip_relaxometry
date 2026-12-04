#!/usr/bin/env python3
"""
Bloch-Redfield vs Lindblad for a decaying two-level system
==========================================================

Physics
-------
The Bloch-Redfield master equation is derived microscopically from a
system–bath Hamiltonian  H_I = A ⊗ B  in the Born-Markov approximation.  In
the eigenbasis {|a>} of H_S (Bohr frequencies w_ab = E_a - E_b) it reads

    d rho_ab/dt = -i w_ab rho_ab + sum_cd R_abcd rho_cd ,

where the Redfield tensor R is built from the matrix elements A_ab and the
bath **noise-power spectrum** S(w) evaluated at the Bohr frequencies
(S(w > 0): emission into the bath, S(w < 0): absorption).  After the secular
approximation it reduces to a Lindblad equation whose rates are fixed by
S(w): e.g. the qubit relaxation rate is  Gamma_1 = |A_01|^2 S(w_q).

Test case (QuTiP documentation): H = (eps/2) sigma_z, coupling A = sigma_x,
flat zero-temperature spectrum  S(w) = gamma * Theta(w).  Then
|A_01|^2 S(eps) = gamma and Bloch-Redfield must coincide **exactly** with the
Lindblad equation with collapse operator  sqrt(gamma) sigma_-.  The script
verifies this for

* expectation values computed on the fly (``e_ops``),
* expectation values computed afterwards from stored states,
* the steady state obtained from the Redfield tensor
  (``bloch_redfield_tensor``) and from the Lindblad Liouvillian.

Clean-up w.r.t. ``Bloch-Redfield Solver Two Level System.py``
--------------------------------------------------------------
* ``input("Press Enter")`` removed; ``about()`` output kept short.
* The Hinton animation is only rendered when animations are requested
  (``--save-anim`` writes ``hinton_animation.gif``).

Outputs (figures/brme_vs_lindblad_tls/)
---------------------------------------
* ``expectation_values_me_vs_brme.png``
* ``steady_states_hinton.png``
* ``hinton_animation.gif`` (with ``--save-anim``)

Run
---
    python simulations/04_bloch_redfield/brme_vs_lindblad_tls.py [--no-show] [--save-anim]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `import qrelax`

import matplotlib.pyplot as plt
import numpy as np
from qutip import (anim_hinton, basis, bloch_redfield_tensor, brmesolve, expect,
                   hinton, liouvillian, mesolve, sigmam, sigmax, sigmay, sigmaz,
                   steadystate)

from qrelax import print_header, setup

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
EPSILON = 0.5 * 2 * np.pi        # qubit splitting
GAMMA = 0.25                     # relaxation rate
TIMES = np.linspace(0, 10, 100)
PSI0 = (2 * basis(2, 0) + basis(2, 1)).unit()


def spectrum(w):
    """Zero-temperature flat noise spectrum: emission only (w > 0)."""
    return GAMMA * (w > 0.0)


def main():
    fm, _ = setup(__file__, __doc__)

    H = EPSILON / 2 * sigmaz()
    c_ops = [np.sqrt(GAMMA) * sigmam()]
    a_ops = [(sigmax(), spectrum)]
    e_ops = [sigmax(), sigmay(), sigmaz()]

    # ---- dynamics: Lindblad vs Bloch-Redfield -------------------------------
    me = mesolve(H, PSI0, TIMES, c_ops, e_ops=e_ops)
    br = brmesolve(H, PSI0, TIMES, a_ops, e_ops=e_ops)

    # Same, but storing states and computing <sigma_x> afterwards.
    me_states = mesolve(H, PSI0, TIMES, c_ops).states
    br_states = brmesolve(H, PSI0, TIMES, a_ops).states
    x_me = expect(sigmax(), me_states)
    x_br = expect(sigmax(), br_states)

    # ---- steady states -------------------------------------------------------
    # bloch_redfield_tensor returns R in the eigenbasis of H plus the eigenkets;
    # the steady state must be transformed back to the computational basis.
    R, ekets = bloch_redfield_tensor(H, a_ops)
    rho_ss_br = steadystate(R).transform(ekets, True)
    rho_ss_me = steadystate(liouvillian(H, c_ops))

    max_dev = max(np.max(np.abs(np.asarray(me.expect[i]) - np.asarray(br.expect[i])))
                  for i in range(3))
    print_header("Bloch-Redfield vs Lindblad (decaying qubit)",
                 epsilon=f"{EPSILON:.4f}", gamma=GAMMA)
    print(f"  max |<sigma_i>_ME - <sigma_i>_BR| (e_ops)  = {max_dev:.2e}")
    print(f"  max |<sigma_x>_ME - <sigma_x>_BR| (states) = "
          f"{np.max(np.abs(x_me - x_br)):.2e}")
    # (+ 0.0 turns -0.0 into 0.0 for a tidy printout)
    print("  steady state (BR) =\n", np.real(rho_ss_br.full()).round(6) + 0.0)
    print("  steady state (ME) =\n", np.real(rho_ss_me.full()).round(6) + 0.0)

    for i in range(3):
        assert np.allclose(me.expect[i], br.expect[i], atol=1e-5)
    assert np.allclose(x_me, x_br, atol=1e-5)
    assert np.allclose(rho_ss_br.full(), rho_ss_me.full())
    print("  all consistency checks passed")

    # ---- plots ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    for ax, i, name in zip(axes, range(3), "xyz"):
        ax.plot(TIMES, me.expect[i], lw=2.5, alpha=0.6, label="mesolve (Lindblad)")
        ax.plot(TIMES, br.expect[i], "k--", lw=1.2, label="brmesolve (Bloch-Redfield)")
        ax.set_ylabel(rf"$\langle\sigma_{name}\rangle$")
    axes[0].legend(loc="upper right")
    axes[0].set_title(r"$H=\frac{\epsilon}{2}\sigma_z$,  $S(\omega)=\gamma\,\Theta(\omega)$"
                      r"  vs  $L=\sqrt{\gamma}\,\sigma_-$")
    axes[-1].set_xlabel("Time")
    fig.tight_layout()
    fm.output(fig, "expectation_values_me_vs_brme")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    hinton(rho_ss_br, ax=axes[0])
    axes[0].set_title("Bloch-Redfield steady state")
    hinton(rho_ss_me, ax=axes[1])
    axes[1].set_title("Lindblad steady state")
    fm.output(fig, "steady_states_hinton")

    # ---- optional Hinton-diagram animation of rho(t) -----------------------------
    if fm.animate and (fm.show or fm.save_anim):
        # Every 3rd density matrix (as kets -> density matrices) keeps the GIF small.
        fig, ani = anim_hinton([s.proj() if s.isket else s for s in me_states[::3]])
        if fm.save_anim:
            fm.outdir.mkdir(parents=True, exist_ok=True)
            path = fm.outdir / "hinton_animation.gif"
            ani.save(path, writer="pillow", fps=8, dpi=55)
            print(f"[anim]   saved {path.relative_to(fm.outdir.parents[1])}")
        fm.finish(fig)


if __name__ == "__main__":
    main()
