#!/usr/bin/env python

import itertools
import matplotlib.pyplot as plt
import numpy as np
from qutip import about, fock, sigmam, BRSolver, QobjEvo, coefficient

def main():
    n_Pi = 13
    Om_list = np.linspace(0.001, n_Pi, 80)
    wd_list_e = np.array([-1, 0, 1])
    wd_list = wd_list_e * 1.5
    tlist = np.linspace(0, 50, 40)
    t0 = 17 / (2 * np.sqrt(2 * np.log(2)))
    pulse_shape = "0.0867 * exp(-(t - 24) ** 2 / (2 * {0} ** 2))".format(t0)

    psi0 = fock(2, 1)
    sm = sigmam()
    H_S = -sm.dag() * sm
    H_I = sm + sm.dag()
    a_op = sm.dag() * sm

    ah = 1.9e-9
    ae = 3.5e-9
    De = 7
    Dh = -3.5
    v = 5110
    rho_m = 5370
    hbar = 1.05457173e-34
    T = 4.2
    t1 = 0.6582119
    t2 = 0.086173

    J = (
        "(1.6 * 1e-13 * w**3) / (4 * pi**2 * rho_m * hbar * v**5) * "
        + "(De * exp(-(w * 1e12 * ae * 0.5 / v)**2) - "
        + "Dh * exp(-(w * 1e12 * ah * 0.5 / v)**2))**2"
    )

    JT_p = J + "* (1 + exp(-w*t1/(T*t2)) / (1-exp(-w*t1/(T*t2))))"
    JT_m = "-1.0* " + J + "* exp(w*t1/(T*t2)) / (1-exp(w*t1/(T*t2)))"

    spectra_cb = "(w > 0) * " + JT_p + "+ (w < 0) * " + JT_m
    spectra_cb = "0 if (w > -1e-4 and w < 1e-4) else " + spectra_cb

    constants = ["ah", "ae", "De", "Dh", "v", "rho_m", "hbar", "T", "t1", "t2"]
    spectra_cb_numerical = spectra_cb
    for c in constants:
        spectra_cb_numerical = spectra_cb_numerical.replace(c, str(eval(c)))

    spec_list = np.linspace(-5, 10, 200)
    pi = np.pi
    exp = np.exp
    plt.figure(figsize=(8, 5))
    plt.plot(spec_list, [eval(spectra_cb.replace("w", str(_))) for _ in spec_list])
    plt.xlim(-5, 10)
    plt.xlabel("$\\omega$ [THz]")
    plt.ylabel("$J(\\omega)$ [THz]")
    plt.title("Quantum-dot-phonon interaction spectrum")
    plt.show()

    e_ops = [sm.dag() * sm]
    H = QobjEvo([[H_S, 'wd'], [H_I, 'Om * ' + pulse_shape]],
                args={'wd': 0.0, 'Om': 0.0})
    spectrum = coefficient(spectra_cb_numerical, args={'w': 0})
    solver = BRSolver(H, [[a_op, spectrum]])

    results = []
    for wd, Om in itertools.product(wd_list, Om_list):
        args = {'wd': wd, 'Om': Om}
        res = solver.run(psi0, tlist, e_ops=e_ops, args=args)
        results.append(res.expect[0][-1])

    inv_mat_X = np.array(results).reshape((len(wd_list), len(Om_list)))

    plt.figure(figsize=(8, 5))
    plt.plot(Om_list, inv_mat_X[0])
    plt.plot(Om_list, inv_mat_X[1])
    plt.plot(Om_list, inv_mat_X[2])
    plt.legend(["laser detuning, -1 meV", "laser detuning, 0 meV",
                "laser detuning, +1 meV"], loc=4)
    plt.xlim(0, 13)
    plt.xlabel("Pulse area [$\\pi$]")
    plt.ylabel("Excited state population")
    plt.title("Effects of phonon dephasing for different pulse detunings")
    plt.show()

    about()

    assert np.all(np.diff(inv_mat_X[2]) > 0)
    assert inv_mat_X[2][-1] > 0.9
    assert inv_mat_X[0][-1] < 0.1

if __name__ == "__main__":
    main()

