# from qutip import basis, sigmax, sigmaz
# import matplotlib.pyplot as plt
# import numpy as np
# from qutip import sigmax, sigmaz, QobjEvo
# import numpy as np

# # The system Hamiltonian:
# eps = 0.5  # energy of the 2-level system
# Del = 1.0  # tunnelling term
# # H_sys = 0.5 * eps * sigmaz() + 0.5 * Del * sigmax()
# # H_sys = 0.5 * omega * sigmaz() 
# omega = 1.0       # qubit splitting
# A = 0.5           # drive amplitude
# omega_d = 1.0     # drive frequency

# H0 = 0.5 * omega * sigmaz()

# H1 = sigmax()

# def drive_coeff(t, args):
#     return A * np.cos(omega_d * t)

# H_sys = QobjEvo([H0, [H1, drive_coeff]])

# # Initial state of the system:
# # rho0 = basis(2,0) * basis(2,0).dag()

# psi0 = (basis(2,0) + basis(2,1)).unit()
# rho0 = psi0 * psi0.dag()

# # Bath properties:
# gamma = 0.5  # cut off frequency
# lam = 0.1  # coupling strength
# T = 0.5  # temperaturetlis

# # System-bath coupling operator:
# Q = sigmaz()

# from qutip.solver.heom import DrudeLorentzBath
# from qutip.solver.heom import DrudeLorentzPadeBath

# # Number of expansion terms to retain:
# Nk = 2

# # Matsubara expansion:
# bath = DrudeLorentzBath(Q, lam, gamma, T, Nk)

# # Padé expansion:
# bath = DrudeLorentzPadeBath(Q, lam, gamma, T, Nk)

# from qutip.solver.heom import HEOMSolver

# max_depth = 5  # maximum hierarchy depth to retain
# options = {"nsteps": 100_000}

# solver = HEOMSolver(H_sys, bath, max_depth=max_depth, options=options)

# tlist = np.linspace(0, 100, 3000)


# result = solver.run(rho0, tlist)

# # Define the operators that measure the populations of the two
# # system states:
# P11p = basis(2,0) * basis(2,0).dag()
# P22p = basis(2,1) * basis(2,1).dag()

# # Define the operator that measures the 0, 1 element of density matrix
# # (corresonding to coherence):
# P12p = basis(2,0) * basis(2,1).dag()

# # Run the solver:
# tlist = np.linspace(0, 100, 3000)
# result = solver.run(rho0, tlist, e_ops={"11": P11p, "22": P22p, "12": P12p})

# # Plot the results:
# fig, axes = plt.subplots(1, 1, sharex=True, figsize=(6, 6))

# axes.plot(
#     result.times,
#     np.real(result.e_data["11"]),
#     'b',
#     linewidth=2,
#     label="P11"
# )

# axes.plot(
#     result.times,
#     np.real(result.e_data["12"]),
#     'r',
#     linewidth=2,
#     label="P12"
# )

# axes.set_xlabel(r'Time', fontsize=16)
# axes.set_ylabel(r'Expectation values', fontsize=16)

# axes.set_title("HEOM Dynamics", fontsize=16)

# axes.grid(True)

# axes.legend(loc=0, fontsize=16)

# # THIS WAS MISSING
# plt.tight_layout()
# plt.show()



from qutip import basis, sigmax, sigmaz
import matplotlib.pyplot as plt
import numpy as np
from qutip import sigmax, sigmaz, QobjEvo


# The system Hamiltonian:
eps = 0.5  # energy of the 2-level system
Del = 1.0  # tunnelling term

# H_sys = 0.5 * eps * sigmaz() + 0.5 * Del * sigmax()

omega = 1.0       # qubit splitting
A = 0.5           # drive amplitude
omega_d = 1.0     # drive frequency

H0 = 0.5 * omega * sigmaz()

H1 = sigmax()

def drive_coeff(t, args):
    return A * np.cos(omega_d * t)

H_sys = QobjEvo([H0, [H1, drive_coeff]])

# Initial state of the system:
# rho0 = basis(2,0) * basis(2,0).dag()

# # mixed state
# psi0 = (basis(2,0) + basis(2,1)).unit()
# rho0 = psi0 * psi0.dag()

# #  with relative phase position
# psi0 = (basis(2,0) + 1j * basis(2,1)).unit()
# rho0 = psi0 * psi0.dag()

# # completelt mixed state
# from qutip import qeye
# rho0 = 0.5 * qeye(2)

# coherent mixed state
rho0 = 0.5 * (
    basis(2,0) + basis(2,1)
).unit()

rho0 = rho0 * rho0.dag()

# Bath properties:
gamma = 0.5  # cut off frequency
lam = 0.8  # coupling strength
T = 0.5  # temperature

# System-bath coupling operator:
Q = sigmaz()

from qutip.solver.heom import DrudeLorentzBath
from qutip.solver.heom import DrudeLorentzPadeBath

# Number of expansion terms to retain:
Nk = 2

# Matsubara expansion:
bath = DrudeLorentzBath(Q, lam, gamma, T, Nk)

# Padé expansion:
bath = DrudeLorentzPadeBath(Q, lam, gamma, T, Nk)

from qutip.solver.heom import HEOMSolver

max_depth = 5  # maximum hierarchy depth to retain
options = {"nsteps": 150_000}

solver = HEOMSolver(H_sys, bath, max_depth=max_depth, options=options)

tlist = [0, 10, 20]  # times to evaluate the system state at
result = solver.run(rho0, tlist)

# Define the operators that measure the populations of the two
# system states:
P11p = basis(2,0) * basis(2,0).dag()
P22p = basis(2,1) * basis(2,1).dag()

# Define the operator that measures the 0, 1 element of density matrix
# (corresonding to coherence):
P12p = basis(2,0) * basis(2,1).dag()

# Run the solver:
tlist = np.linspace(0, 40, 3000)
result = solver.run(rho0, tlist, e_ops={"11": P11p, "22": P22p, "12": P12p})

# Plot the results:
fig, axes = plt.subplots(1, 1, sharex=True, figsize=(6, 6))

axes.plot(
    result.times,
    np.real(result.e_data["22"]),
    'b',
    linewidth=2,
    label="P22"
)

axes.plot(
    result.times,
    np.real(result.e_data["11"]),
    'g',
    linewidth=2,
    label="P11"
)

axes.plot(
    result.times,
    np.real(result.e_data["12"]),
    'r',
    linewidth=2,
    label="P12"
)

axes.set_xlabel(r'Time', fontsize=16)
axes.set_ylabel(r'Expectation values', fontsize=16)

axes.set_title("HEOM Dynamics", fontsize=16)

axes.grid(True)

axes.legend(loc=0, fontsize=16)

# THIS WAS MISSING
plt.tight_layout()
plt.show()