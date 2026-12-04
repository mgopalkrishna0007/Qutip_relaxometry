"""
Small physics helpers shared by several simulation scripts.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from qutip import Qobj, qeye, tensor


def bose_einstein(omega, kT):
    """Thermal (Bose-Einstein) occupation number ``n_th = 1 / (exp(omega/kT) - 1)``.

    ``omega`` and ``kT`` must be expressed in the same energy/frequency unit.
    Works element-wise on NumPy arrays; returns 0 for ``kT == 0``.
    """
    omega = np.asarray(omega, dtype=float)
    if kT == 0:
        return np.zeros_like(omega)
    return 1.0 / np.expm1(omega / kT)


def embed(op: Qobj, index: int, dims: Sequence[int]) -> Qobj:
    """Embed a single-subsystem operator into a tensor-product Hilbert space.

    Parameters
    ----------
    op : Qobj
        Operator acting on subsystem ``index`` only.
    index : int
        Position of the subsystem in the tensor product.
    dims : sequence of int
        Hilbert-space dimension of every subsystem, e.g. ``[2, 4, 4, 4]`` for
        a spin-1/2 coupled to three 4-level oscillators.

    Returns
    -------
    Qobj
        ``I ⊗ ... ⊗ op ⊗ ... ⊗ I`` acting on the full space.
    """
    factors = [qeye(d) for d in dims]
    factors[index] = op
    return tensor(factors)


def print_header(title: str, **params) -> None:
    """Pretty-print a section header followed by ``name = value`` lines."""
    bar = "=" * 64
    print(f"\n{bar}\n  {title}\n{bar}")
    width = max((len(k) for k in params), default=0)
    for key, value in params.items():
        print(f"  {key:<{width}} = {value}")
    if params:
        print(bar)
