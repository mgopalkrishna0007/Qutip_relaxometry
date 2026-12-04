"""
qrelax -- small shared toolkit for the QuTiP relaxometry simulations.

The simulation scripts in ``simulations/`` are deliberately self-contained
physics scripts.  The only things they share are "plumbing" concerns that
would otherwise be copy-pasted into every file:

* a common command line (``--no-show``, ``--no-anim``, ``--save-anim`` ...),
* saving every figure to ``figures/<script-name>/`` and optionally showing it,
* rendering / saving Bloch-sphere animations,
* a few tiny physics helpers (thermal occupation, operator embedding).

Typical use inside a script::

    from qrelax import setup
    fm, args = setup(__file__, __doc__)
    ...
    fm.output(fig, "expectation_values")   # save PNG, then show or close
"""

from .plotting import FigureManager, make_bloch, setup
from .physics import bose_einstein, embed, print_header

__all__ = ["FigureManager", "setup", "make_bloch",
           "bose_einstein", "embed", "print_header"]
