"""
Figure handling shared by all simulation scripts.

Every script calls :func:`setup` once.  It parses a common command line,
selects a matplotlib backend and returns a :class:`FigureManager`.

Command-line options understood by every script
-----------------------------------------------
--no-show     Batch mode: save figures but never open a window (uses the
              non-interactive ``Agg`` backend).  Also enabled by setting the
              environment variable ``QRELAX_NO_SHOW=1``.
--no-anim     Skip Bloch-sphere animations entirely.
--save-anim   Save Bloch-sphere animations as GIF files (sub-sampled so that
              the files stay small).
--outdir DIR  Root directory for figures (default: ``<repo>/figures``).
--dpi N       Resolution of saved PNG files (default 150).
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import matplotlib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIG_ROOT = REPO_ROOT / "figures"


def make_bloch(title: Optional[str] = None, fig=None, rect=None, figsize=(5.5, 6.0)):
    """Create a QuTiP :class:`~qutip.Bloch` sphere with room for a title.

    QuTiP's Bloch sphere fills its whole axes, so a figure ``suptitle`` would
    overlap the |0> label.  This helper places the 3-D axes in ``rect``
    (figure coordinates, default leaves the top 14 % free) and writes the title
    above it.

    Returns
    -------
    (fig, sphere)
    """
    import matplotlib.pyplot as plt
    from qutip import Bloch

    if fig is None:
        fig = plt.figure(figsize=figsize)
    if rect is None:
        rect = [0.0, 0.0, 1.0, 0.86]
    ax = fig.add_axes(rect, projection="3d")
    sphere = Bloch(fig=fig, axes=ax)
    if title:
        x0, y0, w, h = rect
        fig.text(x0 + w / 2, y0 + h + 0.01, title, ha="center", va="bottom",
                 fontsize=11)
    return fig, sphere


def _rel(path: Path) -> str:
    """Path relative to the repository root when possible (for tidy logs)."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


@dataclass
class FigureManager:
    """Save / show figures and animations in a uniform way.

    Attributes
    ----------
    name : str
        Script name; figures go to ``<fig_root>/<name>/``.
    outdir : Path
        Directory where this script's figures are written.
    show : bool
        If True, figures are displayed interactively after saving.
    animate : bool
        If False, :meth:`bloch_animation` does nothing.
    save_anim : bool
        If True, animations are additionally written to GIF files.
    dpi : int
        Resolution of saved PNG files.
    """

    name: str
    outdir: Path
    show: bool = True
    animate: bool = True
    save_anim: bool = False
    dpi: int = 150

    # ------------------------------------------------------------------ #
    # Static figures
    # ------------------------------------------------------------------ #
    def save(self, fig, stem: str) -> Path:
        """Save ``fig`` as ``<outdir>/<stem>.png`` and return the path."""
        self.outdir.mkdir(parents=True, exist_ok=True)
        path = self.outdir / f"{stem}.png"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        print(f"[figure] saved {_rel(path)}")
        return path

    def output(self, fig, stem: str) -> Path:
        """Save ``fig``, then show it (interactive) or close it (batch)."""
        path = self.save(fig, stem)
        self.finish(fig)
        return path

    def finish(self, fig=None) -> None:
        """Show the open figure(s) in interactive mode, otherwise close them."""
        import matplotlib.pyplot as plt

        if self.show:
            plt.show()
        elif fig is not None:
            plt.close(fig)
        else:
            plt.close("all")

    # ------------------------------------------------------------------ #
    # Bloch-sphere animation
    # ------------------------------------------------------------------ #
    def bloch_animation(
        self,
        x: Sequence[float],
        y: Sequence[float],
        z: Sequence[float],
        times: Sequence[float],
        stem: str,
        title: str = "Bloch vector",
        fixed_vectors: Iterable[Sequence[float]] = (),
        max_gif_frames: int = 50,
        interval_ms: int = 40,
    ):
        """Animate a Bloch-vector trajectory ``(x(t), y(t), z(t))``.

        * Interactive mode: a live animation with every time step is shown.
        * ``--save-anim``: a sub-sampled GIF (``max_gif_frames`` frames) is
          written to ``<outdir>/<stem>.gif``.

        Parameters
        ----------
        x, y, z : array-like
            Bloch-vector components, e.g. ``<sigma_x>, <sigma_y>, <sigma_z>``.
        times : array-like
            Time stamps (used in the frame title).
        stem : str
            File stem for the GIF.
        title : str
            Figure title (the current time is appended).
        fixed_vectors : iterable of 3-vectors
            Extra arrows drawn in every frame (e.g. a field / steady-state
            axis).  They are drawn in red, green, ... after the moving vector.
        """
        if not self.animate or not (self.show or self.save_anim):
            return None

        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter

        x, y, z = (np.real(np.asarray(c)) for c in (x, y, z))
        times = np.asarray(times)
        fixed_vectors = [np.asarray(v, dtype=float) for v in fixed_vectors]
        n = len(times)

        def build(frames: np.ndarray):
            fig, sphere = make_bloch(figsize=(5.5, 6.0))
            label = fig.text(0.5, 0.87, "", ha="center", va="bottom", fontsize=11)
            # Moving state vector in blue, fixed reference arrows after it.
            sphere.vector_color = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
            sphere.point_color = ["#1f77b4"]

            def update(k):
                sphere.clear()
                # Trajectory up to the current frame, drawn as a line.
                sphere.add_points([x[: k + 1], y[: k + 1], z[: k + 1]], meth="l")
                # Current Bloch vector.
                sphere.add_vectors([x[k], y[k], z[k]])
                for vec in fixed_vectors:
                    sphere.add_vectors(vec)
                sphere.xlabel = [r"$x$", ""]
                sphere.ylabel = [r"$y$", ""]
                sphere.zlabel = [r"$z$", ""]
                label.set_text(f"{title}\nt = {times[k]:.2f}")
                sphere.render()

            anim = FuncAnimation(fig, update, frames=frames,
                                 interval=interval_ms, repeat=True, blit=False)
            return fig, anim

        if self.save_anim:
            m = min(n, max_gif_frames)
            frames = np.unique(np.linspace(0, n - 1, m).round().astype(int))
            fig, anim = build(frames)
            self.outdir.mkdir(parents=True, exist_ok=True)
            path = self.outdir / f"{stem}.gif"
            anim.save(path, writer=PillowWriter(fps=10), dpi=55)
            print(f"[anim]   saved {_rel(path)}")
            plt.close(fig)

        if self.show:
            fig, anim = build(np.arange(n))
            plt.show()          # `anim` must stay referenced until here
            return anim
        return None


def setup(
    script_file: str,
    description: Optional[str] = None,
    configure: Optional[Callable[[argparse.ArgumentParser], None]] = None,
):
    """Parse the common command line and create a :class:`FigureManager`.

    Parameters
    ----------
    script_file : str
        Pass ``__file__`` of the calling script; its stem names the figure
        sub-directory.
    description : str, optional
        Help text for ``--help`` (pass the script's ``__doc__``).
    configure : callable, optional
        ``configure(parser)`` may add script-specific arguments.

    Returns
    -------
    (FigureManager, argparse.Namespace)
    """
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--no-show", action="store_true",
                        help="do not open figure windows (batch mode)")
    parser.add_argument("--no-anim", action="store_true",
                        help="skip Bloch-sphere animations")
    parser.add_argument("--save-anim", action="store_true",
                        help="save animations as GIF files")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_FIG_ROOT,
                        help="root directory for saved figures")
    parser.add_argument("--dpi", type=int, default=150,
                        help="resolution of saved PNG files")
    if configure is not None:
        configure(parser)
    args = parser.parse_args()

    no_show = args.no_show or os.environ.get("QRELAX_NO_SHOW", "") not in ("", "0")
    if no_show:
        # Non-interactive backend: nothing ever tries to open a window.
        matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 100,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })

    name = Path(script_file).stem
    fm = FigureManager(
        name=name,
        outdir=Path(args.outdir) / name,
        show=not no_show,
        animate=not args.no_anim,
        save_anim=args.save_anim,
        dpi=args.dpi,
    )
    return fm, args
