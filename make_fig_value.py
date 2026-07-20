"""Figure 1: the value function of Equation (1).

Three curves make the paper's design point. At the Tversky and Kahneman
(1992) estimates (alpha = 0.88, lam = 2.25) the value function is
visually indistinguishable from piecewise linear with a kink at the
origin: the S-curvature the theory advertises does almost no work at the
magnitudes the evidence supports. The dashed curve (alpha = 0.50) shows
the shape the theory describes, at a magnitude the evidence does not
support. The dotted 45-degree line is risk neutrality. Design
implication, stated in the caption: at estimated values alpha does
little work; lam and delta do all of it, which justifies fixing alpha
and mapping over (lam, delta).

The curves are computed by ``cpt_core.value`` with real ``Theta``
objects, not by a re-typed formula, so the figure is pinned to the same
tested implementation that produces every number in the paper (the same
philosophy as the golden test). The domain is the unit interval, the
convention of the prospect-theory literature for shape comparisons; the
figure illustrates the functional form, not a specific return scale,
which homogeneity (Proposition 4) makes irrelevant to the shape.

Usage:
    python make_fig_value.py          # writes out/fig_value.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from cpt_core import Theta, value


def save_value_figure(path: str | Path = "out/fig_value.pdf") -> Path:
    """Render Figure 1 and write it to ``path`` (PDF, vector). Returns the
    path written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(-1.0, 1.0, 2001)
    tk = Theta(alpha=0.88, lam=2.25, delta=0.61)      # delta unused by value
    ex = Theta(alpha=0.50, lam=2.25, delta=0.61)
    rn = Theta(alpha=1.00, lam=1.00, delta=0.61)      # v(x) = x exactly

    fig, ax = plt.subplots(figsize=(6.0, 4.2))

    ax.plot(x, value(x, tk), color="black", lw=1.8, zorder=5,
            label=r"$\alpha = 0.88$ (TK92)")
    ax.plot(x, value(x, ex), ls="--", color="0.40", lw=1.4, zorder=4,
            label=r"$\alpha = 0.50$ (exaggerated)")
    ax.plot(x, value(x, rn), ls=":", color="0.65", lw=1.1, zorder=3,
            label="risk neutral")

    # Classic prospect-theory axes: spines through the origin.
    ax.spines["left"].set_position("zero")
    ax.spines["bottom"].set_position("zero")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlim(-1.06, 1.14)
    ax.set_ylim(-2.50, 1.30)
    ax.set_xticks([-1.0, -0.5, 0.5, 1.0])
    ax.set_yticks([-2.0, -1.0, 1.0])
    ax.tick_params(labelsize=9)

    # Axis-tip labels instead of boxed axis labels.
    ax.text(1.08, 0.06, r"$x$", fontsize=11)
    ax.text(0.04, 1.18, r"$v_\theta(x)$", fontsize=11)

    ax.legend(loc="upper left", frameon=False, fontsize=9)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    out = save_value_figure()
    print(f"Figura 1 escrita em {out}")
    print("No LaTeX: \\includegraphics[width=.8\\linewidth]{fig_value.pdf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
