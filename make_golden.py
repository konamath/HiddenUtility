"""Emits the LaTeX block of the canonical worked example (the golden).

Project rule: never type a number by hand. This script is the single
source of the worked example's numbers; test_cpt_core.py pins the same
values (test_golden_exemplo_canonico), and the paper and the didactic
document input the emitted file. If the three ever disagree, the test
fails. Usage:

    python make_golden.py > golden.tex
"""

import numpy as np
import pandas as pd

from cpt_core import (Theta, certainty_equivalent, cpt_functional,
                      decision_weights, value)

TK92 = Theta(alpha=0.88, lam=2.25, delta=0.61)
R = np.array([-0.04, -0.01, 0.01, 0.03])      # r0 = 0, T = 4, m = 2


def main() -> None:
    q = np.sort(R)
    m = int(np.sum(q < 0.0))
    pi = decision_weights(q.size, m, TK92)
    v = np.asarray(value(q, TK92, 0.0))
    V = cpt_functional(R, TK92, 0.0)
    CE = certainty_equivalent(R, TK92, 0.0)

    print("% golden.tex: gerado por make_golden.py; nao edite a mao")
    print(f"\\newcommand{{\\GoldenSample}}{{(-0.04,\\ -0.01,\\ 0.01,\\ 0.03)}}")
    print(f"\\newcommand{{\\GoldenV}}{{{V:.5f}}}")
    print(f"\\newcommand{{\\GoldenCE}}{{{CE * 100:.4f}\\%}}")
    print(f"\\newcommand{{\\GoldenPiSum}}{{{np.sum(pi):.4f}}}")
    print()
    tab = pd.DataFrame({
        "$r_{(i)}$": q,
        "$\\pi_i$": pi,
        "$v_\\theta(r_{(i)})$": v,
        "$\\pi_i\\, v_\\theta(r_{(i)})$": pi * v,
    }, index=pd.Index(range(1, q.size + 1), name="$i$"))
    print(tab.to_latex(escape=False, float_format="%.5f"))


if __name__ == "__main__":
    main()
