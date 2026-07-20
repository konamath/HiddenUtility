"""Extrai os numeros da comparacao EUA-Brasil (Secao 6.3) dos dados reais.

Uso (na pasta do projeto, com os dados ja baixados em data/raw):
    python rodar_us_br.py

Roda o mapa em cada mercado separadamente, sobre os tipos de fator comuns
(mercado, tamanho, valor, momentum), e imprime a tabela de fracao decidida
por tipo e por mercado, mais a fracao cinza de cada um. Esses numeros
alimentam a prosa da Secao 6.3.

Cole a saida completa na conversa para eu escrever o paragrafo do 6.3
ancorado nos numeros reais.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def main() -> int:
    from pipeline import run_pipeline
    from us_br import us_br_comparison, comparison_table

    raw = Path("data/raw")
    man = Path("data/manifest.json")
    if not (raw / "nefin_factors.csv").exists():
        print("ERRO: data/raw/nefin_factors.csv nao encontrado. Rode antes:")
        print("  python run.py           (baixa French e NEFIN)")
        return 1

    print("Carregando o painel real (reaproveita os dados ja baixados)...")
    # Reuse the pipeline's data loading + vol targeting; a tiny bootstrap
    # here since we only need the panel, not the headline map.
    res = run_pipeline(raw, man, "_usbr_tmp", n_boot=20, verify=False,
                       deltas=np.linspace(0.30, 1.00, 20),
                       lams=np.linspace(1.00, 4.00, 20))
    panel = res.panel_scaled

    need = ["US_Mkt-RF", "US_SMB", "US_HML", "US_MOM",
            "BR_Rm_minus_Rf", "BR_SMB", "BR_HML", "BR_WML"]
    missing = [c for c in need if c not in panel.columns]
    if missing:
        print(f"ERRO: faltam colunas para a comparacao: {missing}")
        print(f"Painel tem: {list(panel.columns)}")
        return 1

    print("Rodando o mapa nos dois mercados (grid cheio, pode levar minutos)...")
    comp = us_br_comparison(panel, n_boot=1000, seed=0,
                            deltas=np.linspace(0.30, 1.00, 200),
                            lams=np.linspace(1.00, 4.00, 200))

    print("\n" + "=" * 56)
    print("COMPARACAO EUA vs BRASIL (Secao 6.3), dados reais")
    print("=" * 56)
    print(comparison_table(comp).to_string(index=False))
    print()
    print("Vencedor dominante EUA:", comp["us"].dominant_type or "nenhum (tudo cinza)")
    print("Vencedor dominante BR: ", comp["br"].dominant_type or "nenhum (tudo cinza)")
    print(f"Fracao cinza EUA: {comp['us'].undecided_share:.3f}")
    print(f"Fracao cinza BR:  {comp['br'].undecided_share:.3f}")
    print()
    print("Resumo:", comp["summary"])

    # Emit the Section 6.3 numbers as macros, so the prose never hard-codes
    # a number (same rule as numbers.tex).
    us_gray = comp["us"].undecided_share
    br_gray = comp["br"].undecided_share
    br_mom = comp["br"].decided_share_by_type.get("momentum", 0.0)
    out = Path("out")
    out.mkdir(exist_ok=True)
    macros = [
        "% numbers_usbr.tex: gerado por rodar_us_br.py; nao edite a mao",
        f"\\newcommand{{\\GrayShareUS}}{{{100*us_gray:.0f}\\%}}",
        f"\\newcommand{{\\GrayShareBR}}{{{100*br_gray:.0f}\\%}}",
        f"\\newcommand{{\\MomShareBR}}{{{100*br_mom:.0f}\\%}}",
        f"\\newcommand{{\\USWinner}}{{{comp['us'].dominant_type or 'none'}}}",
        f"\\newcommand{{\\BRWinner}}{{{comp['br'].dominant_type or 'none'}}}",
    ]
    (out / "numbers_usbr.tex").write_text("\n".join(macros) + "\n")
    print("\nMacros escritos em out/numbers_usbr.tex")
    print("\nCole tudo acima na conversa para eu escrever a prosa do 6.3.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
