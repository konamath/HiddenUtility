"""Baixa o CBOE S&P 500 PutWrite Index (^PUT) via yfinance e grava em
data/raw/cboe_put.csv no formato que o pipeline espera.

Uso:
    python baixar_cboe.py

Requer a biblioteca yfinance:
    pip install yfinance

Se o Yahoo estiver bloqueando o yfinance (acontece de tempos em tempos,
quando eles mudam as defesas anti-robo), o script diz isso claramente em
vez de gravar lixo. Nesse caso, use uma das alternativas: dado da
faculdade (Bloomberg/Economatica: simbolo 'PUT Index'), ou uma conta
gratuita no Investing.com.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    try:
        import yfinance as yf
    except ImportError:
        print("ERRO: yfinance nao esta instalado.")
        print("Rode:  pip install yfinance")
        return 1

    dest = Path("data/raw/cboe_put.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)

    print("Baixando ^PUT do Yahoo Finance (2001 ate hoje)...")
    print("(pode levar de alguns segundos a um minuto)")

    # auto_adjust=False para manter a coluna Close como o nivel do indice;
    # para um indice de retorno total, Close e Adj Close coincidem.
    df = yf.download("^PUT", start="2001-01-01", auto_adjust=False,
                     progress=False)

    if df is None or len(df) == 0:
        print("\nERRO: o Yahoo nao devolveu dados.")
        print("Causa provavel: o Yahoo esta bloqueando o yfinance no momento.")
        print("Alternativas:")
        print("  - dado da faculdade (Bloomberg: 'PUT Index'; Economatica: 'CBOE PUT')")
        print("  - conta gratuita no Investing.com")
        return 1

    # yfinance as vezes devolve colunas MultiIndex (ticker no segundo nivel);
    # achata para nomes simples.
    if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
        df.columns = df.columns.get_level_values(0)

    if "Close" not in df.columns:
        print(f"\nERRO: coluna 'Close' ausente; colunas recebidas: "
              f"{list(df.columns)}")
        return 1

    # Grava no formato Date,Open,High,Low,Close[,Volume] que o parser le.
    out = df.reset_index()
    # a coluna de data pode vir como 'Date' ou 'index' dependendo da versao
    first = out.columns[0]
    if first != "Date":
        out = out.rename(columns={first: "Date"})
    out.to_csv(dest, index=False)

    n = len(out)
    first_date = str(out["Date"].iloc[0])[:10]
    last_date = str(out["Date"].iloc[-1])[:10]
    print(f"\nOK: {n} dias gravados em {dest}")
    print(f"    de {first_date} ate {last_date}")
    print("\nAgora rode:  python run.py --no-fetch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
