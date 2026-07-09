"""Relações entre colunas: correlação, redundância e colunas constantes."""

from __future__ import annotations

import pandas as pd
import numpy as np


def correlation(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Matriz de correlação das colunas numéricas.

    Parameters
    ----------
    method : 'pearson', 'spearman' ou 'kendall'
    """
    num = df.select_dtypes(include=np.number)
    if num.shape[1] < 2:
        return pd.DataFrame()
    return num.corr(method=method).round(4)


def high_correlations(
    df: pd.DataFrame,
    threshold: float = 0.9,
    method: str = "pearson",
) -> pd.DataFrame:
    """Pares de colunas com |correlação| acima do threshold — candidatas a redundância."""
    corr = correlation(df, method=method)
    if corr.empty:
        return pd.DataFrame(columns=["coluna_a", "coluna_b", "correlacao"])

    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if pd.notna(val) and abs(val) >= threshold:
                pairs.append({
                    "coluna_a": cols[i],
                    "coluna_b": cols[j],
                    "correlacao": round(float(val), 4),
                })

    out = pd.DataFrame(pairs, columns=["coluna_a", "coluna_b", "correlacao"])
    if len(out):
        out = out.reindex(
            out["correlacao"].abs().sort_values(ascending=False).index
        ).reset_index(drop=True)
    return out


def constant_columns(df: pd.DataFrame, threshold: float = 0.99) -> pd.DataFrame:
    """Colunas constantes ou quase constantes (candidatas a exclusão).

    Parameters
    ----------
    threshold : float
        Fração mínima do valor dominante para marcar como quase constante.
    """
    rows = []
    n = len(df)
    if n == 0:
        return pd.DataFrame(
            columns=["coluna", "valor_dominante", "pct_dominante", "status"]
        )

    for col in df.columns:
        vc = df[col].value_counts(dropna=False)
        if len(vc) == 0:
            continue
        dominant_pct = vc.iloc[0] / n
        if len(vc) == 1:
            status = "constante"
        elif dominant_pct >= threshold:
            status = "quase_constante"
        else:
            continue
        rows.append({
            "coluna": col,
            "valor_dominante": vc.index[0],
            "pct_dominante": round(dominant_pct * 100, 2),
            "status": status,
        })

    return pd.DataFrame(
        rows, columns=["coluna", "valor_dominante", "pct_dominante", "status"]
    )
