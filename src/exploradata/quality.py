"""Qualidade dos dados: nulos, duplicatas, outliers e inconsistências de texto."""

from __future__ import annotations

import pandas as pd
import numpy as np


def missing(df: pd.DataFrame, sort: bool = True) -> pd.DataFrame:
    """Contagem e percentual de valores nulos por coluna, ranqueados."""
    out = pd.DataFrame({
        "coluna": df.columns,
        "nulos": df.isna().sum().values,
        "pct_nulos": (df.isna().mean() * 100).round(2).values,
    })
    if sort:
        out = out.sort_values("nulos", ascending=False).reset_index(drop=True)
    return out


def duplicates(df: pd.DataFrame, subset: list[str] | None = None) -> pd.DataFrame:
    """Linhas duplicadas — completas ou por subconjunto de colunas (ex.: chaves).

    Retorna todas as ocorrências dos grupos duplicados (keep=False),
    ordenadas para facilitar a comparação lado a lado.
    """
    mask = df.duplicated(subset=subset, keep=False)
    dups = df[mask]
    if len(dups) and subset:
        dups = dups.sort_values(subset)
    elif len(dups):
        dups = dups.sort_values(list(df.columns))
    return dups


def outliers(
    df: pd.DataFrame,
    method: str = "iqr",
    threshold: float | None = None,
) -> pd.DataFrame:
    """Detecta outliers nas colunas numéricas.

    Parameters
    ----------
    method : 'iqr' ou 'zscore'
    threshold : fator do IQR (padrão 1.5) ou limite de z-score (padrão 3.0)
    """
    num = df.select_dtypes(include=np.number)
    rows = []

    for col in num.columns:
        s = num[col].dropna()
        if len(s) < 4:
            continue

        if method == "iqr":
            k = 1.5 if threshold is None else threshold
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            low, high = q1 - k * iqr, q3 + k * iqr
        elif method == "zscore":
            k = 3.0 if threshold is None else threshold
            std = s.std()
            if std == 0 or np.isnan(std):
                continue
            mean = s.mean()
            low, high = mean - k * std, mean + k * std
        else:
            raise ValueError("method deve ser 'iqr' ou 'zscore'")

        mask = (s < low) | (s > high)
        n_out = int(mask.sum())
        rows.append({
            "coluna": col,
            "n_outliers": n_out,
            "pct_outliers": round(n_out / len(s) * 100, 2),
            "limite_inferior": round(float(low), 4),
            "limite_superior": round(float(high), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        })

    cols = ["coluna", "n_outliers", "pct_outliers", "limite_inferior",
            "limite_superior", "min", "max"]
    return pd.DataFrame(rows, columns=cols).sort_values(
        "n_outliers", ascending=False
    ).reset_index(drop=True)


def text_issues(df: pd.DataFrame) -> pd.DataFrame:
    """Inconsistências em colunas de texto que inflam a contagem de únicos.

    Detecta espaços extras nas pontas e variações de capitalização
    ('SP' vs 'sp' vs ' SP').
    """
    rows = []
    text_cols = df.select_dtypes(include=["object", "string"]).columns

    for col in text_cols:
        s = df[col].dropna().astype(str)
        if len(s) == 0:
            continue

        n_whitespace = int((s != s.str.strip()).sum())
        uniq_raw = s.nunique()
        uniq_norm = s.str.strip().str.lower().nunique()
        n_case_variants = uniq_raw - uniq_norm

        if n_whitespace or n_case_variants:
            rows.append({
                "coluna": col,
                "valores_com_espacos": n_whitespace,
                "unicos_brutos": uniq_raw,
                "unicos_normalizados": uniq_norm,
                "variantes_redundantes": n_case_variants,
            })

    cols = ["coluna", "valores_com_espacos", "unicos_brutos",
            "unicos_normalizados", "variantes_redundantes"]
    return pd.DataFrame(rows, columns=cols)
