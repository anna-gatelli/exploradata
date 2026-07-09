"""Visão geral do dataset: resumo, amostragem e detecção de tipos reais."""

from __future__ import annotations

import pandas as pd
import numpy as np


def summary(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Resumo geral do DataFrame: um df.info() melhorado.

    Retorna um DataFrame com uma linha por coluna contendo tipo, nulos,
    únicos, cardinalidade e uso de memória.

    Parameters
    ----------
    df : pd.DataFrame
    verbose : bool
        Se True, imprime também um cabeçalho com shape e memória total.
    """
    n_rows = len(df)
    info = pd.DataFrame({
        "coluna": df.columns,
        "dtype": [str(t) for t in df.dtypes],
        "nulos": df.isna().sum().values,
        "pct_nulos": (df.isna().mean() * 100).round(2).values,
        "unicos": df.nunique(dropna=True).values,
    })
    info["cardinalidade_pct"] = (
        (info["unicos"] / n_rows * 100).round(2) if n_rows else 0.0
    )
    info["memoria_kb"] = (
        df.memory_usage(deep=True, index=False).values / 1024
    ).round(1)

    if verbose:
        total_mb = df.memory_usage(deep=True).sum() / 1024**2
        print(f"Shape: {df.shape[0]} linhas x {df.shape[1]} colunas")
        print(f"Memória total: {total_mb:.2f} MB")
        print(f"Linhas duplicadas: {df.duplicated().sum()}")
        print(info.to_string(index=False))

    return info


def peek(df: pd.DataFrame, n: int = 5, random_state: int | None = None) -> pd.DataFrame:
    """Amostragem inteligente: head + amostra aleatória + tail em um só DataFrame.

    Adiciona uma coluna '_origem' indicando de onde cada linha veio.
    """
    n = min(n, len(df))
    if len(df) == 0:
        return df.copy()

    head = df.head(n).copy()
    head["_origem"] = "head"
    tail = df.tail(n).copy()
    tail["_origem"] = "tail"

    middle_idx = df.index.difference(head.index).difference(tail.index)
    sample_n = min(n, len(middle_idx))
    if sample_n > 0:
        sample = df.loc[middle_idx].sample(sample_n, random_state=random_state).copy()
        sample["_origem"] = "amostra"
    else:
        sample = df.iloc[0:0].copy()
        sample["_origem"] = pd.Series(dtype=str)

    return pd.concat([head, sample, tail])


def detect_types(df: pd.DataFrame, sample_size: int = 1000) -> pd.DataFrame:
    """Detecta o tipo 'real' de colunas object: números, datas ou booleanos disfarçados.

    Retorna apenas as colunas com sugestão de conversão.
    """
    suggestions = []
    bool_sets = [
        {"0", "1"}, {"true", "false"}, {"sim", "nao", "não"},
        {"yes", "no"}, {"s", "n"}, {"t", "f"},
    ]

    for col in df.columns:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        if len(s) > sample_size:
            s = s.sample(sample_size, random_state=0)

        current = str(df[col].dtype)
        suggestion = None

        # 0/1 numéricos que parecem booleanos
        if pd.api.types.is_numeric_dtype(s):
            vals = set(pd.unique(s))
            if vals.issubset({0, 1}) and len(vals) == 2:
                suggestion = "bool (0/1)"
        elif current in ("object", "string", "str"):
            as_str = s.astype(str).str.strip().str.lower()
            uniq = set(as_str.unique())

            if any(uniq.issubset(b) for b in bool_sets):
                suggestion = "bool"
            else:
                numeric = pd.to_numeric(
                    s.astype(str).str.replace(",", ".", regex=False),
                    errors="coerce",
                )
                if numeric.notna().mean() > 0.95:
                    suggestion = "numérico"
                else:
                    with np.errstate(all="ignore"):
                        dates = pd.to_datetime(s, errors="coerce", format="mixed")
                    if dates.notna().mean() > 0.95:
                        suggestion = "datetime"

        if suggestion:
            suggestions.append({
                "coluna": col,
                "dtype_atual": current,
                "tipo_sugerido": suggestion,
            })

    return pd.DataFrame(suggestions, columns=["coluna", "dtype_atual", "tipo_sugerido"])
