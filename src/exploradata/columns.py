"""Análise por coluna: valores únicos, estatísticas e distribuição."""

from __future__ import annotations

import pandas as pd
import numpy as np


def unique_values(
    df: pd.DataFrame,
    column: str | None = None,
    top: int = 20,
    verbose: bool = False,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Valores únicos com frequência e percentual.

    Se `column` for informada, retorna um DataFrame com os `top` valores
    mais frequentes daquela coluna. Caso contrário, retorna um dict
    {coluna: DataFrame} para todas as colunas.

    Parameters
    ----------
    top : int
        Quantos valores mais frequentes retornar (use None para todos).
    verbose : bool
        Se True, imprime os resultados formatados.
    """
    def _one(col: str) -> pd.DataFrame:
        vc = df[col].value_counts(dropna=False)
        out = pd.DataFrame({
            "valor": vc.index,
            "frequencia": vc.values,
            "pct": (vc.values / len(df) * 100).round(2) if len(df) else 0.0,
        })
        if top is not None:
            out = out.head(top)
        return out.reset_index(drop=True)

    if column is not None:
        if column not in df.columns:
            raise KeyError(f"Coluna '{column}' não existe no DataFrame")
        result = _one(column)
        if verbose:
            n_uniq = df[column].nunique(dropna=True)
            print(f"\n=== {column} ({n_uniq} valores únicos) ===")
            print(result.to_string(index=False))
        return result

    results = {col: _one(col) for col in df.columns}
    if verbose:
        for col, res in results.items():
            n_uniq = df[col].nunique(dropna=True)
            print(f"\n=== {col} ({n_uniq} valores únicos) ===")
            print(res.to_string(index=False))
    return results


def cardinality(df: pd.DataFrame) -> pd.DataFrame:
    """Cardinalidade por coluna, com classificação heurística.

    Ajuda a identificar IDs (cardinalidade ~100%), categorias (baixa)
    e colunas constantes.
    """
    n = len(df)
    rows = []
    for col in df.columns:
        uniq = df[col].nunique(dropna=True)
        pct = round(uniq / n * 100, 2) if n else 0.0
        if uniq <= 1:
            kind = "constante"
        elif pct >= 99:
            kind = "provavel_id"
        elif pct >= 50:
            kind = "alta_cardinalidade"
        elif uniq <= 20:
            kind = "categoria"
        else:
            kind = "intermediaria"
        rows.append({
            "coluna": col, "unicos": uniq,
            "cardinalidade_pct": pct, "classificacao": kind,
        })
    return pd.DataFrame(rows).sort_values(
        "cardinalidade_pct", ascending=False
    ).reset_index(drop=True)


def describe_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Estatísticas descritivas das colunas numéricas, incluindo skew e kurtosis."""
    num = df.select_dtypes(include=np.number)
    if num.empty:
        return pd.DataFrame()

    desc = num.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    desc["skewness"] = num.skew()
    desc["kurtosis"] = num.kurtosis()
    desc["nulos"] = num.isna().sum()
    return desc.round(4).reset_index(names="coluna")


def describe_categorical(df: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Estatísticas das colunas categóricas/texto: moda e valores mais frequentes."""
    cat = df.select_dtypes(include=["object", "string", "category"])
    rows = []
    for col in cat.columns:
        s = df[col].dropna()
        vc = s.value_counts()
        top_vals = "; ".join(
            f"{v} ({c})" for v, c in vc.head(top).items()
        )
        rows.append({
            "coluna": col,
            "unicos": s.nunique(),
            "moda": vc.index[0] if len(vc) else None,
            "freq_moda": int(vc.iloc[0]) if len(vc) else 0,
            f"top_{top}": top_vals,
            "nulos": int(df[col].isna().sum()),
        })
    return pd.DataFrame(rows)
