"""Relatório consolidado e comparação entre DataFrames."""

from __future__ import annotations

import pandas as pd
import numpy as np

from .overview import summary, detect_types
from .quality import missing, outliers, text_issues
from .columns import cardinality, describe_numeric, describe_categorical
from .relations import high_correlations, constant_columns


def profile(df: pd.DataFrame, verbose: bool = True) -> dict[str, pd.DataFrame]:
    """Roda todas as análises e retorna um dicionário de DataFrames.

    Chaves: summary, missing, cardinality, numeric, categorical,
    outliers, text_issues, high_correlations, constant_columns,
    type_suggestions.

    Se verbose=True, imprime um relatório organizado.
    """
    report = {
        "summary": summary(df),
        "missing": missing(df),
        "cardinality": cardinality(df),
        "numeric": describe_numeric(df),
        "categorical": describe_categorical(df),
        "outliers": outliers(df),
        "text_issues": text_issues(df),
        "high_correlations": high_correlations(df),
        "constant_columns": constant_columns(df),
        "type_suggestions": detect_types(df),
    }

    if verbose:
        _print_report(df, report)

    return report


def _print_report(df: pd.DataFrame, report: dict[str, pd.DataFrame]) -> None:
    sep = "=" * 70
    print(sep)
    print("RELATÓRIO DE EXPLORAÇÃO")
    print(sep)
    print(f"Shape: {df.shape[0]} linhas x {df.shape[1]} colunas")
    print(f"Memória: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"Linhas duplicadas: {df.duplicated().sum()}")

    sections = [
        ("VISÃO GERAL POR COLUNA", "summary"),
        ("VALORES NULOS", "missing"),
        ("CARDINALIDADE", "cardinality"),
        ("NUMÉRICAS", "numeric"),
        ("CATEGÓRICAS", "categorical"),
        ("OUTLIERS (IQR)", "outliers"),
        ("INCONSISTÊNCIAS DE TEXTO", "text_issues"),
        ("CORRELAÇÕES ALTAS (|r| >= 0.9)", "high_correlations"),
        ("COLUNAS CONSTANTES / QUASE CONSTANTES", "constant_columns"),
        ("SUGESTÕES DE CONVERSÃO DE TIPO", "type_suggestions"),
    ]
    for title, key in sections:
        data = report[key]
        print(f"\n--- {title} ---")
        if data is None or len(data) == 0:
            print("(nada encontrado)")
        else:
            print(data.to_string(index=False))
    print("\n" + sep)


def compare(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    names: tuple[str, str] = ("A", "B"),
) -> dict[str, pd.DataFrame]:
    """Compara dois DataFrames: schema, shape e distribuição das numéricas.

    Útil para validar cargas de dados (ex.: mês anterior vs mês atual).

    Retorna dict com 'schema' e 'numeric_shift'.
    """
    na, nb = names

    # --- Schema ---
    cols = sorted(set(df_a.columns) | set(df_b.columns))
    schema_rows = []
    for col in cols:
        in_a, in_b = col in df_a.columns, col in df_b.columns
        dtype_a = str(df_a[col].dtype) if in_a else "-"
        dtype_b = str(df_b[col].dtype) if in_b else "-"
        if not in_a:
            status = f"apenas_em_{nb}"
        elif not in_b:
            status = f"apenas_em_{na}"
        elif dtype_a != dtype_b:
            status = "dtype_diferente"
        else:
            status = "ok"
        schema_rows.append({
            "coluna": col, f"dtype_{na}": dtype_a,
            f"dtype_{nb}": dtype_b, "status": status,
        })
    schema = pd.DataFrame(schema_rows)

    # --- Distribuição das numéricas em comum ---
    common_num = [
        c for c in df_a.columns
        if c in df_b.columns
        and pd.api.types.is_numeric_dtype(df_a[c])
        and pd.api.types.is_numeric_dtype(df_b[c])
    ]
    shift_rows = []
    for col in common_num:
        sa, sb = df_a[col].dropna(), df_b[col].dropna()
        mean_a = float(sa.mean()) if len(sa) else np.nan
        mean_b = float(sb.mean()) if len(sb) else np.nan
        delta = (
            round((mean_b - mean_a) / abs(mean_a) * 100, 2)
            if mean_a not in (0, np.nan) and not np.isnan(mean_a)
            else np.nan
        )
        shift_rows.append({
            "coluna": col,
            f"media_{na}": round(mean_a, 4),
            f"media_{nb}": round(mean_b, 4),
            "delta_media_pct": delta,
            f"nulos_{na}_pct": round(df_a[col].isna().mean() * 100, 2),
            f"nulos_{nb}_pct": round(df_b[col].isna().mean() * 100, 2),
        })
    numeric_shift = pd.DataFrame(shift_rows)

    return {"schema": schema, "numeric_shift": numeric_shift}
