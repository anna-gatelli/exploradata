"""Testes básicos do exploradata."""

import numpy as np
import pandas as pd
import pytest

import exploradata as xd


@pytest.fixture
def df():
    rng = np.random.default_rng(42)
    n = 100
    return pd.DataFrame({
        "id": range(n),
        "cidade": rng.choice(["SP", "sp", " SP", "RJ", "BH"], n),
        "valor": np.append(rng.normal(100, 10, n - 2), [500.0, -300.0]),
        "valor_dobro": np.append(rng.normal(100, 10, n - 2), [500.0, -300.0]) * 2,
        "constante": ["x"] * n,
        "num_como_texto": [str(i) for i in range(n)],
        "com_nulos": [None if i % 4 == 0 else i for i in range(n)],
    })


def test_summary(df):
    s = xd.summary(df)
    assert len(s) == len(df.columns)
    assert s.loc[s["coluna"] == "com_nulos", "nulos"].iloc[0] == 25


def test_unique_values_column(df):
    u = xd.unique_values(df, "cidade", top=10)
    assert set(u.columns) == {"valor", "frequencia", "pct"}
    assert u["frequencia"].sum() == len(df)


def test_unique_values_all(df):
    res = xd.unique_values(df, top=5)
    assert isinstance(res, dict)
    assert set(res.keys()) == set(df.columns)


def test_unique_values_missing_column(df):
    with pytest.raises(KeyError):
        xd.unique_values(df, "nao_existe")


def test_missing(df):
    m = xd.missing(df)
    assert m.iloc[0]["coluna"] == "com_nulos"
    assert m.iloc[0]["pct_nulos"] == 25.0


def test_outliers(df):
    o = xd.outliers(df)
    valor = o[o["coluna"] == "valor"]
    assert valor["n_outliers"].iloc[0] >= 2


def test_text_issues(df):
    t = xd.text_issues(df)
    assert "cidade" in t["coluna"].values
    row = t[t["coluna"] == "cidade"].iloc[0]
    assert row["variantes_redundantes"] > 0


def test_constant_columns(df):
    c = xd.constant_columns(df)
    assert "constante" in c["coluna"].values


def test_high_correlations(df):
    h = xd.high_correlations(df, threshold=0.9)
    pairs = set(map(tuple, h[["coluna_a", "coluna_b"]].values))
    assert ("valor", "valor_dobro") in pairs or ("valor_dobro", "valor") in pairs


def test_detect_types(df):
    t = xd.detect_types(df)
    assert "num_como_texto" in t["coluna"].values


def test_cardinality(df):
    c = xd.cardinality(df)
    assert c[c["coluna"] == "id"]["classificacao"].iloc[0] == "provavel_id"
    assert c[c["coluna"] == "constante"]["classificacao"].iloc[0] == "constante"


def test_peek(df):
    p = xd.peek(df, n=3, random_state=0)
    assert "_origem" in p.columns
    assert len(p) == 9


def test_duplicates():
    d = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    dups = xd.duplicates(d)
    assert len(dups) == 2


def test_profile(df, capsys):
    report = xd.profile(df, verbose=False)
    assert "summary" in report and "outliers" in report


def test_compare(df):
    df_b = df.copy()
    df_b["valor"] = df_b["valor"] * 1.5
    df_b = df_b.drop(columns=["constante"])
    res = xd.compare(df, df_b)
    schema = res["schema"]
    assert (schema[schema["coluna"] == "constante"]["status"] == "apenas_em_A").all()
    shift = res["numeric_shift"]
    assert abs(shift[shift["coluna"] == "valor"]["delta_media_pct"].iloc[0] - 50) < 1
