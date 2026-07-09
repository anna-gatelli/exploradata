"""exploradata — ferramentas simples e composáveis para exploração de DataFrames.

Uso rápido:
    import exploradata as xd

    xd.profile(df)                      # relatório completo
    xd.unique_values(df, "cidade")      # únicos de uma coluna
    xd.missing(df)                      # nulos ranqueados
"""

from .overview import summary, peek, detect_types
from .quality import missing, duplicates, outliers, text_issues
from .columns import unique_values, cardinality, describe_numeric, describe_categorical
from .relations import correlation, high_correlations, constant_columns
from .report import profile, compare

__version__ = "0.1.0"

__all__ = [
    "summary", "peek", "detect_types",
    "missing", "duplicates", "outliers", "text_issues",
    "unique_values", "cardinality", "describe_numeric", "describe_categorical",
    "correlation", "high_correlations", "constant_columns",
    "profile", "compare",
]
