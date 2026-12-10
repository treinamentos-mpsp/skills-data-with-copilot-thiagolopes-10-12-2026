"""Módulo 4 — Visualização de Dados.

Complete cada função com o apoio do GitHub Copilot. Cada função deve **gerar um
gráfico e salvá-lo** no caminho ``out_path`` (formato PNG). Use ``matplotlib`` e
``seaborn``. Em ambientes sem interface gráfica (CI), mantenha o backend "Agg".

Valide com:  ``python lab/check.py --module viz``
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sem interface gráfica (funciona no CI)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402


def plot_rating_distribution(df: pd.DataFrame, out_path: str):
    """Histograma da distribuição da coluna ``rating``. Inclua título e labels em
    português e salve a figura em ``out_path``."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=df, x="rating", bins=20, ax=ax)
    ax.set_title("Distribuição das notas")
    ax.set_xlabel("Nota")
    ax.set_ylabel("Quantidade")
    fig.tight_layout()

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", dpi=150)
    plt.close(fig)


def plot_top_varieties(df: pd.DataFrame, out_path: str):
    """Gráfico de barras horizontais com as 10 variedades (``variety``) com maior
    quantidade de vinhos. Salve a figura em ``out_path``."""
    top = df["variety"].value_counts().head(10).sort_values()

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=top.values, y=top.index, ax=ax)
    ax.set_title("10 variedades mais frequentes")
    ax.set_xlabel("Quantidade")
    ax.set_ylabel("Variedade")
    fig.tight_layout()

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", dpi=150)
    plt.close(fig)


def plot_boxplot_by_variety(df: pd.DataFrame, out_path: str):
    """Gera um boxplot das notas das cinco variedades mais frequentes.

    Filtra o conjunto de dados para manter apenas as cinco variedades com o maior
    número de registros, cria o gráfico com ``seaborn`` e o salva como PNG no
    caminho informado.

    Args:
        df: DataFrame que contém as colunas ``variety`` e ``rating``.
        out_path: Caminho do arquivo PNG onde a figura será salva.
    """
    top_varieties = df["variety"].value_counts().head(5).index
    filtered = df[df["variety"].isin(top_varieties)].copy()

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=filtered, x="variety", y="rating", ax=ax)
    ax.set_title("Distribuição das notas por variedade")
    ax.set_xlabel("Variedade")
    ax.set_ylabel("Nota")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", dpi=150)
    plt.close(fig)
