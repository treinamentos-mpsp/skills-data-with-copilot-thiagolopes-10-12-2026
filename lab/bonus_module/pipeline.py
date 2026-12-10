"""ETL de vinhos com validação e exportação de relatórios."""

import argparse
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lab.eda_module.analysis import missing_values_report, rating_stats_by_variety
from lab.pandas_module.transformations import clean_ratings, load_wines


INPUT_PATH = Path("lab/data/train_sample.csv")
OUTPUT_PATH = Path("lab/outputs/bonus")
REQUIRED_COLUMNS = {"name", "region", "variety", "rating", "notes"}


def markdown_cell(value: str) -> str:
    value = html.escape(value, quote=False)
    return (value.replace("\\", "\\\\").replace("|", "\\|")
            .replace("`", "\\`").replace("\r\n", "\n")
            .replace("\r", "\n").replace("\n", "<br>"))


def run_pipeline(input_path: Path) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Arquivo de entrada não encontrado: {input_path}")

    try:
        wines = load_wines(str(input_path))
    except pd.errors.EmptyDataError as error:
        raise ValueError("O arquivo de entrada está vazio.") from error

    missing_columns = REQUIRED_COLUMNS.difference(wines.columns)
    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes: {', '.join(sorted(missing_columns))}")
    if wines.empty:
        raise ValueError("A entrada não contém registros.")

    input_count = len(wines)
    print(f"Linhas lidas: {input_count}")
    print(f"Nulos iniciais:\n{missing_values_report(wines).to_string()}")

    cleaned = clean_ratings(wines).copy()
    removed_count = input_count - len(cleaned)
    print(f"Ratings removidos: {removed_count}")
    if cleaned.empty:
        raise ValueError("Não restaram registros válidos após a limpeza dos ratings.")

    varieties = cleaned["variety"].astype("string").str.strip()
    missing_varieties = varieties.isna() | varieties.eq("")
    filled_count = int(missing_varieties.sum())
    cleaned["variety"] = varieties.mask(missing_varieties, "Unknown")
    print(f"Variedades preenchidas com Unknown: {filled_count}")

    if (not pd.api.types.is_numeric_dtype(cleaned["rating"])
            or cleaned["rating"].isna().any()
            or not np.isfinite(cleaned["rating"]).all()):
        raise ValueError("Os ratings devem ser numéricos, não nulos e finitos.")
    if cleaned["variety"].isna().any() or cleaned["variety"].str.strip().eq("").any():
        raise ValueError("As variedades não podem ser nulas ou vazias.")
    print(f"Linhas após limpeza: {len(cleaned)}")
    print(f"Nulos finais:\n{missing_values_report(cleaned).to_string()}")

    summary = rating_stats_by_variety(cleaned)
    if "variety" not in summary.columns:
        summary = summary.reset_index()
    summary = summary[["variety", "count", "mean"]].rename(
        columns={"count": "wine_count", "mean": "avg_rating"}
    )
    summary = summary.sort_values(
        ["wine_count", "variety"], ascending=[False, True]
    ).reset_index(drop=True)
    if summary["wine_count"].sum() != len(cleaned):
        raise ValueError("A agregação não preservou a quantidade de registros.")
    if summary["variety"].duplicated().any():
        raise ValueError("A agregação contém variedades duplicadas.")
    if not np.isfinite(summary["avg_rating"]).all():
        raise ValueError("As médias agregadas devem ser finitas.")

    lines = [
        "# Resumo de vinhos por variedade",
        "",
        f"- Linhas lidas: {input_count}",
        f"- Ratings removidos: {removed_count}",
        f"- Variedades preenchidas com Unknown: {filled_count}",
        f"- Linhas após limpeza: {len(cleaned)}",
        "",
        "| variety | wine_count | avg_rating |",
        "| --- | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        lines.append(f"| {markdown_cell(row.variety)} | {row.wine_count} | {row.avg_rating:.2f} |")

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_PATH / "summary.csv", index=False, encoding="utf-8")
    (OUTPUT_PATH / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Relatórios gerados em: {OUTPUT_PATH}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Gera um resumo validado de vinhos.")
    parser.add_argument("--input", type=Path, default=INPUT_PATH, help="Caminho do CSV de entrada")
    args = parser.parse_args()
    try:
        run_pipeline(args.input)
    except (ValueError, OSError) as error:
        print(f"Erro: {error}", file=sys.stderr)
        print("Relatórios anteriores, se existirem, não pertencem a esta execução.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())