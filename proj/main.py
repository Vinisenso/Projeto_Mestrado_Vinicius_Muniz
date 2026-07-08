"""Ponto de entrada: resolve os três modelos de lot sizing sobre um dataset.

Fluxo por dataset: obter dados -> construir modelo -> salvar .lp -> otimizar -> pós-processar.
Enquanto não há instâncias reais, usa a instância fictícia de make_dummy_data.
"""

import os

from proj.data import make_dummy_data
from proj.models import model_base, model_chain, model_flex
from proj.results import (
    model_base as results_base,
    model_chain as results_chain,
    model_flex as results_flex,
)

LP_OUTPUT_DIR = "outputs"

# Cada entrada liga um orquestrador ao seu extrator de resultados.
MODELS = {
    "base": (model_base, results_base),
    "chain": (model_chain, results_chain),
    "flex": (model_flex, results_flex),
}


def run_model(name: str, data: dict, d_idx: int = 0) -> dict:
    """Constrói, salva .lp, otimiza e pós-processa um modelo pelo nome."""
    builder, extractor = MODELS[name]
    model, v = builder.build(data)
    lp_path = os.path.join(LP_OUTPUT_DIR, f"model_{name}_dataset{d_idx}.lp")
    model.write(lp_path)
    model.optimize()
    return extractor.extract(model, v, data)


def run(datasets: list[dict] | None = None) -> dict:
    """Roda todos os modelos para cada dataset e devolve os resultados.

    datasets: lista de dicionários de dados. Se None, usa a instância fictícia.
    Retorno: {indice_dataset: {nome_modelo: {nome_df: DataFrame}}}.
    """
    if datasets is None:
        datasets = [make_dummy_data()]

    all_results = {}
    for d_idx, data in enumerate(datasets):
        all_results[d_idx] = {
            name: run_model(name, data, d_idx) for name in MODELS
        }
    return all_results


if __name__ == "__main__":
    results = run()
    for d_idx, per_model in results.items():
        print(f"\n===== Dataset {d_idx} =====")
        for name, frames in per_model.items():
            status = frames["status"].iloc[0]
            print(
                f"[{name}] status={status['status']} "
                f"objetivo={status['objective']:.2f}"
            )
