"""Recalibração das probabilidades: ajusta na validação, mede no teste (por mama).

Usa só as predições já salvas pelos treinos finais (``predicoes_val_mama.csv``
e ``teste/predicoes_teste_mama.csv``); não roda o modelo nem usa a GPU. Rode a
partir da raiz:

    python -m scripts.rsna_calibrar --runs runs/final_v1_paciencia/convnext_tiny_cinza_seed{1,2,3}

Saídas em ``--saida`` (padrão reports/calibracao/): calibracao.csv (uma linha
por run, método e split), parametros.json e as curvas de calibração do teste
antes e depois.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluation import rsna_calibracao as cal

METODOS = ("nenhum", "temperatura", "platt", "isotonica")


def curvas(resultados: dict, destino: Path, faixas: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cores = {
        "nenhum": "#8a8984",
        "temperatura": "#eb6834",
        "platt": "#2a78d6",
        "isotonica": "#1baf7a",
    }
    runs = list(resultados)
    fig, eixos = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 4.4), squeeze=False)
    for eixo, run in zip(eixos[0], runs, strict=True):
        rotulo = resultados[run]["rotulo"]
        limite = 0.0
        for metodo in METODOS:
            p = resultados[run]["prob"][metodo]
            grupos = np.array_split(np.argsort(p, kind="stable"), faixas)
            x = [p[g].mean() for g in grupos]
            y = [rotulo[g].mean() for g in grupos]
            limite = max(limite, max(x), max(y))
            ece = cal.ece(rotulo, p, faixas)
            eixo.plot(x, y, "o-", ms=4, color=cores[metodo], label=f"{metodo} (ECE {ece:.3f})")
        limite = min(1.0, limite * 1.08)
        eixo.plot([0, limite], [0, limite], "--", color="#b5b4ae", lw=1)
        eixo.set(xlim=(0, limite), ylim=(0, limite), title=run,
                 xlabel="probabilidade prevista (média da faixa)", ylabel="frequência real de câncer")  # fmt: skip
        eixo.legend(fontsize=7.5, loc="upper left")
        eixo.grid(alpha=0.3)
    fig.suptitle(
        f"Teste hold-out, por mama: calibração antes e depois ({faixas} faixas de mesma quantidade)"
    )
    fig.tight_layout()
    fig.savefig(destino, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--saida", type=Path, default=Path("reports/calibracao"))
    parser.add_argument("--faixas", type=int, default=10)
    args = parser.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    linhas, parametros, para_curva = [], {}, {}
    for run in args.runs:
        val = pd.read_csv(run / "predicoes_val_mama.csv")
        teste = pd.read_csv(run / "teste" / "predicoes_teste_mama.csv")
        parametros[run.name] = {}
        para_curva[run.name] = {"rotulo": teste.cancer.to_numpy(float), "prob": {}}
        for metodo in METODOS:
            recal = cal.ajustar(metodo, val.cancer.to_numpy(), val.prob.to_numpy())
            parametros[run.name][metodo] = recal.parametros
            for split, mamas in (("validacao", val), ("teste", teste)):
                p = recal.aplicar(mamas.prob.to_numpy())
                y = mamas.cancer.to_numpy()
                linhas.append({
                    "run": run.name, "metodo": metodo, "split": split, "n_mamas": len(y),
                    **cal.resumo(y, p, args.faixas),
                    "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
                })  # fmt: skip
                if split == "teste":
                    para_curva[run.name]["prob"][metodo] = p

    tabela = pd.DataFrame(linhas)
    tabela.to_csv(args.saida / "calibracao.csv", index=False)
    (args.saida / "parametros.json").write_text(json.dumps(parametros, indent=2), encoding="utf-8")
    curvas(para_curva, args.saida / "calibracao_teste.png", args.faixas)

    colunas = ["ece_quantidade", "ece_largura", "brier", "prob_media", "prevalencia", "roc_auc"]
    print("Parâmetros ajustados na validação:")
    print(json.dumps(parametros, indent=1))
    print("\nTeste hold-out, por mama (média das seeds):")
    teste = tabela[tabela.split == "teste"]
    print(teste.groupby("metodo", sort=False)[colunas].mean().round(4).to_string())
    print("\nPor run:")
    print(teste.set_index(["run", "metodo"])[colunas].round(4).to_string())
    print(f"\nSaídas em {args.saida}/")


if __name__ == "__main__":
    main()
