"""Tabela da ablação de batch size, no formato pedido pelo escopo (seção 2.6).

Lê o arquivo de concluídos do ``scripts/rsna_ablacao_batch.sh`` (nome, batch,
lr e pasta do run) e monta, por tentativa, na melhor validação: ROC AUC com IC95
(bootstrap), PR AUC, F2, sensibilidade com especificidade de 90%, tempo por época
de referência, vazão e pico de VRAM. Rode a partir da raiz:

    python -m scripts.rsna_ablacao_resumo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def linha(nome: str, batch: int, lr: str, run: Path) -> dict:
    final = json.loads((run / "metricas_finais.json").read_text(encoding="utf-8"))
    historico = pd.read_csv(run / "historico.csv")
    val, ic = final["validacao"], final.get("ic95_validacao", {})
    roc_ic = ic.get("roc_auc", {})
    return {
        "nome": nome,
        "regra_lr": nome.split("_")[0],
        "batch": int(batch),
        "lr": float(lr),
        "roc_auc": val["roc_auc"],
        "roc_auc_ic_inf": roc_ic.get("ic_inferior"),
        "roc_auc_ic_sup": roc_ic.get("ic_superior"),
        "pr_auc": val["pr_auc"],
        "f2": val["f2_melhor"],
        "sens_esp90": val["sens_esp90"],
        "esp_sens90": val["esp_sens90"],
        "melhor_validacao": int(final["melhor_epoca"]) + 1,
        "validacoes": len(historico),
        "seg_por_epoca_treino": historico.segundos_treino.mean(),
        "imagens_s": historico.imagens_s_regime.median(),
        "vram_gb": historico.vram_pico_gb.max(),
        "run": run.name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--concluidos",
        type=Path,
        default=Path("/mnt/SSD2/rsna_treino/logs/ablacao_batch.concluidos"),
    )
    parser.add_argument("--saida", type=Path, default=Path("reports/ablacao_batch"))
    args = parser.parse_args()
    feitos = pd.read_csv(args.concluidos, sep="\t", names=["nome", "batch", "lr", "run"])
    tabela = pd.DataFrame(
        [linha(r.nome, r.batch, r.lr, Path(r.run)) for r in feitos.itertuples()]
    ).sort_values(["regra_lr", "batch"])
    args.saida.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(args.saida / "ablacao_batch.csv", index=False)
    mostrar = tabela.drop(columns=["run"]).copy()
    mostrar["roc_auc (IC95)"] = mostrar.apply(
        lambda r: f"{r.roc_auc:.3f} [{r.roc_auc_ic_inf:.3f}, {r.roc_auc_ic_sup:.3f}]", axis=1
    )
    mostrar["lr"] = mostrar.lr.map(lambda v: f"{v:.2e}")
    colunas = ["regra_lr", "batch", "lr", "roc_auc (IC95)", "pr_auc", "f2", "sens_esp90",
               "melhor_validacao", "seg_por_epoca_treino", "imagens_s", "vram_gb"]  # fmt: skip
    print(mostrar[colunas].round(4).to_string(index=False))
    print(f"\ntabela em {args.saida}/ablacao_batch.csv")


if __name__ == "__main__":
    main()
