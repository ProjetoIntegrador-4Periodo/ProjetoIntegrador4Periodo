"""Confere que o serving reproduz o treino: Etapa 2 + modelo nas imagens da VALIDAÇÃO.

Lê N imagens da validação (PNGs da Etapa 1 no manifest_processado.csv) e
compara a probabilidade do serving com a gravada em predicoes_val_imagem.csv.
Nunca usa o split de teste. Rode a partir da raiz, na CPU:

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m serving.verificar --etapa1 /mnt/SSD2/Treino/rsna_fold0_etapa1 -n 24

A validação do treino rodou na GPU com precisão mista; na CPU (float32) a
diferença esperada é pequena, mas não zero.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from serving.api.config import carregar
from serving.api.modelo import ModeloTorch, carregar_run
from src.data.rsna_entrada import ler_pngs, preparar_entrada


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--etapa1", type=Path, required=True, help="pasta da Etapa 1 com o manifest"
    )
    parser.add_argument("-n", type=int, default=24, help="imagens da validação (metade positivas)")
    parser.add_argument("--tolerancia", type=float, default=0.02)
    args = parser.parse_args()

    cfg = replace(carregar(), tta_flip_vertical=False)
    run = carregar_run(cfg)
    gravadas = pd.read_csv(cfg.run_dir / "predicoes_val_imagem.csv")
    manifest = pd.read_csv(args.etapa1 / "manifest_processado.csv")
    manifest = manifest[(manifest.split == "val") & (manifest.status == "ok")]
    if (manifest.split == "test").any():
        raise SystemExit("o manifest filtrado contém teste")
    dados = gravadas.merge(
        manifest[["image_id", "png_anatomia", "png_mascara", "spacing_resultante_mm"]]
    )
    positivas = dados[dados.cancer == 1].sample(
        min(args.n // 2, (dados.cancer == 1).sum()), random_state=0
    )
    negativas = dados[dados.cancer == 0].sample(args.n - len(positivas), random_state=0)
    amostra = pd.concat([positivas, negativas])

    inicio = time.perf_counter()
    modelo = ModeloTorch(run, cfg)
    print(
        f"modelo {run.nome} carregado na {cfg.dispositivo} em {time.perf_counter() - inicio:.1f} s"
    )

    inicio = time.perf_counter()
    entradas = np.stack(
        [
            preparar_entrada(*ler_pngs(args.etapa1, a, m), s, run.entrada)
            for a, m, s in zip(
                amostra.png_anatomia,
                amostra.png_mascara,
                amostra.spacing_resultante_mm,
                strict=True,
            )
        ]
    )
    etapa2 = time.perf_counter() - inicio
    inicio = time.perf_counter()
    prob = modelo.prever(entradas)[:, 0]
    inferencia = time.perf_counter() - inicio

    amostra = amostra.assign(serving=prob, diferenca=np.abs(prob - amostra.prob.to_numpy()))
    print(
        amostra[
            ["image_id", "laterality", "view", "cancer", "prob", "serving", "diferenca"]
        ].to_string(index=False)
    )
    print(
        f"\n{len(amostra)} imagens | Etapa 2: {etapa2 / len(amostra):.3f} s/img | "
        f"modelo (CPU): {inferencia / len(amostra):.3f} s/img"
    )
    maxima = float(amostra.diferenca.max())
    print(f"diferença absoluta: média {amostra.diferenca.mean():.5f}, máxima {maxima:.5f}")
    if maxima > args.tolerancia:
        raise SystemExit(f"FALHOU: diferença máxima {maxima:.4f} > {args.tolerancia}")
    print(f"OK: serving reproduz a validação (tolerância {args.tolerancia})")


if __name__ == "__main__":
    main()
