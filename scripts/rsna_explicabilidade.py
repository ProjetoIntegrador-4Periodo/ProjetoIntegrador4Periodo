"""Explicabilidade de um treino final: mapas CAM, teste de sanidade e deleção/inserção.

Para um run de ``runs/`` (ConvNeXt ou ResNet do timm), sorteia imagens de cada
categoria no ponto de operação da validação (VP, FN, FP, VN), gera os mapas de
cada método e mede:

1. **Onde o mapa cai:** fração da massa dentro da mama e concentração nos pixels
   mais brilhantes (metal, calcificações).
2. **Teste de sanidade de Adebayo:** similaridade (Spearman e SSIM) entre o mapa
   original e o do modelo com pesos aleatorizados em cascata, do topo à base.
3. **Fidelidade (deleção e inserção):** nos alarmes do modelo (VP e FP), área sob a
   curva de probabilidade perturbando blocos de 16 px, contra duas referências:
   ordem aleatória e "pixels mais brilhantes primeiro".

As imagens (painéis com mamografias) vão para ``--saida``, fora do git: o escopo
proíbe imagens de pacientes no repositório público. No repositório fica só o
resumo numérico (``--resumo``). Rode a partir da raiz:

    python -m scripts.rsna_explicabilidade --run runs/final_v1_paciencia/convnext_tiny_cinza_seed2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

from src.data.rsna_dataset import MamografiaRSNA
from src.data.rsna_entrada import ConfigEtapa2, ler_pngs, montar_canvas
from src.explainability import rsna_cam as xai
from src.models.rsna_modelo import criar_modelo
from src.training.rsna_config import ConfigModelo, carregar_manifest
from src.training.rsna_execucao import carregar_configs
from src.utils.paths import CONFIGS_DIR

CATEGORIAS = ("VP", "FN", "FP", "VN")
NOMES_SPLIT = {"teste": "test", "validacao": "val"}


def carregar_run(run: Path, config: Path, dispositivo: torch.device):
    treino_usado = yaml.safe_load((run / "config_treino.yaml").read_text(encoding="utf-8"))
    etapa2_usada = yaml.safe_load((run / "config_etapa2.yaml").read_text(encoding="utf-8"))
    execucao = json.loads((run / "execucao.json").read_text(encoding="utf-8"))
    resumo = json.loads((run / "metricas_finais.json").read_text(encoding="utf-8"))
    _, cfg2_atual = carregar_configs(config)
    cfg2 = ConfigEtapa2.de_dict({**etapa2_usada, "caminhos": cfg2_atual.caminhos})
    hp = {k: v for k, v in treino_usado["hiperparametros"].items() if k != "batch_efetivo"}
    cfg_modelo = ConfigModelo(**{k: tuple(v) if isinstance(v, list) else v for k, v in hp.items()})
    modelo = criar_modelo(cfg_modelo, pretrained=False)
    checkpoint = torch.load(
        Path(execucao["checkpoint_dir"]) / "melhor.pt", map_location="cpu", weights_only=False
    )
    modelo.load_state_dict(checkpoint["modelo"])
    return modelo.to(dispositivo).eval(), cfg2, resumo


def sortear(predicoes: pd.DataFrame, limiar: float, n: int, semente: int) -> pd.DataFrame:
    """n imagens por categoria no limiar da validação (sorteio, não as mais extremas)."""
    positiva = predicoes.cancer == 1
    alarme = predicoes.prob >= limiar
    categoria = np.select(
        [positiva & alarme, positiva & ~alarme, ~positiva & alarme], ["VP", "FN", "FP"], "VN"
    )
    predicoes = predicoes.assign(categoria=categoria)
    partes = [
        predicoes[predicoes.categoria == c].sample(
            n=min(n, int((predicoes.categoria == c).sum())), random_state=semente
        )
        for c in CATEGORIAS
    ]
    return pd.concat(partes, ignore_index=True)


def colorir(mapa: np.ndarray, cinza: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    cor = cv2.applyColorMap((mapa * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    base = np.repeat(cinza[:, :, None], 3, axis=2).astype(np.float32)
    mistura = 0.55 * base + 0.45 * cor
    return np.where(mascara[:, :, None], mistura, base).astype(np.uint8)


def painel(destino: Path, cinza, mascara, mapas: dict, titulo: str) -> None:
    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(1, 1 + len(mapas), figsize=(2.6 * (1 + len(mapas)), 4.2))
    eixos[0].imshow(cinza, cmap="gray")
    eixos[0].set_title("entrada", fontsize=9)
    for eixo, (nome, m) in zip(eixos[1:], mapas.items(), strict=True):
        eixo.imshow(colorir(m, cinza, mascara))
        eixo.set_title(nome, fontsize=9)
    for eixo in eixos:
        eixo.axis("off")
    fig.suptitle(titulo, fontsize=9)
    fig.tight_layout()
    fig.savefig(destino, dpi=110)
    plt.close(fig)


def grade(destino: Path, itens: list, metodo: str, titulo: str, colunas: int = 8) -> None:
    import matplotlib.pyplot as plt

    if not itens:
        return
    linhas = int(np.ceil(len(itens) / colunas))
    fig, eixos = plt.subplots(linhas, colunas, figsize=(1.9 * colunas, 2.9 * linhas), squeeze=False)
    for eixo in eixos.ravel():
        eixo.axis("off")
    for eixo, item in zip(eixos.ravel(), itens, strict=False):
        eixo.imshow(colorir(item["mapas"][metodo], item["cinza"], item["mascara"]))
        eixo.set_title(f"{item['categoria']} p={item['prob']:.2f}", fontsize=7.5)
    fig.suptitle(titulo, fontsize=10)
    fig.tight_layout()
    fig.savefig(destino, dpi=110)
    plt.close(fig)


def grafico_sanidade(destino: Path, tabela: pd.DataFrame, exemplo: dict) -> None:
    import matplotlib.pyplot as plt

    niveis = list(dict.fromkeys(tabela.nivel))
    metodos = list(dict.fromkeys(tabela.metodo))
    cores = {"gradcam": "#2a78d6", "gradcam++": "#eb6834", "scorecam": "#1baf7a"}
    fig = plt.figure(figsize=(13, 6.2))
    eixo = fig.add_subplot(2, 1, 1)
    for metodo in metodos:
        media = (
            tabela[tabela.metodo == metodo]
            .groupby("nivel", sort=False)
            .spearman.agg(["mean", "std"])
        )
        media = media.reindex(niveis)
        eixo.errorbar(range(len(niveis)), media["mean"], yerr=media["std"], marker="o", capsize=3,
                      color=cores.get(metodo), label=metodo)  # fmt: skip
    eixo.axhline(0, color="#b5b4ae", lw=1)
    eixo.set_xticks(range(len(niveis)), ["original"] + [f"+ {n}" for n in niveis[1:]])
    eixo.set_ylabel("Spearman com o mapa original")
    eixo.set_ylim(-0.5, 1.05)
    eixo.set_title(
        "Teste de sanidade (Adebayo): pesos aleatorizados em cascata, do topo para a base"
    )
    eixo.legend()
    eixo.grid(alpha=0.3)
    if exemplo:
        for i, nivel in enumerate(niveis):
            ax = fig.add_subplot(2, len(niveis), len(niveis) + i + 1)
            ax.imshow(colorir(exemplo["mapas"][nivel], exemplo["cinza"], exemplo["mascara"]))
            ax.set_title(nivel if i else "original", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(destino, dpi=120)
    plt.close(fig)


def grafico_perturbacao(destino: Path, curvas: dict) -> None:
    import matplotlib.pyplot as plt

    cores = {"gradcam": "#2a78d6", "gradcam++": "#eb6834", "scorecam": "#1baf7a",
             "aleatorio": "#8a8984", "brilho": "#eda100"}  # fmt: skip
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
    for eixo, modo, titulo in zip(
        eixos,
        ("deletar", "inserir"),
        ("Deleção (menor é melhor)", "Inserção (maior é melhor)"),
        strict=True,
    ):
        for nome, por_modo in curvas.items():
            matriz = np.array(por_modo[modo])
            media = matriz.mean(0)
            eixo.plot(
                xai.FRACOES,
                media,
                "o-",
                ms=3,
                color=cores.get(nome),
                label=f"{nome} (área {xai.area(media):.3f})",
            )
        eixo.set_xlabel("fração dos pixels da mama perturbados")
        eixo.set_ylabel("probabilidade de câncer (média)")
        eixo.set_title(titulo)
        eixo.legend(fontsize=8)
        eixo.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(destino, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "treino.yaml")
    parser.add_argument("--split", choices=list(NOMES_SPLIT), default="teste")
    parser.add_argument("--n", type=int, default=8, help="imagens por categoria (VP, FN, FP, VN)")
    parser.add_argument("--metodos", nargs="+", default=["gradcam", "gradcam++", "scorecam"])
    parser.add_argument("--n-sanidade", type=int, default=12)
    parser.add_argument("--n-perturbacao", type=int, default=16)
    parser.add_argument("--semente", type=int, default=0)
    parser.add_argument("--bloco", type=int, default=16, help="lado do bloco perturbado (px)")
    parser.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--saida", type=Path, default=Path("/mnt/SSD2/rsna_treino/explicabilidade"))
    parser.add_argument("--resumo", type=Path, default=Path("reports/explicabilidade"))
    args = parser.parse_args()

    inicio = time.time()
    dispositivo = torch.device(args.dispositivo)
    modelo, cfg2, resumo_run = carregar_run(args.run, args.config, dispositivo)
    saida = args.saida / args.run.name / args.split
    (saida / "paineis").mkdir(parents=True, exist_ok=True)
    args.resumo.mkdir(parents=True, exist_ok=True)

    split = NOMES_SPLIT[args.split]
    if split == "test":
        predicoes = pd.read_csv(args.run / "teste" / "predicoes_teste_imagem.csv")
    else:
        predicoes = pd.read_csv(args.run / "predicoes_val_imagem.csv")
    limiar = float(resumo_run["limiar_selecao"])
    amostra = sortear(predicoes, limiar, args.n, args.semente)
    manifest = carregar_manifest(
        cfg2.caminhos["etapa1_dir"], (split,), permitir_teste=split == "test"
    )
    manifest = manifest.set_index("image_id").loc[amostra.image_id].reset_index()
    dataset = MamografiaRSNA.da_config(cfg2, manifest, treino=False)
    entrada_cfg = cfg2.entrada
    fundo = torch.tensor(
        [-m / d for m, d in zip(entrada_cfg.media, entrada_cfg.desvio, strict=True)],
        dtype=torch.float32,
    ).to(dispositivo)
    print(
        f"{args.run.name} | {args.split} | limiar {limiar:.4f} | dispositivo {dispositivo} | "
        f"amostra {amostra.categoria.value_counts().reindex(CATEGORIAS).to_dict()}"
    )

    itens, linhas = [], []
    for i, linha in amostra.iterrows():
        x, rotulo = dataset[i]
        x = x[None].to(dispositivo)
        anatomia, mascara = ler_pngs(
            Path(cfg2.caminhos["etapa1_dir"]), *manifest.loc[i, ["png_anatomia", "png_mascara"]]
        )
        cinza, mascara_canvas, _ = montar_canvas(
            anatomia, mascara, entrada_cfg.altura, entrada_cfg.largura
        )
        with torch.no_grad():
            prob = float(torch.sigmoid(modelo(x)).item())
        mapas = {}
        for metodo in args.metodos:
            t0 = time.time()
            mapas[metodo] = xai.mapa(modelo, x, metodo)
            linhas.append({
                "image_id": int(linha.image_id), "categoria": linha.categoria, "cancer": int(rotulo),
                "prob": prob, "prob_salva": float(linha.prob), "metodo": metodo,
                "massa_na_mama": xai.massa_na_mama(mapas[metodo], mascara_canvas),
                "concentracao_brilho_p99": xai.concentracao_no_brilho(mapas[metodo], cinza, mascara_canvas),
                "segundos": time.time() - t0,
            })  # fmt: skip
        item = {"image_id": int(linha.image_id), "categoria": linha.categoria, "prob": prob,
                "cinza": cinza, "mascara": mascara_canvas, "mapas": mapas, "x": x}  # fmt: skip
        itens.append(item)
        painel(saida / "paineis" / f"{linha.categoria}_{int(linha.image_id)}.png", cinza, mascara_canvas,
               mapas, f"{linha.categoria} | image_id {int(linha.image_id)} | câncer={int(rotulo)} | p={prob:.3f}")  # fmt: skip
        print(f"  [{i + 1}/{len(amostra)}] {linha.categoria} {int(linha.image_id)} p={prob:.3f} "
              + " ".join(f"{r['metodo']}={r['segundos']:.1f}s" for r in linhas[-len(args.metodos):]))  # fmt: skip
    mapas_df = pd.DataFrame(linhas)
    mapas_df.to_csv(saida / "mapas.csv", index=False)
    for metodo in args.metodos:
        grade(saida / f"grade_{metodo}.png", itens, metodo,
              f"{args.run.name} | {args.split} | {metodo} (VP, FN, FP, VN)")  # fmt: skip
    delta = (mapas_df.prob - mapas_df.prob_salva).abs().max()
    print(f"conferência: maior diferença entre a prob. recalculada e a salva = {delta:.2e}")

    # Sanidade: prioriza as positivas (VP e FN), onde o mapa interessa mais.
    ordem = sorted(itens, key=lambda it: CATEGORIAS.index(it["categoria"]))
    sanidade, exemplo = [], {}
    for k, item in enumerate(ordem[: args.n_sanidade]):
        mapas_niveis = {}
        for metodo in args.metodos:
            mapas_niveis[(metodo, "original")] = item["mapas"][metodo]
        for nivel, aleatorio in xai.aleatorizar_em_cascata(modelo, args.semente):
            for metodo in args.metodos:
                m = xai.mapa(aleatorio, item["x"], metodo)
                mapas_niveis[(metodo, nivel)] = m
        for (metodo, nivel), m in mapas_niveis.items():
            sim = xai.similaridade(item["mapas"][metodo], m, item["mascara"])
            sanidade.append({"image_id": item["image_id"], "categoria": item["categoria"],
                             "metodo": metodo, "nivel": nivel, **sim})  # fmt: skip
        if k == 0:
            exemplo = {"cinza": item["cinza"], "mascara": item["mascara"],
                       "mapas": {n: m for (me, n), m in mapas_niveis.items() if me == args.metodos[0]}}  # fmt: skip
        print(f"  sanidade [{k + 1}/{min(args.n_sanidade, len(ordem))}] {item['image_id']}")
    sanidade_df = pd.DataFrame(sanidade)
    sanidade_df.to_csv(saida / "sanidade.csv", index=False)
    grafico_sanidade(saida / "sanidade.png", sanidade_df, exemplo)

    # Deleção e inserção nos alarmes do modelo (VP e FP): só onde a probabilidade é alta
    # faz sentido medir quanto ela cai. Referências: ordem aleatória e "brilho primeiro".
    positivas = [it for it in ordem if it["categoria"] in ("VP", "FP")][: args.n_perturbacao]
    curvas: dict[str, dict[str, list]] = {}
    perturbacao = []
    for k, item in enumerate(positivas):
        importancias = dict(item["mapas"])
        importancias["aleatorio"] = np.random.default_rng(args.semente + k).random(
            item["cinza"].shape
        )
        importancias["brilho"] = item["cinza"].astype(np.float32)
        for nome, imp in importancias.items():
            ordem_px = xai.ordem_dos_pixels(imp, item["mascara"], args.bloco, args.semente)
            for modo in ("deletar", "inserir"):
                curva = xai.curva_de_perturbacao(modelo, item["x"], ordem_px, modo, fundo)
                curvas.setdefault(nome, {"deletar": [], "inserir": []})[modo].append(curva)
                perturbacao.append({"image_id": item["image_id"], "categoria": item["categoria"],
                                    "referencia": nome, "modo": modo, "area": xai.area(curva),
                                    **{f"p_{f:g}": v for f, v in zip(xai.FRACOES, curva, strict=True)}})  # fmt: skip
        print(f"  perturbação [{k + 1}/{len(positivas)}] {item['image_id']}")
    perturbacao_df = pd.DataFrame(perturbacao)
    perturbacao_df.to_csv(saida / "perturbacao.csv", index=False)
    grafico_perturbacao(saida / "perturbacao.png", curvas)

    resumo = {
        "run": args.run.name, "split": args.split, "limiar": limiar, "semente": args.semente,
        "bloco_perturbacao_px": args.bloco, "metodos": args.metodos,
        "n_por_categoria": amostra.categoria.value_counts().reindex(CATEGORIAS).fillna(0).astype(int).to_dict(),
        "onde_o_mapa_cai": mapas_df.groupby("metodo")[["massa_na_mama", "concentracao_brilho_p99", "segundos"]].mean().round(4).to_dict(orient="index"),
        "concentracao_brilho_por_categoria": mapas_df.pivot_table(index="categoria", columns="metodo", values="concentracao_brilho_p99").round(3).to_dict(),
        "sanidade_spearman_media": sanidade_df.pivot_table(index="nivel", columns="metodo", values="spearman", sort=False).round(3).to_dict(),
        "sanidade_ssim_media": sanidade_df.pivot_table(index="nivel", columns="metodo", values="ssim", sort=False).round(3).to_dict(),
        "perturbacao_area_media": perturbacao_df.pivot_table(index="referencia", columns="modo", values="area").round(4).to_dict(),
        "n_sanidade": int(sanidade_df.image_id.nunique()), "n_perturbacao": len(positivas),
        "segundos_total": round(time.time() - inicio, 1),
    }  # fmt: skip
    destino_resumo = args.resumo / f"{args.run.name}_{args.split}.json"
    destino_resumo.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumo, indent=1, ensure_ascii=False))
    print(f"imagens em {saida}/ | resumo em {destino_resumo}")


if __name__ == "__main__":
    main()
