"""Mapas de influência (CAM) do classificador do RSNA e a avaliação quantitativa deles.

- ``mapa``: Grad-CAM, Grad-CAM++ ou ScoreCAM (biblioteca ``grad-cam``) para o
  logit de câncer, no último estágio convolucional (ou em outro, pela camada).
- ``aleatorizar_em_cascata``: teste de sanidade de Adebayo et al. (2018). Os
  pesos são reiniciados do topo (cabeça) para a base, um bloco por vez. Um
  método fiel ao modelo precisa produzir mapas cada vez mais diferentes; se o
  mapa quase não muda com o modelo destruído, ele explica a imagem, não o modelo.
- ``curva_de_perturbacao``: deleção e inserção de Petsiuk et al. (2018). Na
  deleção, os pixels da mama mais importantes pelo mapa viram fundo primeiro, e
  uma queda rápida da probabilidade indica um mapa fiel (área menor é melhor). Na
  inserção, parte-se da mama borrada e os pixels mais importantes voltam
  primeiro (área maior é melhor).

O RSNA não tem a região da lesão marcada, então não há IoU nem pointing game
contra a verdade; a fidelidade é medida contra o próprio modelo.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator

import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity
from torch import nn

METODOS = {"gradcam": GradCAM, "gradcam++": GradCAMPlusPlus, "scorecam": ScoreCAM}
FRACOES = (0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)


def blocos_do_topo_para_a_base(modelo: nn.Module) -> list[tuple[str, nn.Module]]:
    """Blocos na ordem da aleatorização em cascata (ConvNeXt e ResNet do timm)."""
    if hasattr(modelo, "stages"):
        estagios = [(f"estagio{i + 1}", e) for i, e in enumerate(modelo.stages)]
        return [("cabeca", modelo.head), *reversed(estagios), ("stem", modelo.stem)]
    if hasattr(modelo, "layer4"):
        camadas = [(f"layer{i}", getattr(modelo, f"layer{i}")) for i in (4, 3, 2, 1)]
        return [
            ("cabeca", modelo.fc),
            *camadas,
            ("stem", nn.ModuleList([modelo.conv1, modelo.bn1])),
        ]
    raise ValueError(f"arquitetura sem cascata definida: {type(modelo).__name__}")


def camada_alvo(modelo: nn.Module, estagio: int = -1) -> nn.Module:
    """Saída do estágio convolucional (o último por padrão)."""
    if hasattr(modelo, "stages"):
        return modelo.stages[estagio]
    if hasattr(modelo, "layer4"):
        return [modelo.layer1, modelo.layer2, modelo.layer3, modelo.layer4][estagio][-1]
    raise ValueError(f"arquitetura sem camada-alvo definida: {type(modelo).__name__}")


def mapa(
    modelo: nn.Module,
    entrada: torch.Tensor,
    metodo: str = "gradcam",
    estagio: int = -1,
    lote_scorecam: int = 16,
) -> np.ndarray:
    """(1, 3, H, W) -> mapa (H, W) em [0, 1] para o logit de câncer (sem flip, sem calibração).

    Padrão: Grad-CAM no último estágio (ConvNeXt: ``stages[-1]``, 768 x 24 x 16 para
    a entrada 768 x 512; ResNet: ``layer4[-1]``), reamostrado ao tamanho da entrada.
    Funciona na CPU (~1 s no ConvNeXt-Tiny 768 x 512). Não tem estado global: os
    ganchos são registrados e removidos a cada chamada, então duas chamadas no
    mesmo modelo não podem correr ao mesmo tempo (use a trava do modelo). Precisa
    de gradiente: não chame dentro de ``torch.no_grad()`` nem ``torch.inference_mode()``.
    O modelo deve estar em ``eval()``; os pesos não mudam.
    """
    with METODOS[metodo](model=modelo, target_layers=[camada_alvo(modelo, estagio)]) as cam:
        if metodo == "scorecam":
            cam.batch_size = lote_scorecam
        saida = cam(input_tensor=entrada, targets=[ClassifierOutputTarget(0)])
    return saida[0].astype(np.float32)


def reiniciar(bloco: nn.Module, gerador: torch.Generator) -> None:
    """Pesos novos e aleatórios em todo o bloco (inclusive o layer scale do ConvNeXt)."""
    for modulo in bloco.modules():
        if hasattr(modulo, "reset_parameters"):
            modulo.reset_parameters()
        for nome, parametro in modulo.named_parameters(recurse=False):
            if nome == "gamma":
                with torch.no_grad():
                    parametro.copy_(
                        torch.randn(parametro.shape, generator=gerador) * parametro.std()
                    )


def aleatorizar_em_cascata(modelo: nn.Module, semente: int = 0) -> Iterator[tuple[str, nn.Module]]:
    """Gera (nível, cópia do modelo) com os blocos reiniciados cumulativamente do topo para a base."""
    torch.manual_seed(semente)
    gerador = torch.Generator().manual_seed(semente)
    copia = copy.deepcopy(modelo).eval()
    for nome, bloco in blocos_do_topo_para_a_base(copia):
        reiniciar(bloco, gerador)
        yield nome, copia


def similaridade(
    a: np.ndarray, b: np.ndarray, mascara: np.ndarray, fator: int = 4
) -> dict[str, float]:
    """Spearman dos pixels da mama e SSIM entre dois mapas (reduzidos por ``fator``)."""
    alvo = (a.shape[1] // fator, a.shape[0] // fator)
    ra = cv2.resize(a, alvo, interpolation=cv2.INTER_AREA)
    rb = cv2.resize(b, alvo, interpolation=cv2.INTER_AREA)
    rm = cv2.resize(mascara.astype(np.uint8), alvo, interpolation=cv2.INTER_NEAREST) > 0
    if ra[rm].std() == 0 or rb[rm].std() == 0:
        rho = 0.0
    else:
        rho = float(spearmanr(ra[rm], rb[rm]).statistic)
    ssim = float(structural_similarity(ra, rb, data_range=1.0))
    return {"spearman": rho, "ssim": ssim}


def ordem_dos_pixels(
    importancia: np.ndarray, mascara: np.ndarray, bloco: int = 16, semente: int = 0
) -> np.ndarray:
    """Índices (planos) dos pixels da mama, por blocos ``bloco`` x ``bloco`` do mais importante
    para o menos (importância média do bloco na mama); empates entre blocos ao acaso.

    Perturbar em blocos, e não em pixels soltos, evita que a imagem vire um ruído
    de pontos pretos fora da distribuição de treino (que derruba a probabilidade
    com qualquer ordem, inclusive a aleatória).
    """
    altura, largura = mascara.shape
    linhas, colunas = np.divmod(np.arange(altura * largura), largura)
    id_bloco = (linhas // bloco) * ((largura + bloco - 1) // bloco) + colunas // bloco
    dentro = np.flatnonzero(mascara.ravel())
    ids = id_bloco[dentro]
    soma = np.bincount(ids, weights=importancia.ravel()[dentro].astype(np.float64))
    contagem = np.bincount(ids)
    media = np.divide(soma, contagem, out=np.zeros_like(soma), where=contagem > 0)
    desempate = np.random.default_rng(semente).random(media.size)
    posicao = np.empty(media.size, np.int64)
    posicao[np.lexsort((desempate, -media))] = np.arange(media.size)
    return dentro[np.argsort(posicao[ids], kind="stable")]


@torch.no_grad()
def curva_de_perturbacao(
    modelo: nn.Module,
    entrada: torch.Tensor,
    ordem: np.ndarray,
    modo: str,
    fundo: torch.Tensor,
    fracoes: tuple[float, ...] = FRACOES,
) -> np.ndarray:
    """Probabilidade de câncer a cada fração de pixels da mama perturbados (ordem dada).

    ``deletar``: os pixels viram ``fundo`` (o preto do canvas normalizado).
    ``inserir``: parte da mama borrada e devolve os pixels originais.
    """
    _, canais, altura, largura = entrada.shape
    plana = entrada[0].reshape(canais, -1)
    if modo == "deletar":
        base, destino = plana, fundo.reshape(canais, 1).expand_as(plana)
    elif modo == "inserir":
        borrada = torch.from_numpy(
            cv2.GaussianBlur(entrada[0].permute(1, 2, 0).cpu().numpy(), (0, 0), sigmaX=25)
        ).permute(2, 0, 1)
        borrada = borrada.to(entrada.device).reshape(canais, -1)
        dentro = torch.as_tensor(ordem, device=entrada.device)
        base = plana.clone()
        base[:, dentro] = borrada[:, dentro]
        destino = plana
    else:
        raise ValueError(modo)
    lote = []
    for fracao in fracoes:
        k = int(round(fracao * ordem.size))
        imagem = base.clone()
        if k:
            indices = torch.as_tensor(ordem[:k], device=entrada.device)
            imagem[:, indices] = destino[:, indices]
        lote.append(imagem.reshape(canais, altura, largura))
    probs = []
    for i in range(0, len(lote), 4):
        probs.append(torch.sigmoid(modelo(torch.stack(lote[i : i + 4])).float()).squeeze(1).cpu())
    return torch.cat(probs).numpy()


def area(curva: np.ndarray, fracoes: tuple[float, ...] = FRACOES) -> float:
    return float(np.trapezoid(curva, fracoes))


def concentracao_no_brilho(
    mapa_: np.ndarray, cinza: np.ndarray, mascara: np.ndarray, percentil: float = 99.0
) -> float:
    """Quanto o mapa se concentra nos pixels mais brilhantes da mama (metal, calcificações).

    Razão entre a fração da massa do mapa nesses pixels e a fração de área deles:
    1 = proporcional à área; bem acima de 1 = o mapa se concentra no brilho.
    """
    valores = cinza[mascara]
    if valores.size == 0 or mapa_[mascara].sum() == 0:
        return float("nan")
    brilho = mascara & (cinza >= np.percentile(valores, percentil))
    massa = mapa_[brilho].sum() / mapa_[mascara].sum()
    return float(massa / (brilho.sum() / mascara.sum()))


def massa_na_mama(mapa_: np.ndarray, mascara: np.ndarray) -> float:
    total = mapa_.sum()
    return float(mapa_[mascara].sum() / total) if total > 0 else float("nan")
