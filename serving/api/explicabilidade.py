"""Mapa de calor (RF-12): do Grad-CAM no canvas da Etapa 2 ao PNG sobre a anatomia da Etapa 1.

O Grad-CAM vem de ``src.explainability.rsna_cam.mapa`` (último estágio do modelo,
logit sem flip), calculado pelo preditor no canvas 768x512. Aqui ele volta para
as coordenadas da anatomia da Etapa 1, a imagem que o front exibe: a mesma
janela de ``montar_canvas`` (mama encostada à esquerda, centrada na vertical,
sem esticar), redimensionada para o tamanho da anatomia. Fora da mama o mapa é
transparente. O front só sobrepõe as duas camadas, com o mesmo espelhamento.

O mapa mostra influência sobre o modelo, não a localização da lesão (RD-15).
"""

from __future__ import annotations

import cv2
import numpy as np

MOTIVO_INDISPONIVEL = "O mapa de calor não está disponível neste serviço (preditor sem Grad-CAM)."
ALFA_MAXIMO = 0.6


def janela_no_canvas(
    altura_img: int, largura_img: int, altura: int, largura: int
) -> tuple[slice, slice]:
    """Onde a anatomia (altura_img x largura_img) ficou no canvas, como em ``montar_canvas``."""
    escala = min(altura / altura_img, largura / largura_img)
    largura_c = min(largura, max(1, round(largura_img * escala)))
    altura_c = min(altura, max(1, round(altura_img * escala)))
    y0 = (altura - altura_c) // 2
    return slice(y0, y0 + altura_c), slice(0, largura_c)


def desfazer_canvas(mapa_canvas: np.ndarray, forma_anatomia: tuple[int, int]) -> np.ndarray:
    """Mapa (altura, largura) do canvas -> mapa no tamanho da anatomia da Etapa 1."""
    altura, largura = mapa_canvas.shape
    altura_img, largura_img = forma_anatomia
    linhas, colunas = janela_no_canvas(altura_img, largura_img, altura, largura)
    recorte = np.ascontiguousarray(mapa_canvas[linhas, colunas], dtype=np.float32)
    return cv2.resize(recorte, (largura_img, altura_img), interpolation=cv2.INTER_LINEAR)


def colorir(mapa: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """Mapa [0, 1] -> BGRA uint8: escala jet, transparência proporcional ao valor e 0 fora da mama."""
    valor = np.clip(mapa, 0.0, 1.0)
    cor = cv2.applyColorMap((valor * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alfa = np.where(mascara, valor * ALFA_MAXIMO * 255, 0).astype(np.uint8)
    return np.dstack([cor, alfa])


def png_do_mapa(mapa_canvas: np.ndarray, mascara: np.ndarray) -> bytes:
    """Grad-CAM do canvas + máscara da Etapa 1 -> PNG BGRA do tamanho da anatomia."""
    mapa = desfazer_canvas(mapa_canvas, mascara.shape)
    ok, dados = cv2.imencode(".png", colorir(mapa, mascara > 0), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("Falha ao codificar o PNG do mapa")
    return dados.tobytes()
