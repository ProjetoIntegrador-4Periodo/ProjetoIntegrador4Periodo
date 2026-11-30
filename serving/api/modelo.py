"""Carrega o run servido (configs, checkpoint, limiares) e faz a predição.

Tudo o que define a entrada e o modelo vem das configs gravadas no próprio run,
como em ``scripts/rsna_avaliar_teste.py``. Os limiares, a calibração e as
referências de desempenho vêm só da validação; as métricas do teste hold-out são
lidas do JSON já gerado (nada é reavaliado aqui).

O preditor devolve sempre o escore bruto (a sigmoide do logit, a mesma escala dos
limiares). A calibração só produz a probabilidade exibida; as faixas nunca a usam.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import yaml

from src.data.rsna_entrada import ConfigEntrada, ConfigEtapa2
from src.data.rsna_imagem import Parametros
from src.evaluation import rsna_calibracao

from .config import ConfigServing


class Preditor(Protocol):
    """(N, 3, H, W) float32 -> (N, P) probabilidades; P = 1 ou 2 (com o flip vertical)."""

    def prever(self, entradas: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Limiares:
    # Maior limiar com sensibilidade >= 90% na validação (ponto de alta sensibilidade).
    sens90: float
    # Limiar da métrica de seleção (melhor F2 na validação).
    selecao: float


@dataclass(frozen=True)
class Calibracao:
    """Recalibrador ajustado nas mamas da validação do run (escore bruto -> probabilidade)."""

    metodo: str
    parametros: dict[str, float]
    n_mamas: int
    ece_antes: float
    ece_depois: float
    recalibrador: rsna_calibracao.Recalibrador

    def probabilidade(self, escore: float) -> float:
        return float(self.recalibrador.aplicar(np.array([escore]))[0])

    def publico(self) -> dict[str, Any]:
        return {
            "metodo": self.metodo,
            "parametros": self.parametros,
            "ajustada_em": "validação do run (escore por mama)",
            "n_mamas": self.n_mamas,
            "ece_antes": round(self.ece_antes, 4),
            "ece_depois": round(self.ece_depois, 4),
        }


def ajustar_calibracao(metodo: str, rotulo: np.ndarray, escore: np.ndarray) -> Calibracao:
    recal = rsna_calibracao.ajustar(metodo, rotulo, escore)
    return Calibracao(
        metodo=metodo,
        parametros={k: float(v) for k, v in recal.parametros.items()},
        n_mamas=len(rotulo),
        ece_antes=rsna_calibracao.ece(rotulo, escore),
        ece_depois=rsna_calibracao.ece(rotulo, recal.aplicar(escore)),
        recalibrador=recal,
    )


@dataclass(frozen=True)
class RunServido:
    nome: str
    timm_nome: str
    entrada: ConfigEntrada
    parametros_etapa1: Parametros
    limiares: Limiares
    checkpoint: Path
    commit: str
    metrica_selecao: str
    # Escores por mama da validação, ordenados: dão o percentil de um escore novo.
    escores_validacao: np.ndarray
    resumo: dict[str, Any]
    # None = sem calibração: o front avisa que o escore não é probabilidade.
    calibracao: Calibracao | None = None

    def percentil_validacao(self, escore: float) -> float:
        """Fração das mamas da validação com escore menor que ``escore`` (0 a 100)."""
        if self.escores_validacao.size == 0:
            return float("nan")
        abaixo = np.searchsorted(self.escores_validacao, escore, side="left")
        return round(100 * abaixo / self.escores_validacao.size, 1)


def _ler_yaml(caminho: Path) -> dict[str, Any]:
    return yaml.safe_load(caminho.read_text(encoding="utf-8"))


def _ler_json(caminho: Path) -> dict[str, Any]:
    return json.loads(caminho.read_text(encoding="utf-8"))


def _no_limiar(rotulo: np.ndarray, escore: np.ndarray, limiar: float) -> dict[str, float]:
    positivo = escore >= limiar
    vp = int((positivo & (rotulo == 1)).sum())
    fn = int((~positivo & (rotulo == 1)).sum())
    vn = int((~positivo & (rotulo == 0)).sum())
    fp = int((positivo & (rotulo == 0)).sum())
    return {
        "sensibilidade": vp / max(vp + fn, 1),
        "especificidade": vn / max(vn + fp, 1),
    }


def carregar_run(cfg: ConfigServing) -> RunServido:
    run = cfg.run_dir
    if not run.is_dir():
        raise FileNotFoundError(f"run_dir não encontrado: {run}")
    treino = _ler_yaml(run / "config_treino.yaml")
    etapa2 = ConfigEtapa2.de_dict(_ler_yaml(run / "config_etapa2.yaml"))
    execucao = _ler_json(run / "execucao.json")
    finais = _ler_json(run / "metricas_finais.json")

    pp = _ler_yaml(cfg.pipeline_config)["preprocessamento"]
    parametros = Parametros(**{k: pp[k] for k in Parametros.__dataclass_fields__})

    checkpoint = cfg.checkpoint or Path(execucao["checkpoint_dir"]) / "melhor.pt"
    limiares = Limiares(
        sens90=float(finais["validacao"]["limiar_sens90"]),
        selecao=float(finais["limiar_selecao"]),
    )

    validacao = finais["validacao"]
    resumo: dict[str, Any] = {
        "validacao": {
            "roc_auc": validacao.get("roc_auc"),
            "pr_auc": validacao.get("pr_auc"),
            "n_mamas": validacao.get("n_mamas"),
            "n_positivas": validacao.get("n_positivas"),
        },
        "teste": None,
        "melhor_epoca": finais.get("melhor_epoca"),
    }

    escores = np.array([], dtype=np.float64)
    calibracao = None
    arquivo_mamas = run / "predicoes_val_mama.csv"
    if cfg.calibracao and not arquivo_mamas.is_file():
        raise FileNotFoundError(f"calibracao: {cfg.calibracao} precisa de {arquivo_mamas}")
    if arquivo_mamas.is_file():
        mamas = pd.read_csv(arquivo_mamas)
        escores = np.sort(mamas.prob.to_numpy(np.float64))
        rotulo, prob = mamas.cancer.to_numpy(), mamas.prob.to_numpy()
        resumo["validacao"]["pontos_de_operacao"] = {
            "sens90": _no_limiar(rotulo, prob, limiares.sens90),
            "selecao": _no_limiar(rotulo, prob, limiares.selecao),
        }
        if cfg.calibracao:
            calibracao = ajustar_calibracao(cfg.calibracao, rotulo, prob)

    arquivo_teste = run / "teste" / "metricas_teste.json"
    if arquivo_teste.is_file():
        teste = _ler_json(arquivo_teste)
        resumo["teste"] = {
            "roc_auc": teste["sem_limiar"].get("roc_auc"),
            "pr_auc": teste["sem_limiar"].get("pr_auc"),
            "n_mamas": teste["sem_limiar"].get("n_mamas"),
            "n_positivas": teste["sem_limiar"].get("n_positivas"),
            "pontos_de_operacao": {
                ponto: {k: valores[k] for k in ("sensibilidade", "especificidade")}
                for ponto, valores in teste["pontos_de_operacao"].items()
            },
        }

    return RunServido(
        nome=run.name,
        timm_nome=treino["hiperparametros"]["timm_nome"],
        entrada=etapa2.entrada,
        parametros_etapa1=parametros,
        limiares=limiares,
        checkpoint=checkpoint,
        commit=str(execucao.get("commit", "")),
        metrica_selecao=str(finais.get("metrica_selecao", "")),
        escores_validacao=escores,
        resumo=resumo,
        calibracao=calibracao,
    )


def sha256_arquivo(caminho: Path) -> str:
    resumo = hashlib.sha256()
    with open(caminho, "rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


class ModeloTorch:
    """O checkpoint do run em ``eval``; seguro para chamar de várias threads."""

    def __init__(self, run: RunServido, cfg: ConfigServing, lote: int = 4) -> None:
        import torch

        from src.models.rsna_modelo import criar_modelo
        from src.training.rsna_config import ConfigModelo

        treino = _ler_yaml(cfg.run_dir / "config_treino.yaml")
        hp = {k: v for k, v in treino["hiperparametros"].items() if k != "batch_efetivo"}
        cfg_modelo = ConfigModelo(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in hp.items()}
        )

        if cfg.dispositivo == "cpu":
            torch.set_num_threads(cfg.threads_cpu)
        elif not torch.cuda.is_available():
            raise RuntimeError("dispositivo: cuda, mas a GPU não está disponível")
        self.dispositivo = torch.device(cfg.dispositivo)
        self.tta = cfg.tta_flip_vertical
        self.lote = lote

        modelo = criar_modelo(cfg_modelo, pretrained=False)
        # weights_only=False: o checkpoint é do nosso treino e guarda configs junto dos pesos.
        checkpoint = torch.load(run.checkpoint, map_location="cpu", weights_only=False)
        modelo.load_state_dict(checkpoint["modelo"])
        self.epoca = checkpoint.get("epoca")
        self.modelo = modelo.to(self.dispositivo).eval()
        self._torch = torch
        self._trava = threading.Lock()

    def prever(self, entradas: np.ndarray) -> np.ndarray:
        torch = self._torch
        saidas = []
        with self._trava, torch.inference_mode():
            for inicio in range(0, len(entradas), self.lote):
                x = torch.from_numpy(np.ascontiguousarray(entradas[inicio : inicio + self.lote]))
                x = x.to(self.dispositivo)
                lotes = [x, torch.flip(x, dims=[2])] if self.tta else [x]
                logits = torch.stack([self.modelo(v).float().squeeze(1) for v in lotes], dim=1)
                saidas.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(saidas, axis=0) if saidas else np.zeros((0, 1), np.float32)

    def mapa(self, entrada: np.ndarray) -> np.ndarray:
        """(3, H, W) float32 -> Grad-CAM (H, W) em [0, 1] no canvas, para o logit sem flip.

        ``src.explainability.rsna_cam.mapa`` no último estágio do modelo. Usa a mesma
        trava das predições (os ganchos do Grad-CAM entram no modelo compartilhado) e
        precisa de gradiente, então roda fora do ``inference_mode``.
        """
        from src.explainability.rsna_cam import mapa

        torch = self._torch
        x = torch.from_numpy(np.ascontiguousarray(entrada[None])).to(self.dispositivo)
        with self._trava, torch.enable_grad():
            return mapa(self.modelo, x)
