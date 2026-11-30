"""Registro de cada treino: arquivos padronizados em runs/ e o MLflow.

Os arquivos de runs/<nome>/ são a fonte que vai para o git e que o script de
comparação lê; o MLflow é a interface para navegar e comparar runs. Os dois
recebem as mesmas métricas. Checkpoints nunca sobem como artefato: o caminho
deles fica na tag ``checkpoint_dir``.

No MLflow, cada modo tem o seu experimento (``<experimento>_ajuste`` e
``<experimento>_final``), as tentativas de ajuste ficam dentro de um run-pai
por estudo (``--estudo``) e as métricas vão com prefixo (``val/``, ``treino/``,
``sistema/``, ``progresso/``, ``melhor/``), que a interface mostra em seções.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import socket
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.utils.paths import PROJECT_ROOT

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def commit_atual() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "alteracoes_locais": bool(git("status", "--porcelain", "-uno")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "desconhecido", "alteracoes_locais": True}


def informacoes_da_maquina(nome: str = "") -> dict[str, Any]:
    import timm
    import torch

    info: dict[str, Any] = {
        "maquina": nome or socket.gethostname(),
        "sistema": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": None,
        "vram_gb": None,
        "driver": None,
    }
    if torch.cuda.is_available():
        propriedades = torch.cuda.get_device_properties(0)
        info["gpu"] = propriedades.name
        info["vram_gb"] = round(propriedades.total_memory / 2**30, 2)
        with contextlib.suppress(OSError, subprocess.CalledProcessError, IndexError):
            info["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, check=True,
            ).stdout.strip().splitlines()[0]  # fmt: skip
    return info


def achatar(dados: dict[str, Any], prefixo: str = "") -> dict[str, Any]:
    """{'a': {'b': 1}} -> {'a.b': 1}, para os params do MLflow."""
    plano: dict[str, Any] = {}
    for chave, valor in dados.items():
        nome = f"{prefixo}{chave}"
        if isinstance(valor, dict):
            plano.update(achatar(valor, f"{nome}."))
        else:
            plano[nome] = list(valor) if isinstance(valor, tuple) else valor
    return plano


def gravar_yaml(caminho: Path, dados: dict[str, Any]) -> None:
    with open(caminho, "w", encoding="utf-8") as arquivo:
        yaml.safe_dump(_simples(dados), arquivo, allow_unicode=True, sort_keys=False)


def gravar_json(caminho: Path, dados: dict[str, Any]) -> None:
    with open(caminho, "w", encoding="utf-8") as arquivo:
        json.dump(_simples(dados), arquivo, ensure_ascii=False, indent=2)


def _simples(valor: Any) -> Any:
    if isinstance(valor, dict):
        return {k: _simples(v) for k, v in valor.items()}
    if isinstance(valor, list | tuple):
        return [_simples(v) for v in valor]
    if hasattr(valor, "item") and not isinstance(valor, list | tuple | dict):
        valor = valor.item()  # escalares do numpy
    if isinstance(valor, float) and valor != valor:
        return None  # NaN não é JSON/YAML portável
    return valor


_TREINO = {"loss_treino": "treino/loss", "lr": "treino/lr"}
_SISTEMA = {
    "imagens_s", "imagens_s_regime", "imagens_s_validacao_regime",
    "segundos_treino", "segundos_validacao", "vram_pico_gb",
}  # fmt: skip
_PROGRESSO = {"epoca", "passo", "epocas_amostragem", "melhorou"}


def nome_no_mlflow(chave: str) -> str:
    """Nome de uma coluna do historico.csv no MLflow: o prefixo vira a seção na interface."""
    if chave.startswith("val_"):
        return "val/" + chave.removeprefix("val_")
    if chave in _TREINO:
        return _TREINO[chave]
    if chave in _SISTEMA:
        return f"sistema/{chave}"
    if chave in _PROGRESSO:
        return f"progresso/{chave}"
    return chave


def experimento_do_modo(base: str, modo: str | None) -> str:
    """``rsna_fold0`` -> ``rsna_fold0_ajuste`` / ``rsna_fold0_final``."""
    return f"{base}_{modo}" if modo else base


class Registro:
    """
    MLflow opcional (``mlflow.ativo``) por trás de uma interface mínima.

    ``run_id`` vai para o checkpoint: ao retomar um treino, as métricas
    continuam no mesmo run. Com ``estudo``, um run novo nasce dentro do
    run-pai daquele estudo, criado na primeira tentativa.
    """

    def __init__(
        self,
        cfg_mlflow: dict[str, Any],
        modo: str | None = None,
        estudo: str | None = None,
        rotulo: str | None = None,
    ) -> None:
        self.ativo = bool(cfg_mlflow.get("ativo", False))
        self.run_id: str | None = None
        self.estudo = estudo
        self.rotulo = rotulo  # nome do run no MLflow; sem ele, o nome da pasta
        if not self.ativo:
            return
        import mlflow

        self.mlflow = mlflow
        mlflow.set_tracking_uri(cfg_mlflow["tracking_uri"])
        nome = experimento_do_modo(cfg_mlflow.get("experimento", "rsna_fold0"), modo)
        if mlflow.get_experiment_by_name(nome) is None:
            artefatos = cfg_mlflow.get("artefatos_dir")
            local = Path(artefatos).resolve().as_uri() if artefatos else None
            mlflow.create_experiment(nome, artifact_location=local)
        self.experimento_id = mlflow.set_experiment(nome).experiment_id

    def run_do_estudo(self, estudo: str) -> str:
        """Id do run-pai do estudo, criado (já encerrado) se ainda não existir."""
        cliente = self.mlflow.MlflowClient()
        # Compara o nome aqui, não no filtro: o filtro do MLflow não escapa aspas.
        for run in cliente.search_runs([self.experimento_id], "tags.tipo = 'estudo'"):
            if run.data.tags.get("estudo") == estudo:
                return run.info.run_id
        pai = cliente.create_run(
            self.experimento_id, run_name=estudo, tags={"tipo": "estudo", "estudo": estudo}
        )
        cliente.set_terminated(pai.info.run_id)
        return pai.info.run_id

    def iniciar(
        self, nome: str, params: dict[str, Any], tags: dict[str, Any], run_id: str | None
    ) -> None:
        if not self.ativo:
            return
        if run_id:
            self.mlflow.start_run(run_id=run_id)
        else:
            pai = {"mlflow.parentRunId": self.run_do_estudo(self.estudo)} if self.estudo else {}
            self.mlflow.start_run(run_name=self.rotulo or nome, tags={**pai, "pasta": nome})
            planos = achatar(params)
            itens = [(k, str(v)[:6000]) for k, v in planos.items()]
            for inicio in range(0, len(itens), 100):
                self.mlflow.log_params(dict(itens[inicio : inicio + 100]))
        if self.estudo:
            tags = {**tags, "estudo": self.estudo}
        self.mlflow.set_tags({k: str(v) for k, v in tags.items()})
        self.run_id = self.mlflow.active_run().info.run_id

    def epoca(self, metricas: dict[str, float], passo: int) -> None:
        """Métricas de uma validação, no passo do otimizador (o eixo x no MLflow)."""
        if self.ativo:
            validas = {
                nome_no_mlflow(k): float(v) for k, v in metricas.items() if v is not None and v == v
            }
            self.mlflow.log_metrics(validas, step=passo)

    def resumo(self, metricas: dict[str, float]) -> None:
        if self.ativo:
            self.mlflow.log_metrics(
                {k: float(v) for k, v in metricas.items() if v is not None and v == v}
            )

    def artefatos(self, pasta: Path, subpasta: str | None = None) -> None:
        if self.ativo:
            self.mlflow.log_artifacts(str(pasta), artifact_path=subpasta)

    def tag(self, chave: str, valor: Any) -> None:
        if self.ativo:
            self.mlflow.set_tag(chave, str(valor))

    def encerrar(self, status: str = "FINISHED") -> None:
        if self.ativo and self.mlflow.active_run() is not None:
            self.mlflow.end_run(status=status)


def curvas_roc_pr(mamas: pd.DataFrame, destino: Path, titulo: str) -> None:
    """ROC e precisão-revocação por mama, num PNG para o MLflow."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    fpr, tpr, _ = roc_curve(mamas.cancer, mamas.prob)
    precisao, revocacao, _ = precision_recall_curve(mamas.cancer, mamas.prob)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.5))
    a.plot(fpr, tpr)
    a.plot([0, 1], [0, 1], "--", color="gray")
    a.axvline(0.1, ls=":", color="gray")
    a.set(xlabel="1 - especificidade", ylabel="sensibilidade", title="ROC por mama")
    b.plot(revocacao, precisao)
    b.axhline(mamas.cancer.mean(), ls="--", color="gray")
    b.set(xlabel="revocação", ylabel="precisão", title="Precisão-revocação por mama")
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(destino, dpi=100)
    plt.close(fig)


def matriz_de_confusao(
    mamas: pd.DataFrame, limiar: float, destino: Path, titulo: str, criterio: str = ""
) -> None:
    """Matriz de confusão por mama no limiar escolhido, com contagens e % de cada classe real."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    real = mamas.cancer.to_numpy().astype(int)
    previsto = (mamas.prob.to_numpy() >= limiar).astype(int)
    contagens = np.array([[np.sum((real == r) & (previsto == p)) for p in (0, 1)] for r in (0, 1)])
    por_linha = contagens / np.maximum(contagens.sum(axis=1, keepdims=True), 1)
    fig, eixo = plt.subplots(figsize=(5.2, 4.6))
    eixo.imshow(por_linha, cmap="Blues", vmin=0, vmax=1)
    for r in (0, 1):
        for p in (0, 1):
            eixo.text(
                p, r, f"{contagens[r, p]}\n{por_linha[r, p]:.1%}", ha="center", va="center",
                color="white" if por_linha[r, p] > 0.5 else "black", fontsize=12,
            )  # fmt: skip
    rotulos = ["sem câncer", "câncer"]
    eixo.set(
        xticks=[0, 1], yticks=[0, 1], xticklabels=rotulos, yticklabels=rotulos,
        xlabel="previsto", ylabel="real",
        title=f"Matriz de confusão por mama\nlimiar {limiar:.3f}" + (f" ({criterio})" if criterio else ""),
    )  # fmt: skip
    fig.suptitle(titulo, fontsize=9)
    fig.tight_layout()
    fig.savefig(destino, dpi=100)
    plt.close(fig)


def erro_de_calibracao(mamas: pd.DataFrame, faixas: int = 10) -> float:
    """ECE com faixas de mesma quantidade de mamas (a base é muito desbalanceada)."""
    import numpy as np

    prob, real = mamas.prob.to_numpy(), mamas.cancer.to_numpy()
    grupos = np.array_split(np.argsort(prob), faixas)
    return float(sum(len(g) * abs(prob[g].mean() - real[g].mean()) for g in grupos) / len(prob))


def curva_de_calibracao(mamas: pd.DataFrame, destino: Path, titulo: str, faixas: int = 10) -> None:
    """Probabilidade prevista x frequência real de câncer, por faixas de mesma quantidade."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve

    real, prevista = calibration_curve(mamas.cancer, mamas.prob, n_bins=faixas, strategy="quantile")
    limite = max(prevista.max(), real.max()) * 1.05
    fig, eixo = plt.subplots(figsize=(5.2, 4.6))
    eixo.plot([0, limite], [0, limite], "--", color="gray", label="calibração perfeita")
    eixo.plot(prevista, real, "o-", label="modelo")
    eixo.set(
        xlim=(0, limite), ylim=(0, limite),
        xlabel="probabilidade prevista (média da faixa)", ylabel="frequência real de câncer",
        title=f"Calibração por mama ({faixas} faixas de mesma quantidade)\n"
        f"ECE {erro_de_calibracao(mamas, faixas):.4f}",
    )  # fmt: skip
    eixo.legend(loc="upper left")
    fig.suptitle(titulo, fontsize=9)
    fig.tight_layout()
    fig.savefig(destino, dpi=100)
    plt.close(fig)


def histograma_de_scores(mamas: pd.DataFrame, limiar: float, destino: Path, titulo: str) -> None:
    """Distribuição das probabilidades de mamas com e sem câncer (cada uma normalizada)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    faixas = np.linspace(0, 1, 41)
    fig, eixo = plt.subplots(figsize=(6.4, 4.2))
    for valor, nome, cor in ((0, "sem câncer", "tab:blue"), (1, "câncer", "tab:red")):
        prob = mamas.prob[mamas.cancer == valor]
        eixo.hist(
            prob, bins=faixas, weights=np.full(len(prob), 1 / max(len(prob), 1)),
            histtype="stepfilled", alpha=0.35, color=cor, edgecolor=cor, label=f"{nome} (n={len(prob)})",
        )  # fmt: skip
    eixo.axvline(limiar, ls="--", color="black", label=f"limiar {limiar:.3f}")
    eixo.set(
        xlabel="probabilidade prevista", ylabel="fração das mamas da classe",
        title="Distribuição dos scores por mama",
    )  # fmt: skip
    eixo.legend()
    fig.suptitle(titulo, fontsize=9)
    fig.tight_layout()
    fig.savefig(destino, dpi=100)
    plt.close(fig)


def graficos_da_validacao(
    mamas: pd.DataFrame, limiar: float | None, pasta: Path, titulo: str, criterio: str = ""
) -> None:
    """Todos os PNGs da melhor validação na pasta do run (sobem com os artefatos)."""
    if not 0 < mamas.cancer.sum() < len(mamas):
        return
    curvas_roc_pr(mamas, pasta / "curvas_roc_pr.png", titulo)
    curva_de_calibracao(mamas, pasta / "calibracao.png", titulo)
    if limiar is not None:
        matriz_de_confusao(mamas, limiar, pasta / "matriz_confusao.png", titulo, criterio)
        histograma_de_scores(mamas, limiar, pasta / "histograma_scores.png", titulo)
