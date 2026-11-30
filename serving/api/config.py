"""Config do serving (serving/config.yaml), com sobrescrita por variável de ambiente.

Ordem: ``SERVING_CONFIG`` (arquivo) > serving/config.local.yaml > serving/config.yaml.
Depois, ``SERVING_RUN_DIR``, ``SERVING_CHECKPOINT``, ``SERVING_DISPOSITIVO`` e
``SERVING_DADOS_DIR`` sobrescrevem campos soltos.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from src.utils.paths import PROJECT_ROOT

SERVING_DIR = PROJECT_ROOT / "serving"


@dataclass(frozen=True)
class ConfigServing:
    run_dir: Path
    checkpoint: Path | None = None
    pipeline_config: Path = PROJECT_ROOT / "configs" / "pipeline_rsna.yaml"
    dispositivo: str = "cpu"
    threads_cpu: int = 8
    tta_flip_vertical: bool = True
    # Recalibração das probabilidades, ajustada no predicoes_val_mama.csv do run: platt,
    # temperatura, isotonica ou None. Só muda a probabilidade exibida, nunca as faixas.
    calibracao: str | None = "platt"
    dados_dir: Path = SERVING_DIR / "dados"
    max_arquivo_mb: int = 120
    origens_cors: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.calibracao not in (None, "platt", "temperatura", "isotonica"):
            raise ValueError(
                f"calibracao {self.calibracao!r}; opções: platt, temperatura, isotonica ou null"
            )
        if self.dispositivo not in ("cpu", "cuda"):
            raise ValueError(f"dispositivo {self.dispositivo!r}; opções: cpu, cuda")


def _caminho(valor: str | Path | None) -> Path | None:
    if valor is None:
        return None
    caminho = Path(valor).expanduser()
    return caminho if caminho.is_absolute() else PROJECT_ROOT / caminho


def carregar(arquivo: Path | None = None) -> ConfigServing:
    if arquivo is None:
        if os.getenv("SERVING_CONFIG"):
            arquivo = Path(os.environ["SERVING_CONFIG"])
        elif (SERVING_DIR / "config.local.yaml").is_file():
            arquivo = SERVING_DIR / "config.local.yaml"
        else:
            arquivo = SERVING_DIR / "config.yaml"
    dados = yaml.safe_load(Path(arquivo).read_text(encoding="utf-8")) or {}

    ambiente = {
        "run_dir": "SERVING_RUN_DIR",
        "checkpoint": "SERVING_CHECKPOINT",
        "dispositivo": "SERVING_DISPOSITIVO",
        "dados_dir": "SERVING_DADOS_DIR",
    }
    for campo, variavel in ambiente.items():
        if os.getenv(variavel):
            dados[campo] = os.environ[variavel]

    conhecidos = {f.name for f in fields(ConfigServing)}
    desconhecidos = set(dados) - conhecidos
    if desconhecidos:
        raise ValueError(f"Campos desconhecidos em {arquivo}: {sorted(desconhecidos)}")
    if "run_dir" not in dados:
        raise ValueError(f"{arquivo} precisa de run_dir")

    for campo in ("run_dir", "checkpoint", "pipeline_config", "dados_dir"):
        if campo in dados:
            dados[campo] = _caminho(dados[campo])
    if "origens_cors" in dados:
        dados["origens_cors"] = tuple(dados["origens_cors"] or ())
    return ConfigServing(**dados)
