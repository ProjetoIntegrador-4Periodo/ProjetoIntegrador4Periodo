"""Calibração das probabilidades por mama: erro de calibração e recalibração na validação.

O treino usa amostragem 1:10, bem mais balanceada que a base real (cerca de 2%
de mamas com câncer), então o modelo superestima o risco. Os recalibradores
abaixo são ajustados só na validação e aplicados no teste:

- ``temperatura``: p = sigmoid(logit / T), o temperature scaling de Guo et al. (2017);
- ``platt``: p = sigmoid(a * logit + b), que também corrige o deslocamento da
  prevalência (o viés ``b``), o que a temperatura sozinha não consegue;
- ``isotonica``: regressão isotônica, sem forma fixa.

Os dois primeiros são monótonos estritos: não mudam a ordem dos scores, então
ROC AUC e PR AUC ficam iguais. A isotônica é monótona, mas não estrita: pode
empatar scores e mexer levemente nas áreas.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def logit(prob: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(prob, np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoide(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


def ece(
    rotulo: np.ndarray, prob: np.ndarray, faixas: int = 10, estrategia: str = "quantidade"
) -> float:
    """Expected Calibration Error.

    ``quantidade``: faixas com o mesmo número de mamas (estável com 2% de positivas);
    ``largura``: faixas de mesma largura em [0, 1] (a definição de Guo et al.).
    """
    rotulo = np.asarray(rotulo, np.float64)
    prob = np.asarray(prob, np.float64)
    if estrategia == "quantidade":
        grupos = np.array_split(np.argsort(prob, kind="stable"), faixas)
    elif estrategia == "largura":
        indice = np.minimum((prob * faixas).astype(int), faixas - 1)
        grupos = [np.flatnonzero(indice == f) for f in range(faixas)]
    else:
        raise ValueError(f"estratégia desconhecida: {estrategia}")
    total = sum(len(g) * abs(prob[g].mean() - rotulo[g].mean()) for g in grupos if len(g))
    return float(total / len(prob))


def brier(rotulo: np.ndarray, prob: np.ndarray) -> float:
    return float(np.mean((np.asarray(prob, np.float64) - np.asarray(rotulo, np.float64)) ** 2))


def nll(rotulo: np.ndarray, prob: np.ndarray) -> float:
    p = np.clip(np.asarray(prob, np.float64), EPS, 1 - EPS)
    y = np.asarray(rotulo, np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass
class Recalibrador:
    metodo: str
    parametros: dict
    _isotonica: IsotonicRegression | None = None

    def aplicar(self, prob: np.ndarray) -> np.ndarray:
        if self.metodo == "nenhum":
            return np.asarray(prob, np.float64)
        if self.metodo == "temperatura":
            return sigmoide(logit(prob) / self.parametros["T"])
        if self.metodo == "platt":
            return sigmoide(self.parametros["a"] * logit(prob) + self.parametros["b"])
        if self.metodo == "isotonica":
            return self._isotonica.predict(np.asarray(prob, np.float64))
        raise ValueError(self.metodo)


def ajustar(metodo: str, rotulo: np.ndarray, prob: np.ndarray) -> Recalibrador:
    """Ajusta o recalibrador nas mamas da validação."""
    rotulo = np.asarray(rotulo, np.float64)
    if metodo == "nenhum":
        return Recalibrador("nenhum", {})
    if metodo == "temperatura":
        z = logit(prob)
        resultado = minimize_scalar(
            lambda log_t: nll(rotulo, sigmoide(z / np.exp(log_t))),
            bounds=(np.log(0.05), np.log(50.0)),
            method="bounded",
        )
        return Recalibrador("temperatura", {"T": float(np.exp(resultado.x))})
    if metodo == "platt":
        regressao = LogisticRegression(C=1e6, max_iter=1000)
        regressao.fit(logit(prob)[:, None], rotulo)
        return Recalibrador(
            "platt", {"a": float(regressao.coef_[0, 0]), "b": float(regressao.intercept_[0])}
        )
    if metodo == "isotonica":
        isotonica = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        isotonica.fit(np.asarray(prob, np.float64), rotulo)
        return Recalibrador("isotonica", {}, isotonica)
    raise ValueError(f"método desconhecido: {metodo}")


def resumo(rotulo: np.ndarray, prob: np.ndarray, faixas: int = 10) -> dict[str, float]:
    return {
        "ece_quantidade": ece(rotulo, prob, faixas, "quantidade"),
        "ece_largura": ece(rotulo, prob, faixas, "largura"),
        "brier": brier(rotulo, prob),
        "nll": nll(rotulo, prob),
        "prob_media": float(np.mean(prob)),
        "prevalencia": float(np.mean(rotulo)),
    }
