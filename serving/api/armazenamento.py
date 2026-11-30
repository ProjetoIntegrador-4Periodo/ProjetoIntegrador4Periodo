"""Análises em JSON (uma por arquivo) e trilha de auditoria em JSONL.

Nenhum pixel nem identificador de paciente é gravado (RNF-10). Cada análise
guarda o modelo, os parâmetros, o hash de cada arquivo de entrada, o resultado e
as revisões (RF-24, RF-25, RNF-11).
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ID_VALIDO = re.compile(r"^[0-9a-f]{12}$")


class Armazenamento:
    def __init__(self, raiz: Path) -> None:
        self.raiz = Path(raiz)
        self.analises_dir = self.raiz / "analises"
        self.analises_dir.mkdir(parents=True, exist_ok=True)
        self.auditoria = self.raiz / "auditoria.jsonl"
        self._trava = threading.Lock()

    def _arquivo(self, analise_id: str) -> Path:
        if not ID_VALIDO.match(analise_id):
            raise KeyError(analise_id)
        return self.analises_dir / f"{analise_id}.json"

    def salvar_analise(self, analise: dict[str, Any]) -> None:
        destino = self._arquivo(analise["id"])
        temporario = destino.with_suffix(".tmp")
        dados = dict(analise)
        dados["vistas"] = [
            {k: v for k, v in vista.items() if k != "imagem_disponivel"}
            for vista in analise["vistas"]
        ]
        with self._trava:
            temporario.write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(temporario, destino)

    def ler_analise(self, analise_id: str) -> dict[str, Any] | None:
        try:
            arquivo = self._arquivo(analise_id)
        except KeyError:
            return None
        if not arquivo.is_file():
            return None
        return json.loads(arquivo.read_text(encoding="utf-8"))

    def listar(self) -> list[dict[str, Any]]:
        resumos = []
        for arquivo in self.analises_dir.glob("*.json"):
            analise = json.loads(arquivo.read_text(encoding="utf-8"))
            ultima = {}
            for revisao in analise.get("revisoes", []):
                ultima[revisao["mama"]] = revisao["decisao"]
            pendentes = [
                m
                for m, r in analise["mamas"].items()
                if r["estado"] != "sem_imagens" and m not in ultima
            ]
            resumos.append(
                {
                    "id": analise["id"],
                    "criado_em": analise["criado_em"],
                    "estado_geral": analise["geral"]["estado"],
                    "mamas": {m: r["estado"] for m, r in analise["mamas"].items()},
                    "decisoes": ultima,
                    "revisao": "pendente" if pendentes else "concluida",
                    "modelo": analise["modelo"]["run"],
                    "imagens": sum(1 for v in analise["vistas"] if v.get("analisada")),
                }
            )
        return sorted(resumos, key=lambda r: r["criado_em"], reverse=True)

    def auditar(self, acao: str, **detalhes: Any) -> None:
        registro = {"quando": datetime.now(UTC).isoformat(timespec="seconds"), "acao": acao}
        registro.update(detalhes)
        with self._trava, open(self.auditoria, "a", encoding="utf-8") as arquivo:
            arquivo.write(json.dumps(registro, ensure_ascii=False) + "\n")
