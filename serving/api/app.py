"""API HTTP do serving. Rode a partir da raiz do repositório:

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m uvicorn serving.api.app:app --port 8000

Com o frontend compilado (serving/frontend/dist), a mesma porta serve a interface.
Os arquivos DICOM chegam um por requisição, no corpo cru (sem multipart).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .analise import VERSAO_SERVING, ErroExame, Servico
from .armazenamento import Armazenamento
from .config import SERVING_DIR, ConfigServing
from .config import carregar as carregar_config
from .modelo import ModeloTorch, Preditor, RunServido, carregar_run, sha256_arquivo

FRONT_DIST = SERVING_DIR / "frontend" / "dist"


# No nível do módulo: com ``from __future__ import annotations``, o FastAPI não
# resolve anotações de classes locais e trataria o corpo como query.
class Correcao(BaseModel):
    lateralidade: Literal["L", "R"] | None = None
    projecao: str | None = Field(default=None, max_length=16)


class Revisao(BaseModel):
    mama: Literal["L", "R"]
    decisao: Literal["confirmada", "rejeitada", "inconclusiva"]
    comentario: str = Field(default="", max_length=2000)
    revisor: str = Field(min_length=1, max_length=120)


def info_do_modelo(
    cfg: ConfigServing, run: RunServido, sha256: str, epoca: Any, mapa_de_calor: bool = False
) -> dict[str, Any]:
    return {
        "run": run.nome,
        "timm_nome": run.timm_nome,
        "representacao": run.entrada.representacao,
        "entrada": [run.entrada.altura, run.entrada.largura],
        "checkpoint_sha256": sha256,
        "checkpoint_epoca": epoca,
        "commit_treino": run.commit,
        "versao_serving": VERSAO_SERVING,
        "limiares": {"sens90": run.limiares.sens90, "selecao": run.limiares.selecao},
        "metrica_selecao": run.metrica_selecao,
        "calibracao": run.calibracao.publico() if run.calibracao else None,
        "calibrado": run.calibracao is not None,
        "mapa_de_calor": mapa_de_calor,
        "mapa_metodo": "Grad-CAM, último estágio do modelo" if mapa_de_calor else None,
        "tta_flip_vertical": cfg.tta_flip_vertical,
        "dispositivo": cfg.dispositivo,
        "desempenho": run.resumo,
        "dominio_validado": (
            "Mamografia digital 2D de rastreamento (RSNA, 2 instituições), projeções CC e MLO."
        ),
    }


def criar_app(
    cfg: ConfigServing | None = None,
    preditor: Preditor | None = None,
    sha256_checkpoint: str | None = None,
) -> FastAPI:
    """``preditor`` e ``sha256_checkpoint`` permitem testar sem carregar o checkpoint."""
    estado: dict[str, Servico] = {}

    @asynccontextmanager
    async def ciclo(app: FastAPI):
        config = cfg or carregar_config()
        run = carregar_run(config)
        modelo = preditor
        epoca = None
        if modelo is None:
            modelo = ModeloTorch(run, config)
            epoca = modelo.epoca
        sha = sha256_checkpoint or sha256_arquivo(run.checkpoint)
        estado["servico"] = Servico(
            config,
            run,
            modelo,
            Armazenamento(config.dados_dir),
            info_do_modelo(
                config, run, sha, epoca, mapa_de_calor=callable(getattr(modelo, "mapa", None))
            ),
        )
        yield
        estado.clear()

    app = FastAPI(title="Serving RSNA", version=VERSAO_SERVING, lifespan=ciclo)
    config_cors = cfg or carregar_config()
    if config_cors.origens_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(config_cors.origens_cors),
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def servico() -> Servico:
        if "servico" not in estado:
            raise HTTPException(503, "Modelo ainda carregando.")
        return estado["servico"]

    @app.exception_handler(ErroExame)
    async def _erro_exame(_: Request, erro: ErroExame) -> JSONResponse:
        return JSONResponse({"detail": str(erro)}, status_code=erro.status)

    @app.get("/api/saude")
    def saude() -> dict[str, Any]:
        pronto = "servico" in estado
        return {
            "pronto": pronto,
            "modelo": estado["servico"].info_modelo["run"] if pronto else None,
            "dispositivo": estado["servico"].cfg.dispositivo if pronto else None,
            "mapa_de_calor": estado["servico"].mapa_disponivel if pronto else False,
        }

    @app.get("/api/modelo")
    def modelo() -> dict[str, Any]:
        return servico().info_modelo

    @app.post("/api/exames", status_code=201)
    def criar_exame() -> dict[str, Any]:
        return servico().criar_exame()

    @app.get("/api/exames/{exame_id}")
    def ver_exame(exame_id: str) -> dict[str, Any]:
        from .analise import resumo_exame

        return resumo_exame(servico().exame(exame_id))

    @app.post("/api/exames/{exame_id}/arquivos")
    async def enviar_arquivo(exame_id: str, nome: str, request: Request) -> dict[str, Any]:
        s = servico()
        limite = s.cfg.max_arquivo_mb * 1024 * 1024
        declarado = int(request.headers.get("content-length") or 0)
        if declarado > limite:
            raise HTTPException(413, f"Arquivo maior que {s.cfg.max_arquivo_mb} MB.")
        partes, recebido = [], 0
        async for parte in request.stream():
            recebido += len(parte)
            if recebido > limite:
                raise HTTPException(413, f"Arquivo maior que {s.cfg.max_arquivo_mb} MB.")
            partes.append(parte)
        return s.adicionar_arquivo(exame_id, Path(nome).name, b"".join(partes))

    @app.patch("/api/exames/{exame_id}/arquivos/{vista_id}")
    def corrigir(exame_id: str, vista_id: str, correcao: Correcao) -> dict[str, Any]:
        return servico().corrigir_vista(
            exame_id, vista_id, correcao.lateralidade, correcao.projecao
        )

    @app.delete("/api/exames/{exame_id}/arquivos/{vista_id}")
    def remover(exame_id: str, vista_id: str) -> dict[str, Any]:
        return servico().remover_arquivo(exame_id, vista_id)

    @app.post("/api/exames/{exame_id}/analisar")
    def analisar(exame_id: str) -> dict[str, Any]:
        return servico().analisar(exame_id)

    @app.get("/api/analises")
    def listar() -> list[dict[str, Any]]:
        return servico().armazenamento.listar()

    @app.get("/api/analises/{analise_id}")
    def ver_analise(analise_id: str) -> dict[str, Any]:
        return servico().analise(analise_id)

    @app.get("/api/analises/{analise_id}/imagens/{vista_id}")
    def imagem(analise_id: str, vista_id: str) -> Response:
        return Response(
            servico().imagem(analise_id, vista_id),
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.get("/api/analises/{analise_id}/imagens/{vista_id}/mapa")
    def mapa(analise_id: str, vista_id: str) -> Response:
        return Response(
            servico().mapa(analise_id, vista_id),
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.post("/api/analises/{analise_id}/revisoes")
    def revisar(analise_id: str, revisao: Revisao) -> dict[str, Any]:
        return servico().registrar_revisao(
            analise_id, revisao.mama, revisao.decisao, revisao.comentario, revisao.revisor
        )

    if FRONT_DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=FRONT_DIST / "assets"), name="assets")

        @app.get("/{caminho:path}", include_in_schema=False)
        def front(caminho: str) -> FileResponse:
            if caminho.startswith("api/"):
                raise HTTPException(404)
            arquivo = (FRONT_DIST / caminho).resolve()
            if caminho and arquivo.is_file() and FRONT_DIST.resolve() in arquivo.parents:
                return FileResponse(arquivo)
            return FileResponse(FRONT_DIST / "index.html")

    return app


app = criar_app()
