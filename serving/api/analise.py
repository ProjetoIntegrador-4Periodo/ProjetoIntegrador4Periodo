"""Exame -> análise: Etapa 1, Etapa 2, modelo e o resultado por mama.

Regras do resultado (docs/requisitos.md):

- o escore oficial de cada imagem é a sigmoide do logit sem flip, o mesmo dos
  limiares da validação; a mama recebe o máximo entre as suas imagens (RF-10, RD-06);
- a faixa da mama vem dos dois pontos de operação da validação: abaixo do
  limiar de sensibilidade 90%, entre ele e o de seleção (F2), e acima;
- a passada com flip vertical só mede estabilidade: se o escore alternativo cai
  em outra faixa, a incerteza é alta (RF-11);
- imagem fora do domínio torna a mama inconclusiva em vez de forçar um resultado
  (RF-14, RNF-26); nada aqui é laudo (RF-18, RNF-02);
- a probabilidade calibrada (se houver) só é exibida: a faixa usa o escore bruto;
- o mapa de calor (RF-12) é gerado sob demanda, com a imagem guardada em memória.
"""

from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import cv2
import numpy as np

from src.data.rsna_entrada import preparar_entrada
from src.data.rsna_imagem import processar

from . import explicabilidade
from .armazenamento import Armazenamento
from .config import ConfigServing
from .dicom import Aviso, Vista, inspecionar, ler_dataset, revisar_lateralidade_e_projecao
from .modelo import Preditor, RunServido

VERSAO_SERVING = "0.1.0"
MAMAS = ("R", "L")
VISTAS_ESPERADAS = [(m, p) for m in MAMAS for p in ("CC", "MLO")]
ORDEM_FAIXAS = {"baixa": 0, "revisar": 1, "inconclusiva": 2, "suspeita": 3}
Faixa = Literal["baixa", "revisar", "suspeita"]
Decisao = Literal["confirmada", "rejeitada", "inconclusiva"]


class ErroExame(Exception):
    """Erro de uso (exame inexistente, nada a analisar etc.): vira HTTP 4xx."""

    def __init__(self, mensagem: str, status: int = 400) -> None:
        super().__init__(mensagem)
        self.status = status


def agora() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class Exame:
    id: str
    criado_em: str
    vistas: dict[str, Vista] = field(default_factory=dict)
    conteudos: dict[str, bytes] = field(default_factory=dict)
    analise_id: str | None = None


def faixa_do_escore(escore: float, sens90: float, selecao: float) -> Faixa:
    if escore >= selecao:
        return "suspeita"
    if escore >= sens90:
        return "revisar"
    return "baixa"


def conferir_exame(exame: Exame) -> list[Aviso]:
    """Duplicatas, pacientes diferentes e vistas ausentes (RF-06, RF-07, RD-08)."""
    problemas: list[Aviso] = []
    vistos: dict[str, str] = {}
    for vista in exame.vistas.values():
        vista.bloqueios = [b for b in vista.bloqueios if b.codigo != "duplicada"]
        chave = vista.sop_instance_uid or vista.sha256
        if chave in vistos:
            vista.bloqueios.append(
                Aviso("duplicada", f"Mesma imagem que {vistos[chave]}; enviada uma vez só.")
            )
        else:
            vistos[chave] = vista.arquivo

    pacientes = {v.paciente_hash for v in exame.vistas.values() if v.paciente_hash}
    if len(pacientes) > 1:
        problemas.append(
            Aviso(
                "pacientes_diferentes",
                "Os arquivos são de pacientes diferentes. Envie as imagens de um exame só.",
            )
        )

    analisaveis = [v for v in exame.vistas.values() if v.analisavel]
    presentes = {(v.lateralidade, v.projecao) for v in analisaveis}
    ausentes = [f"{m}-{p}" for m, p in VISTAS_ESPERADAS if (m, p) not in presentes]
    if exame.vistas and ausentes:
        problemas.append(
            Aviso(
                "vistas_ausentes",
                "Vistas ausentes ou sem condição de análise: " + ", ".join(ausentes) + ".",
                "info" if len(ausentes) < 4 else "atencao",
            )
        )
    return problemas


def resumo_exame(exame: Exame) -> dict[str, Any]:
    problemas = conferir_exame(exame)
    analisaveis = [v for v in exame.vistas.values() if v.analisavel]
    impeditivo = any(p.codigo == "pacientes_diferentes" for p in problemas)
    return {
        "id": exame.id,
        "criado_em": exame.criado_em,
        "analise_id": exame.analise_id,
        "vistas": [v.publico() for v in exame.vistas.values()],
        "problemas": [p.__dict__ for p in problemas],
        "pode_analisar": bool(analisaveis) and not impeditivo and exame.analise_id is None,
        "vistas_esperadas": [
            {
                "mama": m,
                "projecao": p,
                "quantidade": sum(1 for v in analisaveis if (v.lateralidade, v.projecao) == (m, p)),
            }
            for m, p in VISTAS_ESPERADAS
        ],
    }


def avisos_da_etapa1(meta: dict[str, Any], parametros: Any) -> list[Aviso]:
    avisos = []
    if meta["suspeita"]:
        avisos.append(
            Aviso(
                "recorte_atipico",
                f"Recorte da mama atípico: a silhueta cobre {meta['cobertura_mascara']:.0%} do "
                f"recorte (validado entre {parametros.cobertura_min:.0%} e "
                f"{parametros.cobertura_max:.0%}). Pode ser imagem incompleta ou com artefato.",
                "fora_do_dominio",
            )
        )
    if meta["diverge_tag"]:
        avisos.append(
            Aviso(
                "lateralidade_diverge",
                "A parede torácica está do lado oposto ao esperado para a lateralidade "
                "informada. Confira se a mama está correta.",
                "atencao",
            )
        )
    if meta["spacing_estimado"]:
        avisos.append(
            Aviso(
                "spacing_estimado",
                "O DICOM não informa o tamanho do pixel; usado o valor padrão do treino.",
                "info",
            )
        )
    if "corrige_fundo" in meta["caminho_radiometrico"]:
        avisos.append(
            Aviso(
                "fundo_corrigido",
                "As tags de polaridade indicavam fundo claro; a imagem foi invertida pela medida.",
                "info",
            )
        )
    return avisos


def png(imagem: np.ndarray) -> bytes:
    ok, dados = cv2.imencode(".png", imagem, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("Falha ao codificar PNG")
    return dados.tobytes()


class Servico:
    """Estado do serving: exames em montagem (memória), análises (disco) e imagens (memória)."""

    def __init__(
        self,
        cfg: ConfigServing,
        run: RunServido,
        preditor: Preditor,
        armazenamento: Armazenamento,
        info_modelo: dict[str, Any],
        imagens_em_memoria: int = 30,
    ) -> None:
        self.cfg = cfg
        self.run = run
        self.preditor = preditor
        self.armazenamento = armazenamento
        self.info_modelo = info_modelo
        self.exames: dict[str, Exame] = {}
        # analise_id -> vista_id -> PNGs da anatomia e da máscara da Etapa 1, spacing e,
        # depois de pedido, o PNG do mapa de calor. Só as análises mais recentes, em memória.
        self.imagens: OrderedDict[str, dict[str, dict[str, Any]]] = OrderedDict()
        self.imagens_em_memoria = imagens_em_memoria

    # -- exame ---------------------------------------------------------------

    def criar_exame(self) -> dict[str, Any]:
        exame = Exame(id=uuid.uuid4().hex[:12], criado_em=agora())
        self.exames[exame.id] = exame
        self.armazenamento.auditar("exame_criado", exame_id=exame.id)
        return resumo_exame(exame)

    def exame(self, exame_id: str) -> Exame:
        if exame_id not in self.exames:
            raise ErroExame("Exame não encontrado ou já descartado.", 404)
        return self.exames[exame_id]

    def adicionar_arquivo(self, exame_id: str, nome: str, conteudo: bytes) -> dict[str, Any]:
        exame = self.exame(exame_id)
        if exame.analise_id:
            raise ErroExame("Este exame já foi analisado; abra uma nova análise.", 409)
        limite = self.cfg.max_arquivo_mb * 1024 * 1024
        if len(conteudo) > limite:
            raise ErroExame(f"Arquivo maior que {self.cfg.max_arquivo_mb} MB.", 413)
        if not conteudo:
            raise ErroExame("Arquivo vazio.")
        vista = inspecionar(uuid.uuid4().hex[:8], nome[:200], conteudo)
        exame.vistas[vista.id] = vista
        if vista.analisavel or vista.bloqueios[0].codigo != "nao_dicom":
            exame.conteudos[vista.id] = conteudo
        self.armazenamento.auditar(
            "arquivo_recebido",
            exame_id=exame.id,
            vista_id=vista.id,
            analisavel=vista.analisavel,
        )
        return resumo_exame(exame)

    def remover_arquivo(self, exame_id: str, vista_id: str) -> dict[str, Any]:
        exame = self.exame(exame_id)
        if vista_id not in exame.vistas:
            raise ErroExame("Arquivo não encontrado neste exame.", 404)
        del exame.vistas[vista_id]
        exame.conteudos.pop(vista_id, None)
        return resumo_exame(exame)

    def corrigir_vista(
        self, exame_id: str, vista_id: str, lateralidade: str | None, projecao: str | None
    ) -> dict[str, Any]:
        exame = self.exame(exame_id)
        if vista_id not in exame.vistas:
            raise ErroExame("Arquivo não encontrado neste exame.", 404)
        vista = exame.vistas[vista_id]
        if lateralidade is not None:
            if lateralidade not in ("L", "R"):
                raise ErroExame("Lateralidade deve ser L ou R.")
            if lateralidade != vista.lateralidade:
                vista.lateralidade, vista.origem_lateralidade = lateralidade, "usuario"
        if projecao is not None:
            projecao = projecao.strip().upper()
            if projecao != vista.projecao:
                vista.projecao, vista.origem_projecao = projecao, "usuario"
        revisar_lateralidade_e_projecao(vista)
        self.armazenamento.auditar("vista_corrigida", exame_id=exame.id, vista_id=vista.id)
        return resumo_exame(exame)

    # -- análise -------------------------------------------------------------

    def analisar(self, exame_id: str) -> dict[str, Any]:
        exame = self.exame(exame_id)
        resumo = resumo_exame(exame)
        if exame.analise_id:
            raise ErroExame("Este exame já foi analisado.", 409)
        if not resumo["pode_analisar"]:
            motivo = next(
                (
                    p["mensagem"]
                    for p in resumo["problemas"]
                    if p["codigo"] == "pacientes_diferentes"
                ),
                "Nenhuma imagem em condição de análise.",
            )
            raise ErroExame(motivo, 422)

        inicio = time.perf_counter()
        analise_id = uuid.uuid4().hex[:12]
        entradas, processadas, pngs = [], [], {}
        resultado_vistas: dict[str, dict[str, Any]] = {}

        for vista in exame.vistas.values():
            registro = vista.publico()
            registro.update(analisada=False, escore=None, escore_alternativo=None, etapa1=None)
            resultado_vistas[vista.id] = registro
            if not vista.analisavel:
                continue
            try:
                ds = ler_dataset(exame.conteudos[vista.id])
                anatomia, mascara, meta = processar(
                    ds, vista.lateralidade, self.run.parametros_etapa1
                )
                tensor = preparar_entrada(
                    anatomia, mascara, meta["spacing_resultante_mm"], self.run.entrada
                )
            except Exception as erro:  # decodificação, fundo claro, imagem vazia
                registro["bloqueios"].append(
                    Aviso(
                        "falha_processamento",
                        f"Não foi possível processar a imagem ({type(erro).__name__}: {erro}).",
                    ).__dict__
                )
                registro["analisavel"] = False
                continue
            registro["etapa1"] = {
                k: meta[k]
                for k in (
                    "espelhada",
                    "cobertura_mascara",
                    "spacing_resultante_mm",
                    "spacing_estimado",
                    "caminho_radiometrico",
                    "altura_saida",
                    "largura_saida",
                )
            }
            registro["avisos"] += [
                a.__dict__ for a in avisos_da_etapa1(meta, self.run.parametros_etapa1)
            ]
            entradas.append(tensor)
            processadas.append(vista.id)
            pngs[vista.id] = {
                "anatomia": png(anatomia),
                "mascara": png(((mascara > 0) * 255).astype(np.uint8)),
                "spacing": float(meta["spacing_resultante_mm"]),
            }

        if entradas:
            probabilidades = np.asarray(self.preditor.prever(np.stack(entradas)), dtype=np.float64)
            for vista_id, linha in zip(processadas, probabilidades, strict=True):
                resultado_vistas[vista_id].update(
                    analisada=True,
                    escore=round(float(linha[0]), 6),
                    escore_alternativo=round(float(linha[1]), 6) if len(linha) > 1 else None,
                )

        mamas = {m: self._resultado_mama(m, resultado_vistas, exame) for m in MAMAS}
        problemas = [p.__dict__ for p in conferir_exame(exame)]
        analise = {
            "id": analise_id,
            "exame_id": exame.id,
            "criado_em": agora(),
            "duracao_s": round(time.perf_counter() - inicio, 2),
            "natureza": "sugestao_de_apoio",
            "modelo": self.info_modelo,
            "vistas": list(resultado_vistas.values()),
            "mamas": mamas,
            "geral": self._resultado_geral(mamas),
            "problemas": problemas,
            "revisoes": [],
        }
        self.armazenamento.salvar_analise(analise)
        self._guardar_imagens(analise_id, pngs)
        exame.analise_id = analise_id
        exame.conteudos.clear()
        self.armazenamento.auditar(
            "analise_executada",
            exame_id=exame.id,
            analise_id=analise_id,
            modelo=self.info_modelo["run"],
            imagens_analisadas=len(processadas),
            estados={m: r["estado"] for m, r in mamas.items()},
            duracao_s=analise["duracao_s"],
        )
        return self.com_imagens(analise)

    def _resultado_mama(
        self, mama: str, vistas: dict[str, dict[str, Any]], exame: Exame
    ) -> dict[str, Any]:
        limiares = self.run.limiares
        enviadas = [v for v in vistas.values() if v["lateralidade"] == mama]
        analisadas = [v for v in enviadas if v["analisada"]]
        base: dict[str, Any] = {
            "mama": mama,
            "vistas": [v["id"] for v in enviadas],
            "escore": None,
            "probabilidade": None,
            "intervalo": None,
            "faixa": None,
            "percentil_validacao": None,
            "incerteza": None,
            "vista_determinante": None,
            "avisos": [],
        }
        if not enviadas:
            return {**base, "estado": "sem_imagens"}
        if not analisadas:
            base["avisos"].append(
                Aviso(
                    "nenhuma_analisavel", "Nenhuma imagem desta mama pôde ser analisada."
                ).__dict__
            )
            return {**base, "estado": "inconclusiva"}

        determinante = max(analisadas, key=lambda v: v["escore"])
        escore = determinante["escore"]
        alternativos = [
            v["escore_alternativo"] for v in analisadas if v["escore_alternativo"] is not None
        ]
        faixa = faixa_do_escore(escore, limiares.sens90, limiares.selecao)
        intervalo = None
        incerteza = None
        if len(alternativos) == len(analisadas):
            alternativo = max(alternativos)
            intervalo = [round(min(escore, alternativo), 6), round(max(escore, alternativo), 6)]
            faixas = {faixa_do_escore(x, limiares.sens90, limiares.selecao) for x in intervalo}
            incerteza = "alta" if len(faixas) > 1 else "baixa"

        avisos = []
        projecoes = {v["projecao"] for v in analisadas}
        if len(projecoes) < 2:
            falta = "MLO" if "CC" in projecoes else "CC"
            avisos.append(
                Aviso(
                    "vista_unica",
                    f"Só a projeção {', '.join(sorted(projecoes))} foi analisada; falta a {falta}.",
                ).__dict__
            )
        fora = sorted(
            {
                a["mensagem"]
                for v in analisadas
                for a in v["avisos"]
                if a["severidade"] == "fora_do_dominio"
            }
        )
        if incerteza == "alta":
            avisos.append(
                Aviso(
                    "incerteza_alta",
                    "O escore muda de faixa com uma pequena variação da imagem (flip vertical): "
                    "resultado instável.",
                ).__dict__
            )

        estado = "inconclusiva" if fora else faixa
        if fora:
            avisos.append(
                Aviso(
                    "fora_do_dominio",
                    "Há imagem fora das condições em que o modelo foi validado; a sugestão não é "
                    "exibida como resultado.",
                    "fora_do_dominio",
                ).__dict__
            )
        return {
            **base,
            "estado": estado,
            "escore": escore,
            "probabilidade": (
                round(self.run.calibracao.probabilidade(escore), 6) if self.run.calibracao else None
            ),
            "intervalo": intervalo,
            "faixa": faixa,
            "percentil_validacao": self.run.percentil_validacao(escore),
            "incerteza": incerteza,
            "vista_determinante": determinante["id"],
            "avisos": avisos,
        }

    @staticmethod
    def _resultado_geral(mamas: dict[str, dict[str, Any]]) -> dict[str, Any]:
        estados = [r["estado"] for r in mamas.values() if r["estado"] != "sem_imagens"]
        if not estados:
            return {"estado": "inconclusiva"}
        return {"estado": max(estados, key=lambda e: ORDEM_FAIXAS[e])}

    # -- imagens e revisão ----------------------------------------------------

    @property
    def mapa_disponivel(self) -> bool:
        return callable(getattr(self.preditor, "mapa", None))

    def _guardar_imagens(self, analise_id: str, pngs: dict[str, dict[str, Any]]) -> None:
        self.imagens[analise_id] = pngs
        while len(self.imagens) > self.imagens_em_memoria:
            self.imagens.popitem(last=False)

    def com_imagens(self, analise: dict[str, Any]) -> dict[str, Any]:
        disponiveis = self.imagens.get(analise["id"], {})
        for vista in analise["vistas"]:
            vista["imagem_disponivel"] = vista["id"] in disponiveis
        return analise

    def analise(self, analise_id: str) -> dict[str, Any]:
        analise = self.armazenamento.ler_analise(analise_id)
        if analise is None:
            raise ErroExame("Análise não encontrada.", 404)
        return self.com_imagens(analise)

    def _em_memoria(self, analise_id: str, vista_id: str) -> dict[str, Any]:
        dados = self.imagens.get(analise_id, {}).get(vista_id)
        if dados is None:
            raise ErroExame(
                "Imagem não está mais em memória (o serviço guarda só as análises recentes e "
                "não grava pixels em disco).",
                404,
            )
        return dados

    def imagem(self, analise_id: str, vista_id: str) -> bytes:
        return self._em_memoria(analise_id, vista_id)["anatomia"]

    def mapa(self, analise_id: str, vista_id: str) -> bytes:
        """PNG BGRA do Grad-CAM no tamanho da anatomia; calculado na primeira vez e guardado."""
        if not self.mapa_disponivel:
            raise ErroExame(explicabilidade.MOTIVO_INDISPONIVEL, 501)
        dados = self._em_memoria(analise_id, vista_id)
        if "mapa" not in dados:
            anatomia, mascara = (
                cv2.imdecode(np.frombuffer(dados[chave], np.uint8), cv2.IMREAD_GRAYSCALE)
                for chave in ("anatomia", "mascara")
            )
            tensor = preparar_entrada(anatomia, mascara, dados["spacing"], self.run.entrada)
            inicio = time.perf_counter()
            mapa_canvas = self.preditor.mapa(tensor)
            dados["mapa"] = explicabilidade.png_do_mapa(mapa_canvas, mascara > 0)
            self.armazenamento.auditar(
                "mapa_gerado",
                analise_id=analise_id,
                vista_id=vista_id,
                metodo="gradcam",
                duracao_s=round(time.perf_counter() - inicio, 2),
            )
        return dados["mapa"]

    def registrar_revisao(
        self, analise_id: str, mama: str, decisao: Decisao, comentario: str, revisor: str
    ) -> dict[str, Any]:
        analise = self.analise(analise_id)
        if mama not in MAMAS:
            raise ErroExame("Mama deve ser R ou L.")
        if analise["mamas"][mama]["estado"] == "sem_imagens":
            raise ErroExame("Não há imagens desta mama para revisar.")
        if not revisor.strip():
            raise ErroExame("Informe quem está revisando.")
        revisao = {
            "mama": mama,
            "decisao": decisao,
            "comentario": comentario.strip()[:2000],
            "revisor": revisor.strip()[:120],
            "quando": agora(),
            "estado_ia": analise["mamas"][mama]["estado"],
        }
        analise["revisoes"].append(revisao)
        self.armazenamento.salvar_analise(analise)
        self.armazenamento.auditar(
            "revisao_registrada",
            analise_id=analise_id,
            mama=mama,
            decisao=decisao,
            estado_ia=revisao["estado_ia"],
            revisor=revisao["revisor"],
            com_comentario=bool(revisao["comentario"]),
        )
        return self.com_imagens(analise)
