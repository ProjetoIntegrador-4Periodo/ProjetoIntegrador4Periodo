"""Serving: checagens do DICOM, agregação por mama, faixas, revisão e auditoria.

Só DICOMs sintéticos e um preditor falso; o checkpoint real não é carregado.
"""

import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pydicom")
pytest.importorskip("cv2")

from serving.api.analise import ErroExame, Servico, faixa_do_escore  # noqa: E402
from serving.api.armazenamento import Armazenamento  # noqa: E402
from serving.api.config import ConfigServing  # noqa: E402
from serving.api.dicom import inspecionar  # noqa: E402
from serving.api.modelo import Limiares, RunServido  # noqa: E402
from serving.api.sintetico import dicom_sintetico  # noqa: E402
from src.data.rsna_entrada import ConfigEntrada  # noqa: E402
from src.data.rsna_imagem import Parametros  # noqa: E402

LIMIARES = Limiares(sens90=0.03, selecao=0.39)


class PreditorFixo:
    """Devolve escores na ordem das imagens: (sem flip, com flip)."""

    def __init__(self, escores):
        self.escores = list(escores)
        self.chamadas = []

    def prever(self, entradas):
        self.chamadas.append(entradas.shape)
        assert entradas.dtype == np.float32 and entradas.shape[1:] == (3, 96, 64)
        return np.array(self.escores[: len(entradas)], dtype=np.float32)


def criar_servico(tmp_path, escores):
    cfg = ConfigServing(run_dir=tmp_path, dados_dir=tmp_path / "dados")
    run = RunServido(
        nome="run_teste",
        timm_nome="falso",
        entrada=ConfigEntrada(altura=96, largura=64),
        parametros_etapa1=Parametros(lado_maior=256),
        limiares=LIMIARES,
        checkpoint=tmp_path / "x.pt",
        commit="abc",
        metrica_selecao="f2_melhor",
        escores_validacao=np.linspace(0, 1, 101),
        resumo={},
    )
    info = {"run": run.nome, "limiares": {"sens90": 0.03, "selecao": 0.39}}
    preditor = PreditorFixo(escores)
    return Servico(cfg, run, preditor, Armazenamento(cfg.dados_dir), info), preditor


def enviar(servico, exame_id, **kwargs):
    nome = f"{kwargs.get('lateralidade')}_{kwargs.get('projecao')}.dcm"
    return servico.adicionar_arquivo(
        exame_id, nome, dicom_sintetico(altura=400, largura=300, **kwargs)
    )


@pytest.mark.parametrize(
    "escore, faixa", [(0.0, "baixa"), (0.0299, "baixa"), (0.03, "revisar"), (0.39, "suspeita")]
)
def test_faixas_pelos_limiares_da_validacao(escore, faixa):
    assert faixa_do_escore(escore, LIMIARES.sens90, LIMIARES.selecao) == faixa


def test_inspecao_le_lateralidade_e_projecao_das_tags():
    vista = inspecionar("v1", "a.dcm", dicom_sintetico("R", "MLO", altura=200, largura=150))
    assert (vista.lateralidade, vista.projecao, vista.modalidade) == ("R", "MLO", "MG")
    assert vista.analisavel and vista.origem_lateralidade == "dicom"
    assert "paciente_hash" not in vista.publico()


@pytest.mark.parametrize(
    "kwargs, codigo",
    [
        ({"lateralidade": None}, "sem_lateralidade"),
        ({"projecao": "ML"}, "projecao_nao_validada"),
        ({"modalidade": "CT"}, "modalidade"),
        ({"quadros": 3}, "tomossintese"),
    ],
)
def test_inspecao_bloqueia_fora_do_dominio(kwargs, codigo):
    base = {"lateralidade": "L", "projecao": "CC", "altura": 120, "largura": 90}
    vista = inspecionar("v1", "a.dcm", dicom_sintetico(**{**base, **kwargs}))
    assert codigo in {b.codigo for b in vista.bloqueios}
    assert not vista.analisavel


def test_arquivo_que_nao_e_dicom():
    vista = inspecionar("v1", "a.txt", b"isto nao e um dicom" * 20)
    assert [b.codigo for b in vista.bloqueios] == ["nao_dicom"]


def test_correcao_na_tela_libera_a_vista(tmp_path):
    servico, _ = criar_servico(tmp_path, [])
    exame = servico.criar_exame()
    resumo = enviar(servico, exame["id"], lateralidade=None, projecao="CC")
    vista = resumo["vistas"][0]
    assert not vista["analisavel"] and not resumo["pode_analisar"]
    resumo = servico.corrigir_vista(exame["id"], vista["id"], "R", None)
    assert resumo["vistas"][0]["analisavel"] and resumo["pode_analisar"]
    assert resumo["vistas"][0]["origem_lateralidade"] == "usuario"


def test_duplicada_e_pacientes_diferentes(tmp_path):
    servico, _ = criar_servico(tmp_path, [])
    exame = servico.criar_exame()["id"]
    conteudo = dicom_sintetico("L", "CC", altura=200, largura=150)
    servico.adicionar_arquivo(exame, "a.dcm", conteudo)
    resumo = servico.adicionar_arquivo(exame, "b.dcm", conteudo)
    assert [b["codigo"] for b in resumo["vistas"][1]["bloqueios"]] == ["duplicada"]

    resumo = enviar(servico, exame, lateralidade="R", projecao="CC", paciente="OUTRO")
    assert "pacientes_diferentes" in {p["codigo"] for p in resumo["problemas"]}
    with pytest.raises(ErroExame):
        servico.analisar(exame)


def test_analise_agrega_por_mama_pelo_maximo(tmp_path):
    # L-CC, L-MLO, R-CC, R-MLO: L fica em "revisar" pela MLO; R em "baixa".
    escores = [[0.02, 0.02], [0.10, 0.12], [0.01, 0.01], [0.005, 0.004]]
    servico, preditor = criar_servico(tmp_path, escores)
    exame = servico.criar_exame()["id"]
    for lado in ("L", "R"):
        for projecao in ("CC", "MLO"):
            enviar(servico, exame, lateralidade=lado, projecao=projecao)
    analise = servico.analisar(exame)

    assert preditor.chamadas == [(4, 3, 96, 64)]
    esquerda, direita = analise["mamas"]["L"], analise["mamas"]["R"]
    assert esquerda["estado"] == "revisar" and esquerda["escore"] == pytest.approx(0.10)
    assert esquerda["intervalo"] == pytest.approx([0.10, 0.12])
    assert esquerda["incerteza"] == "baixa"
    mlo = next(v for v in analise["vistas"] if v["lateralidade"] == "L" and v["projecao"] == "MLO")
    assert esquerda["vista_determinante"] == mlo["id"]
    assert direita["estado"] == "baixa"
    assert analise["geral"]["estado"] == "revisar"
    assert analise["natureza"] == "sugestao_de_apoio"
    assert all(v["imagem_disponivel"] for v in analise["vistas"])
    assert servico.imagem(analise["id"], mlo["id"]).startswith(b"\x89PNG")


def test_incerteza_alta_quando_o_flip_muda_a_faixa(tmp_path):
    servico, _ = criar_servico(tmp_path, [[0.35, 0.45]])
    exame = servico.criar_exame()["id"]
    enviar(servico, exame, lateralidade="L", projecao="CC")
    mama = servico.analisar(exame)["mamas"]["L"]
    assert mama["estado"] == "revisar" and mama["incerteza"] == "alta"
    assert {"incerteza_alta", "vista_unica"} <= {a["codigo"] for a in mama["avisos"]}


def test_recorte_atipico_torna_a_mama_inconclusiva(tmp_path):
    servico, _ = criar_servico(tmp_path, [[0.9, 0.9]])
    exame = servico.criar_exame()["id"]
    # Faixa diagonal estreita: a silhueta cobre ~10% do recorte (validado: 25 a 92%).
    yy, xx = np.mgrid[:400, :300]
    pixels = np.where(np.abs(yy * 0.75 - xx) < 12, 2000, 30).astype(np.uint16)
    servico.adicionar_arquivo(exame, "a.dcm", dicom_sintetico("L", "CC", pixels=pixels))
    analise = servico.analisar(exame)
    assert analise["mamas"]["L"]["estado"] == "inconclusiva"
    assert analise["mamas"]["L"]["faixa"] == "suspeita"
    assert analise["mamas"]["R"]["estado"] == "sem_imagens"
    assert analise["geral"]["estado"] == "inconclusiva"


def test_revisao_persistida_e_auditoria_sem_paciente(tmp_path):
    servico, _ = criar_servico(tmp_path, [[0.5, 0.5]])
    exame = servico.criar_exame()["id"]
    enviar(servico, exame, lateralidade="R", projecao="CC", paciente="NOME-SECRETO")
    analise = servico.analisar(exame)
    with pytest.raises(ErroExame):
        servico.registrar_revisao(analise["id"], "L", "confirmada", "", "Dra. A")
    servico.registrar_revisao(
        analise["id"], "R", "rejeitada", "Achado benigno conhecido.", "Dra. A"
    )

    salva = servico.armazenamento.ler_analise(analise["id"])
    assert salva["revisoes"][0]["decisao"] == "rejeitada"
    assert salva["revisoes"][0]["estado_ia"] == "suspeita"
    assert servico.armazenamento.listar()[0]["revisao"] == "concluida"

    auditoria = (tmp_path / "dados" / "auditoria.jsonl").read_text(encoding="utf-8")
    acoes = [json.loads(linha)["acao"] for linha in auditoria.splitlines()]
    assert acoes[-2:] == ["analise_executada", "revisao_registrada"]
    for arquivo in (tmp_path / "dados").rglob("*"):
        if arquivo.is_file():
            assert "NOME-SECRETO" not in arquivo.read_text(encoding="utf-8")


# -- mapa de calor (RF-12) e calibração -------------------------------------------


class PreditorComMapa(PreditorFixo):
    """Além dos escores, devolve um Grad-CAM falso: 1 na metade de cima do canvas."""

    def __init__(self, escores):
        super().__init__(escores)
        self.mapas = 0

    def mapa(self, entrada):
        assert entrada.shape == (3, 96, 64)
        self.mapas += 1
        m = np.zeros((96, 64), np.float32)
        m[:48] = 1.0
        return m


@pytest.mark.parametrize("forma", [(400, 300), (300, 400), (96, 64), (1536, 700), (50, 600)])
def test_janela_do_mapa_e_a_mesma_do_montar_canvas(forma):
    from serving.api.explicabilidade import janela_no_canvas
    from src.data.rsna_entrada import montar_canvas

    anatomia = np.full(forma, 200, np.uint8)
    mascara = np.full(forma, 255, np.uint8)
    _, mascara_canvas, _ = montar_canvas(anatomia, mascara, 96, 64)
    linhas, colunas = janela_no_canvas(*forma, 96, 64)
    esperada = np.zeros((96, 64), bool)
    esperada[linhas, colunas] = True
    assert np.array_equal(mascara_canvas, esperada)


def test_mapa_volta_para_a_anatomia_e_e_transparente_fora_da_mama():
    import cv2

    from serving.api.explicabilidade import png_do_mapa

    mascara = np.zeros((400, 300), bool)
    mascara[:, :200] = True
    canvas = np.zeros((96, 64), np.float32)
    canvas[:48] = 1.0  # metade de cima do canvas, onde fica a metade de cima da mama
    rgba = cv2.imdecode(np.frombuffer(png_do_mapa(canvas, mascara), np.uint8), cv2.IMREAD_UNCHANGED)
    assert rgba.shape == (400, 300, 4)
    alfa = rgba[:, :, 3]
    assert alfa[:, 200:].max() == 0  # fora da mama
    assert alfa[50, 100] > 0 and alfa[350, 100] == 0  # cima x baixo


def test_mapa_sob_demanda_guardado_e_auditado(tmp_path):
    escores = [[0.5, 0.5]]
    cfg = ConfigServing(run_dir=tmp_path, dados_dir=tmp_path / "dados")
    servico, _ = criar_servico(tmp_path, escores)
    preditor = PreditorComMapa(escores)
    servico.preditor = preditor
    exame = servico.criar_exame()["id"]
    enviar(servico, exame, lateralidade="L", projecao="CC")
    analise = servico.analisar(exame)
    vista = analise["vistas"][0]["id"]
    assert servico.mapa_disponivel
    primeiro = servico.mapa(analise["id"], vista)
    assert primeiro.startswith(b"\x89PNG") and servico.mapa(analise["id"], vista) == primeiro
    assert preditor.mapas == 1
    anatomia = servico.imagem(analise["id"], vista)
    import cv2

    forma = cv2.imdecode(np.frombuffer(anatomia, np.uint8), cv2.IMREAD_GRAYSCALE).shape
    assert cv2.imdecode(np.frombuffer(primeiro, np.uint8), cv2.IMREAD_UNCHANGED).shape == (
        *forma,
        4,
    )
    linhas = (cfg.dados_dir / "auditoria.jsonl").read_text().splitlines()
    assert any(json.loads(linha)["acao"] == "mapa_gerado" for linha in linhas)


def test_sem_grad_cam_o_mapa_responde_501(tmp_path):
    servico, _ = criar_servico(tmp_path, [[0.5, 0.5]])
    exame = servico.criar_exame()["id"]
    enviar(servico, exame, lateralidade="L", projecao="CC")
    analise = servico.analisar(exame)
    assert not servico.mapa_disponivel
    with pytest.raises(ErroExame) as erro:
        servico.mapa(analise["id"], analise["vistas"][0]["id"])
    assert erro.value.status == 501


def test_probabilidade_calibrada_so_para_exibir_a_faixa_usa_o_escore(tmp_path):
    from dataclasses import replace

    from serving.api.modelo import ajustar_calibracao

    rng = np.random.default_rng(0)
    rotulo = (rng.random(4000) < 0.02).astype(float)
    escore = 1 / (1 + np.exp(-(rng.normal(-1.5, 1, 4000) + 2 * rotulo)))  # superestima
    calibracao = ajustar_calibracao("platt", rotulo, escore)
    assert calibracao.ece_depois < calibracao.ece_antes
    servico, _ = criar_servico(tmp_path, [[0.5, 0.5]])
    servico.run = replace(servico.run, calibracao=calibracao)
    exame = servico.criar_exame()["id"]
    enviar(servico, exame, lateralidade="L", projecao="CC")
    mama = servico.analisar(exame)["mamas"]["L"]
    assert mama["faixa"] == "suspeita"  # 0,5 >= 0,39 no escore bruto
    assert mama["probabilidade"] == pytest.approx(calibracao.probabilidade(0.5), abs=1e-6)
    assert mama["probabilidade"] < mama["escore"]
