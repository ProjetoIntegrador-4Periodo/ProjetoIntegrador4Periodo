"""Testes dos mapas CAM, do teste de sanidade e da deleção/inserção (modelos pequenos, CPU)."""

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
pytest.importorskip("cv2")
pytest.importorskip("scipy")
pytest.importorskip("skimage")
pytest.importorskip("pytorch_grad_cam")

from src.explainability import rsna_cam as xai  # noqa: E402


@pytest.fixture(scope="module")
def convnext():
    torch.manual_seed(0)
    return timm.create_model("convnext_atto", pretrained=False, num_classes=1).eval()


@pytest.fixture(scope="module")
def entrada():
    torch.manual_seed(1)
    return torch.randn(1, 3, 96, 64)


def test_mapa_tem_o_tamanho_da_entrada_e_fica_em_0_1(convnext, entrada):
    for metodo in ("gradcam", "gradcam++"):
        m = xai.mapa(convnext, entrada, metodo)
        assert m.shape == (96, 64)
        assert m.min() >= 0 and m.max() <= 1 + 1e-6


def test_cascata_reinicia_do_topo_para_a_base_cumulativamente(convnext):
    original = {n: p.detach().clone() for n, p in convnext.named_parameters()}
    niveis = []
    for nivel, aleatorio in xai.aleatorizar_em_cascata(convnext, semente=0):
        mudou = {n for n, p in aleatorio.named_parameters() if not torch.equal(p, original[n])}
        niveis.append((nivel, mudou))
    assert [n for n, _ in niveis] == [
        "cabeca",
        "estagio4",
        "estagio3",
        "estagio2",
        "estagio1",
        "stem",
    ]
    assert all(n.startswith("head.") for n in niveis[0][1])
    assert any(n.startswith("stages.3.") for n in niveis[1][1])
    assert not any(n.startswith("stages.2.") for n in niveis[1][1])
    assert niveis[0][1] < niveis[-1][1]  # cumulativo
    assert any(n.startswith("stem.") for n in niveis[-1][1])
    # o modelo original não foi tocado
    assert all(torch.equal(p, original[n]) for n, p in convnext.named_parameters())


def test_cascata_tambem_funciona_na_resnet():
    resnet = timm.create_model("resnet18", pretrained=False, num_classes=1).eval()
    assert [n for n, _ in xai.aleatorizar_em_cascata(resnet)] == [
        "cabeca", "layer4", "layer3", "layer2", "layer1", "stem"
    ]  # fmt: skip


def test_similaridade_de_um_mapa_com_ele_mesmo():
    rng = np.random.default_rng(0)
    m = rng.random((64, 48)).astype(np.float32)
    mascara = np.ones_like(m, bool)
    sim = xai.similaridade(m, m, mascara)
    assert sim["spearman"] == pytest.approx(1.0)
    assert sim["ssim"] == pytest.approx(1.0)


def test_ordem_por_blocos_cobre_a_mama_uma_vez_e_comeca_pelo_bloco_mais_importante():
    mascara = np.zeros((64, 64), bool)
    mascara[:, :40] = True
    importancia = np.zeros((64, 64), np.float32)
    importancia[16:32, 16:32] = 1.0  # o bloco (1, 1) de 16 px
    ordem = xai.ordem_dos_pixels(importancia, mascara, bloco=16)
    assert np.array_equal(np.sort(ordem), np.flatnonzero(mascara.ravel()))
    linhas, colunas = np.divmod(ordem[:256], 64)
    assert linhas.min() == 16 and linhas.max() == 31 and colunas.min() == 16 and colunas.max() == 31


def test_curva_de_delecao_comeca_na_original_e_termina_sem_mama(convnext, entrada):
    mascara = np.zeros((96, 64), bool)
    mascara[10:80, :50] = True
    ordem = xai.ordem_dos_pixels(np.random.default_rng(0).random((96, 64)), mascara, bloco=8)
    fundo = torch.tensor([-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225])
    curva = xai.curva_de_perturbacao(convnext, entrada, ordem, "deletar", fundo)
    with torch.no_grad():
        original = torch.sigmoid(convnext(entrada)).item()
        apagada = entrada.clone().reshape(3, -1)
        apagada[:, np.flatnonzero(mascara.ravel())] = fundo[:, None]
        sem_mama = torch.sigmoid(convnext(apagada.reshape(1, 3, 96, 64))).item()
    assert curva.shape == (len(xai.FRACOES),)
    assert curva[0] == pytest.approx(original, abs=1e-5)
    assert curva[-1] == pytest.approx(sem_mama, abs=1e-5)
    insercao = xai.curva_de_perturbacao(convnext, entrada, ordem, "inserir", fundo)
    assert insercao[-1] == pytest.approx(original, abs=1e-5)


def test_concentracao_no_brilho_e_1_para_mapa_uniforme_e_massa_na_mama():
    rng = np.random.default_rng(0)
    cinza = rng.integers(0, 256, (64, 64)).astype(np.uint8)
    mascara = np.zeros((64, 64), bool)
    mascara[:, :32] = True
    uniforme = np.ones((64, 64), np.float32)
    assert xai.concentracao_no_brilho(uniforme, cinza, mascara) == pytest.approx(1.0, rel=0.05)
    assert xai.massa_na_mama(uniforme, mascara) == pytest.approx(0.5)
    no_brilho = np.where(cinza >= np.percentile(cinza[mascara], 99), 1.0, 0.0).astype(np.float32)
    assert xai.concentracao_no_brilho(no_brilho * mascara, cinza, mascara) > 50
