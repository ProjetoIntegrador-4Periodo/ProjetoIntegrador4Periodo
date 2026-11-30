"""Testes da recalibração das probabilidades (dados sintéticos)."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from src.evaluation import rsna_calibracao as cal  # noqa: E402


def _dados(n=20000, prevalencia=0.02, semente=0):
    rng = np.random.default_rng(semente)
    rotulo = (rng.random(n) < prevalencia).astype(float)
    escore = rng.normal(0, 1, n) + 2.0 * rotulo
    return rotulo, escore


def test_ece_zero_quando_a_probabilidade_e_a_frequencia_real():
    rotulo = np.array([0, 0, 0, 1] * 250, float)
    prob = np.full(rotulo.size, 0.25)
    assert cal.ece(rotulo, prob, 10, "quantidade") == pytest.approx(0.0)
    assert cal.ece(rotulo, prob, 10, "largura") == pytest.approx(0.0)


def test_ece_mede_o_vies_constante():
    rotulo = np.zeros(1000)
    assert cal.ece(rotulo, np.full(1000, 0.3)) == pytest.approx(0.3)


def test_temperatura_recupera_a_escala_do_logit():
    rotulo, escore = _dados()
    logit_verdadeiro = np.log(0.02 / 0.98) - 2.0 + 2.0 * escore  # modelo bem calibrado
    prob_bem = cal.sigmoide(logit_verdadeiro)
    prob_achatada = cal.sigmoide(logit_verdadeiro / 2.0)  # temperatura 2 aplicada "ao contrário"
    recal = cal.ajustar("temperatura", rotulo, prob_achatada)
    assert recal.parametros["T"] == pytest.approx(0.5, rel=0.15)
    assert cal.nll(rotulo, recal.aplicar(prob_achatada)) < cal.nll(rotulo, prob_achatada)
    assert cal.ece(rotulo, recal.aplicar(prob_achatada)) < cal.ece(rotulo, prob_achatada)
    assert prob_bem.shape == prob_achatada.shape


def test_platt_corrige_o_deslocamento_da_prevalencia_e_preserva_a_ordem():
    rotulo, escore = _dados()
    prob_1para10 = cal.sigmoide(escore - 1.0)  # muito acima da prevalência real de 2%
    recal = cal.ajustar("platt", rotulo, prob_1para10)
    corrigida = recal.aplicar(prob_1para10)
    assert corrigida.mean() == pytest.approx(rotulo.mean(), abs=0.003)
    assert cal.ece(rotulo, corrigida) < 0.25 * cal.ece(rotulo, prob_1para10)
    assert np.array_equal(
        np.argsort(corrigida, kind="stable"), np.argsort(prob_1para10, kind="stable")
    )


def test_isotonica_e_monotona_e_nenhum_e_identidade():
    rotulo, escore = _dados(n=5000)
    prob = cal.sigmoide(escore - 1.0)
    iso = cal.ajustar("isotonica", rotulo, prob)
    ordem = np.argsort(prob)
    assert np.all(np.diff(iso.aplicar(prob)[ordem]) >= -1e-12)
    assert np.array_equal(cal.ajustar("nenhum", rotulo, prob).aplicar(prob), prob)


def test_metodo_desconhecido_falha():
    with pytest.raises(ValueError):
        cal.ajustar("magica", np.zeros(3), np.full(3, 0.5))
