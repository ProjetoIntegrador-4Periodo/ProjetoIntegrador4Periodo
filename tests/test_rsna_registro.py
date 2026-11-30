"""Testa o registro no MLflow (experimento por modo, estudo, nomes das métricas) e os gráficos."""

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
pytest.importorskip("sklearn")

from src.training.rsna_registro import (  # noqa: E402
    Registro,
    erro_de_calibracao,
    experimento_do_modo,
    graficos_da_validacao,
    nome_no_mlflow,
)

GRAFICOS = {"curvas_roc_pr.png", "calibracao.png", "matriz_confusao.png", "histograma_scores.png"}


def mamas_sinteticas(n: int = 400, semente: int = 0) -> pd.DataFrame:
    gerador = np.random.default_rng(semente)
    cancer = (gerador.random(n) < 0.1).astype(int)
    prob = np.clip(0.1 + 0.5 * cancer + gerador.normal(0, 0.15, n), 0, 1)
    return pd.DataFrame({"cancer": cancer, "prob": prob})


@pytest.mark.parametrize(
    ("chave", "esperado"),
    [
        ("val_roc_auc", "val/roc_auc"),
        ("val_limiar_f2", "val/limiar_f2"),
        ("loss_treino", "treino/loss"),
        ("lr", "treino/lr"),
        ("vram_pico_gb", "sistema/vram_pico_gb"),
        ("imagens_s_validacao_regime", "sistema/imagens_s_validacao_regime"),
        ("passo", "progresso/passo"),
        ("melhorou", "progresso/melhorou"),
        ("outra_coisa", "outra_coisa"),
    ],
)
def test_metricas_ganham_o_prefixo_da_secao(chave, esperado):
    assert nome_no_mlflow(chave) == esperado


def test_cada_modo_tem_o_seu_experimento():
    assert experimento_do_modo("rsna_fold0", "ajuste") == "rsna_fold0_ajuste"
    assert experimento_do_modo("rsna_fold0", "final") == "rsna_fold0_final"
    assert experimento_do_modo("rsna_fold0", None) == "rsna_fold0"


def test_graficos_da_validacao(tmp_path):
    graficos_da_validacao(mamas_sinteticas(), 0.4, tmp_path, "teste", "f2_melhor")
    assert {p.name for p in tmp_path.iterdir()} == GRAFICOS


def test_sem_limiar_nao_ha_matriz_nem_histograma(tmp_path):
    graficos_da_validacao(mamas_sinteticas(), None, tmp_path, "teste")
    assert {p.name for p in tmp_path.iterdir()} == {"curvas_roc_pr.png", "calibracao.png"}


def test_uma_classe_so_nao_gera_graficos(tmp_path):
    mamas = mamas_sinteticas().assign(cancer=0)
    graficos_da_validacao(mamas, 0.4, tmp_path, "teste")
    assert not list(tmp_path.iterdir())


def test_erro_de_calibracao():
    # Cada faixa com a probabilidade igual à frequência real: ECE zero.
    calibrado = pd.DataFrame({"prob": [0.0] * 50 + [1.0] * 50, "cancer": [0] * 50 + [1] * 50})
    assert erro_de_calibracao(calibrado, faixas=2) == pytest.approx(0.0)
    # Sempre 0,5 numa base com 10% de câncer: erro de 0,4 em todas as faixas.
    confiante = pd.DataFrame({"prob": [0.5] * 100, "cancer": [1] * 10 + [0] * 90})
    assert erro_de_calibracao(confiante, faixas=1) == pytest.approx(0.4)


@pytest.fixture
def cfg_mlflow(tmp_path):
    pytest.importorskip("mlflow")
    return {
        "ativo": True,
        "tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
        "artefatos_dir": str(tmp_path / "artefatos"),
        "experimento": "rsna_fold0",
    }


def test_tentativas_do_mesmo_estudo_ficam_no_mesmo_run_pai(cfg_mlflow):
    import mlflow

    ids = []
    for nome in ("tentativa1", "tentativa2"):
        registro = Registro(cfg_mlflow, "ajuste", "Fase 1 - taxa de aprendizado")
        registro.iniciar(nome, {"lr": 1e-4}, {"seed": 0}, None)
        registro.epoca({"val_roc_auc": 0.8, "loss_treino": 0.3, "passo": 10}, 10)
        registro.encerrar()
        ids.append(registro.run_id)
    Registro(cfg_mlflow, "ajuste", "Fase 2 - proporção").iniciar("tentativa3", {}, {}, None)
    mlflow.end_run()

    cliente = mlflow.MlflowClient()
    experimento = cliente.get_experiment_by_name("rsna_fold0_ajuste")
    pais = cliente.search_runs([experimento.experiment_id], "tags.tipo = 'estudo'")
    assert sorted(p.info.run_name for p in pais) == [
        "Fase 1 - taxa de aprendizado",
        "Fase 2 - proporção",
    ]
    pai_fase1 = next(p for p in pais if p.data.tags["estudo"].startswith("Fase 1")).info.run_id
    for run_id in ids:
        run = cliente.get_run(run_id)
        assert run.data.tags["mlflow.parentRunId"] == pai_fase1
        assert run.data.tags["estudo"] == "Fase 1 - taxa de aprendizado"
        assert set(run.data.metrics) == {"val/roc_auc", "treino/loss", "progresso/passo"}


def test_retomar_continua_no_mesmo_run_e_o_final_vai_para_outro_experimento(cfg_mlflow):
    import mlflow

    registro = Registro(cfg_mlflow, "final")
    registro.iniciar("convnext_tiny_cinza_seed1", {}, {}, None)
    registro.epoca({"val_roc_auc": 0.8}, 10)
    registro.encerrar("KILLED")
    retomado = Registro(cfg_mlflow, "final")
    retomado.iniciar("convnext_tiny_cinza_seed1", {}, {}, registro.run_id)
    retomado.epoca({"val_roc_auc": 0.85}, 20)
    retomado.encerrar()

    cliente = mlflow.MlflowClient()
    run = cliente.get_run(registro.run_id)
    assert retomado.run_id == registro.run_id
    assert cliente.get_experiment(run.info.experiment_id).name == "rsna_fold0_final"
    assert "mlflow.parentRunId" not in run.data.tags
    assert [m.step for m in cliente.get_metric_history(run.info.run_id, "val/roc_auc")] == [10, 20]
