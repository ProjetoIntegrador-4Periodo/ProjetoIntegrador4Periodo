# 0004 - Rastreamento de experimentos com MLflow e CI com GitHub Actions

Status: Aceito
Data: 2026-10-12

## Contexto

Com vários integrantes executando treinos com diferentes taxas de aprendizado, proporções de amostragem e arquiteturas, era fácil perder o controle de qual configuração gerou cada métrica. Além disso, precisávamos garantir que ninguém enviasse arquivos DICOM, credenciais do Kaggle ou código quebrado para a branch `main`.

## Decisão

1. Usar **MLflow** para registrar parâmetros, métricas (AUROC, F2, pF1, ECE, Brier) e artefatos de cada execução de treino.
2. Configurar **GitHub Actions** (`.github/workflows/ci.yml`) rodando automaticamente em todo push e Pull Request com **Ruff**, **Black**, **pytest** e verificação de arquivos sensíveis/dados grandes.
3. Trabalhar com branches de funcionalidade e Pull Requests revisados antes do merge na `main`.

## Consequências

**Pontos positivos:**
- Permite comparar experimentos de integrantes diferentes de forma objetiva e reproduzível.
- Evita regressões no pré-processamento e impede vazamento acidental de dados médicos ou credenciais no repositório público.
- Mantém estilo de código uniforme em toda a equipe.

**Pontos negativos:**
- Pequeno tempo adicional para rodar `make check` localmente antes de abrir PRs.
- Exige que os integrantes configurem o ambiente de desenvolvimento corretamente (`make setup` e `make hooks`).
