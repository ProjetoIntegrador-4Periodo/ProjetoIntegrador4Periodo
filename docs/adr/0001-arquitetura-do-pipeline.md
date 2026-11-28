# 0001 - Arquitetura modular do pipeline de dados e modelagem

Status: Aceito
Data: 2026-09-22

## Contexto

O projeto envolve etapas bem distintas: leitura e limpeza de arquivos DICOM, geração de representações de entrada, treino de redes neurais, cálculo de métricas de classificação/calibração e geração de explicações visuais (XAI). Como seis integrantes trabalham em paralelo e mais de uma pessoa pode testar abordagens diferentes para a mesma tarefa, manter tudo em notebooks soltos causaria conflitos de merge, duplicação de código e dificuldade para reproduzir resultados.

## Decisão

Estruturar o repositório com separação clara entre código reutilizável (`src/`), scripts executáveis (`scripts/`), configurações de experimento (`configs/`) e notebooks exploratórios (`notebooks/`):

- `src/data/`: leitura de DICOM, máscara da mama, recorte, normalização e letterbox;
- `src/features/`: transformações e aumentos de imagem;
- `src/models/`: backbones, treino e inferência;
- `src/evaluation/`: métricas (AUROC, pF1, F2, sensibilidade, especificidade, ECE, Brier);
- `src/explainability/`: métodos de XAI (Grad-CAM e avaliações de fidelidade);
- `src/utils/`: caminhos padronizados e controle de sementes;
- `configs/`: arquivos YAML para variar hiperparâmetros sem alterar código.

## Consequências

**Pontos positivos:**
- Cada módulo pode ser testado isoladamente com `pytest` (como já ocorre em `tests/test_preprocessamento.py`).
- Vários integrantes conseguem comparar experimentos alterando apenas arquivos YAML e registrando métricas no PR.
- Facilita evoluir ou trocar o backbone sem mexer no pré-processamento nem na avaliação.

**Pontos negativos:**
- Exige um pouco mais de disciplina inicial para não deixar lógica principal presa em notebooks.
- Aumenta a quantidade de arquivos e imports em comparação com um script único.
