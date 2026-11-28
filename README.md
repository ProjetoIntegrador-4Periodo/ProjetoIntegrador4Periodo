# 🩺 Detecção de Câncer de Mama por Visão Computacional com Inteligência Artificial

[![CI](https://github.com/ProjetoIntegrador-4Periodo/ProjetoIntegrador4Periodo/actions/workflows/ci.yml/badge.svg)](https://github.com/ProjetoIntegrador-4Periodo/ProjetoIntegrador4Periodo/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![Código: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green.svg)](LICENSE)

Projeto desenvolvido na disciplina de **Projeto Integrador (4º período)** com foco em Inteligência Artificial e Visão Computacional para apoiar a detecção de câncer de mama em exames de mamografia digital (FFDM).

O problema que o projeto busca atacar é o alto volume de mamografias de rastreamento analisadas diariamente por radiologistas, onde a prevalência de casos positivos é baixa (~2%) e falsos negativos têm impacto clínico severo. O sistema foi pensado como ferramenta acadêmica de apoio à decisão (CAD – *Computer-Aided Diagnosis*), voltada para pesquisadores e profissionais de saúde em contexto de estudo, combinando classificação por Deep Learning com explicabilidade visual (XAI) e avaliação de confiança.

> ⚠️ Trabalho acadêmico. Não é, e não deve ser usado como, ferramenta de diagnóstico médico.

---

## Funcionalidades Principais

- **Inventário e limpeza de DICOMs**: leitura de metadados, deduplicação e filtragem de arquivos inválidos (`scripts/inventariar_dicoms.py`).
- **Pré-processamento mamográfico padronizado**: aplicação de LUT de modalidade/VOI, correção de fotometria (`MONOCHROME1`), segmentação da mama para remoção de bordas/artefatos, recorte, normalização por percentis, espelhamento consistente das mamas direitas e redimensionamento com *letterbox* (`src/data/preprocessamento.py` e `scripts/preprocessar_mamografia.py`).
- **Classificação binária (câncer × não câncer)**: treinamento e comparação de arquiteturas de visão computacional (com foco em `ConvNeXt` via `timm` e comparativos com backbones pré-treinados como DINOv2 e RAD-DINO) usando divisão estrita por paciente (`patient_id`) para evitar vazamento de dados.
- **Explicabilidade visual (XAI)**: geração de mapas de influência (Grad-CAM / Captum) acompanhados de checagens de fidelidade (sanity checks, deleção e inserção).
- **Avaliação clínica e calibração**: medição de desempenho preditivo adequado a classes desbalanceadas e verificação da confiabilidade das probabilidades estimadas.
- **Automação e reprodutibilidade**: experimentos configuráveis via YAML (`configs/`), rastreamento no MLflow e pipeline de CI com lint e testes automatizados.

---

## Métricas Priorizadas e Justificativa

Na base **RSNA Screening Mammography**, apenas cerca de **2%** das imagens correspondem a casos positivos de câncer. Por isso, **acurácia simples não é utilizada como métrica principal**, já que um classificador trivial que sempre prevê "não câncer" atingiria ~98% de acurácia sem utilidade clínica.

Priorizamos as seguintes métricas:

| Métrica | Papel no projeto | Por que foi priorizada |
|---------|------------------|------------------------|
| **AUROC por mama** | Métrica principal de discriminação | Avalia a capacidade de ranquear mamas com câncer acima de mamas saudáveis independentemente do limiar de corte, agregando as vistas da mesma mama. |
| **pF1 (Probabilistic F1)** | Métrica oficial da competição RSNA | Combina precisão e sensibilidade diretamente sobre probabilidades contínuas, penalizando modelos descalibrados. |
| **F2-Score e Sensibilidade (Recall)** | Seleção de ponto de operação | Em rastreamento oncológico, um falso negativo (deixar passar um câncer) é mais grave que um falso positivo; o F2 dá peso maior à sensibilidade. |
| **Especificidade** | Controle de falsos alarmes | Garante que o ganho de sensibilidade não gere excesso de alertas desnecessários para o radiologista. |
| **ECE e Brier Score** | Calibração e confiança | Verificam se uma probabilidade prevista de 70% realmente corresponde a ~70% de chance real, requisito essencial para apoio à decisão. |

---

## Tecnologias Utilizadas

| Camada | Ferramentas |
|--------|-------------|
| Linguagem | Python 3.12 |
| Deep Learning | PyTorch, torchvision, timm |
| Imagens médicas | pydicom, pylibjpeg, OpenCV, Pillow |
| Análise de dados | NumPy, pandas, scikit-learn, SciPy |
| Explicabilidade (XAI) | Grad-CAM, Captum, SHAP |
| Métricas e calibração | torchmetrics (pF1, AUROC, ECE, Brier) |
| Visualização | Matplotlib, Seaborn |
| Experimentos | MLflow |
| Qualidade de código | Ruff, Black, pytest, pre-commit |
| CI/CD | GitHub Actions |

---

## Base de Dados

**[RSNA Breast Cancer Detection](https://www.kaggle.com/competitions/rsna-breast-cancer-detection)** — base principal do projeto.

| Aspecto | Detalhe |
|---------|---------|
| Instituição | RSNA / Kaggle (2022) |
| Tipo de imagem | Mamografia digital (FFDM), formato DICOM |
| Volume | ~20 mil pacientes, mais de 54 mil imagens (~2% positivos) |
| Rótulos | Presença ou ausência de câncer, densidade mamária, idade |

O comparativo completo entre RSNA, CBIS-DDSM e VinDr-Mammo está em [`docs/Levantamento Datasets.md`](docs/Levantamento%20Datasets.md). Instruções de download em [`data/README.md`](data/README.md). **Os dados não são versionados neste repositório.**

---

## Como Instalar e Executar

### Pré-requisitos
- Python 3.12+
- Git
- Conta no Kaggle (apenas se for baixar as imagens reais do RSNA; os testes automatizados rodam sem o dataset usando DICOM sintético)

### Passo a passo

```bash
# 1. Clonar o repositório
git clone https://github.com/ProjetoIntegrador-4Periodo/ProjetoIntegrador4Periodo.git
cd ProjetoIntegrador4Periodo

# 2. Criar o ambiente virtual e instalar as dependências
make setup
source .venv/bin/activate   # No Windows: .venv\Scripts\activate

# 3. (Opcional) Instalar os hooks de pre-commit
make hooks

# 4. Validar instalação, lint e testes automatizados
make check
```

Caso não utilize `make`, os comandos equivalentes são:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
ruff check .
black --check .
pytest --cov=src --cov-report=term-missing
```

### Executando o pré-processamento (com dados do RSNA em `data/raw/`)

```bash
cp .env.example .env   # preencha suas credenciais do Kaggle se for baixar a base
python scripts/inventariar_dicoms.py --entrada data/raw --saida data/interim/manifesto.csv
python scripts/preprocessar_mamografia.py --manifesto data/interim/manifesto.csv --saida data/processed
```

Outros atalhos disponíveis: `make ajuda`.

---

## Estrutura do Projeto

```
ProjetoIntegrador4Periodo/
├── .github/                   # Templates de issue/PR, CODEOWNERS e workflows CI
├── configs/                   # YAMLs de experimento (hiperparâmetros)
├── data/                      # Dados locais — conteúdo NÃO versionado
├── docs/                      # Documentação, requisitos, ADRs, equipe e escopo
│   ├── adr/                   #   Architecture Decision Records (ADRs)
│   └── requisitos.md          #   Requisitos funcionais, não funcionais e de domínio
├── models/                    # Pesos treinados — NÃO versionados
├── notebooks/                 # Exploração (padrão: <etapa>-<iniciais>-<tema>)
├── reports/figures/           # Gráficos e mapas de calor gerados
├── scripts/                   # Scripts executáveis de ponta a ponta
├── src/                       # Código-fonte reutilizável
│   ├── data/                  #   leitura de DICOM e preparação
│   ├── features/              #   transformações e augmentations
│   ├── models/                #   arquitetura, treino e inferência
│   ├── explainability/        #   Grad-CAM, SHAP, LIME
│   ├── evaluation/            #   métricas, calibração, avaliação de XAI
│   └── utils/                 #   caminhos, sementes, helpers
├── tests/                     # Testes automatizados (pytest)
├── Makefile                   # make setup / lint / test / check
├── pyproject.toml             # Configuração de ruff, black e pytest
└── requirements.txt           # Dependências de execução
```

---

## Equipe e Papéis

| Integrante | GitHub | Papel |
|------------|--------|-------|
| Kaique Vinicius Geska | [@KaiqueGeska](https://github.com/KaiqueGeska) | Scrum Master |
| Jhonatan da Silva Margraf | [@Jhonatan-Margraf](https://github.com/Jhonatan-Margraf) | Líder |
| Davi Specia | [@davispecia](https://github.com/davispecia) | CI/CD e integração |
| Bruno Nava Mainardi | [@mainardikk](https://github.com/mainardikk) | MLOps |
| Victor de Oliveira Ibarrola | [@VictorOliveiraIbarrola](https://github.com/VictorOliveiraIbarrola) | Desenvolvimento |
| Thales Serschon | [@thalescr77](https://github.com/thalescr77) | Desenvolvimento |

Mais detalhes sobre responsabilidades e rituais em [`docs/EQUIPE.md`](docs/EQUIPE.md).

---

## Documentação, Requisitos e ADRs

### Requisitos e Decisões de Arquitetura
- **[Requisitos do Sistema (`docs/requisitos.md`)](docs/requisitos.md)** — lista completa e priorizada de RF, RNF e RD (planilha original em [`docs/RF_RNF_RD.xlsx`](docs/RF_RNF_RD.xlsx)).
- **Architecture Decision Records (`docs/adr/`)**:
  - [ADR 0001 — Arquitetura modular do pipeline](docs/adr/0001-arquitetura-do-pipeline.md)
  - [ADR 0002 — Uso de Python 3.12, PyTorch e timm (ConvNeXt)](docs/adr/0002-linguagem-e-framework.md)
  - [ADR 0003 — Base RSNA e pipeline de pré-processamento DICOM](docs/adr/0003-base-rsna-e-preprocessamento.md)
  - [ADR 0004 — Rastreamento com MLflow e CI com GitHub Actions](docs/adr/0004-rastreamento-mlflow-e-ci.md)

### Demais Documentos
| Documento | Conteúdo |
|-----------|----------|
| [CONTRIBUTING.md](CONTRIBUTING.md) | Padrões de branch, commit, PR e revisão |
| [SECURITY.md](SECURITY.md) | Dados sensíveis, credenciais e o que fazer se vazar |
| [docs/EQUIPE.md](docs/EQUIPE.md) | Papéis, divisão por área, rituais e próximos passos |
| [docs/FLUXO_GIT.md](docs/FLUXO_GIT.md) | Fluxo Git e comandos de emergência |
| [docs/Levantamento Datasets.md](docs/Levantamento%20Datasets.md) | Comparativo RSNA × CBIS-DDSM × VinDr-Mammo |
| [docs/Escopo do Projeto.docx](docs/Escopo%20do%20Projeto.docx) | Escopo formal da disciplina |
| [docs/Artigo Referencial Teorico.pdf](docs/Artigo%20Referencial%20Teorico.pdf) | Referencial teórico |
| [Quadro Kanban do Projeto](https://github.com/orgs/ProjetoIntegrador-4Periodo/projects/1) | Acompanhamento de tarefas e entregas no GitHub Projects |

---

## Licença

O código e a documentação deste repositório estão sob a [Licença MIT](LICENSE).

A licença **não cobre os dados**: RSNA, CBIS-DDSM e VinDr-Mammo têm termos de uso próprios, aceitos individualmente por cada integrante no Kaggle, no TCIA e no PhysioNet. Nenhuma imagem médica é redistribuída aqui.
