# Serving do classificador RSNA

Interface web para analisar um exame de mamografia com o modelo treinado. API FastAPI em `serving/api/`, frontend React + Vite + TypeScript em `serving/frontend/`.

## Rodar

Na raiz do repositório, com o `.venv` do projeto e as dependências de `requirements-serving.txt` (as do treino mais FastAPI e Uvicorn):

```bash
# 1. Frontend (uma vez, ou depois de mudar o front)
cd serving/frontend && npm install && npm run build && cd ../..

# 2. API + interface em http://127.0.0.1:8000 (CPU; a GPU fica livre)
CUDA_VISIBLE_DEVICES= .venv/bin/python -m uvicorn serving.api.app:app --port 8000
```

Para desenvolver o front com recarga automática, rode `npm run dev` em `serving/frontend`, abra http://localhost:5173 e deixe a API rodando na porta 8000. O Vite redireciona `/api` para ela.

Os caminhos ficam em `serving/config.yaml`: o run servido, o checkpoint, o dispositivo e a calibração. Para outra máquina, copie-o para `serving/config.local.yaml`, que fica fora do git, ou use `SERVING_RUN_DIR`, `SERVING_CHECKPOINT`, `SERVING_DISPOSITIVO` e `SERVING_DADOS_DIR`.

## Fluxo

1. **Nova análise:** envia os DICOMs, um por requisição e com o corpo cru, sem multipart. A API lê o cabeçalho e mostra a lateralidade e a projeção, que podem ser corrigidas na tela. Também aponta as vistas ausentes, as duplicatas e os pacientes diferentes, e bloqueia o que está fora do domínio: tomossíntese, modalidade diferente de MG, projeção diferente de CC e MLO, e arquivo ilegível.
2. **Análise:** cada imagem passa pela Etapa 1 (`src/data/rsna_imagem.processar`, com os parâmetros de `configs/pipeline_rsna.yaml`), depois pela Etapa 2 (`src/data/rsna_entrada.preparar_entrada`, com a config gravada no run) e então pelo modelo. A mama recebe o máximo entre as suas imagens.
3. **Resultado por mama:** o estado vem dos limiares da validação (abaixo de `sens90` não há achado sugerido; entre `sens90` e `selecao`, atenção; a partir de `selecao`, suspeita). A tela mostra a régua do escore, a posição entre as mamas da validação e a estabilidade sob flip vertical. Com uma imagem fora do domínio, a mama fica **inconclusiva**.
4. **Revisão médica:** o médico concorda, discorda ou marca inconclusivo e pode comentar. A revisão nunca gera laudo.

## Decisões

- **Escore e probabilidade.** O escore bruto superestima o risco (treino com 1 positiva para 10 negativas). Com `calibracao: platt` (padrão), o serving ajusta na partida uma recalibração de Platt nas mamas da validação do próprio run (`predicoes_val_mama.csv`, como em `scripts/rsna_calibrar.py`) e exibe a probabilidade calibrada. As faixas continuam no escore bruto, nos limiares da validação. `temperatura` e `isotonica` também são aceitas; `null` desliga.
- **Escore oficial sem TTA.** O escore da imagem sem flip é o oficial, porque os limiares vêm dele. A passada com flip vertical só alimenta o indicador de estabilidade.
- **Nenhum pixel em disco.** As análises vão para `serving/dados/analises/*.json`, e a auditoria, para `serving/dados/auditoria.jsonl`. Ambas guardam o modelo, o hash do checkpoint, o hash de cada DICOM, o resultado e as revisões, sem PatientID. As imagens processadas ficam só em memória, nas 30 análises mais recentes.
- **Mapa de calor (RF-12):** Grad-CAM no último estágio do modelo (`src/explainability/rsna_cam.py`), gerado sob demanda em `/api/analises/{id}/imagens/{vista}/mapa` (cerca de 1 s por imagem na CPU) e guardado em memória junto com a imagem. `serving/api/explicabilidade.py` desfaz o canvas da Etapa 2 e devolve um PNG transparente fora da mama, do tamanho da anatomia. Mostra influência sobre o modelo, não a localização da lesão (RD-15). A fidelidade dos mapas (teste de sanidade de Adebayo e deleção/inserção) está em `reports/explicabilidade/`.
- **Ainda sem:** autenticação e perfis (RF-01/02), PACS e DICOMweb, comparação com exames anteriores.

## Verificar

```bash
.venv/bin/python -m pytest tests/test_serving.py          # sintético, sem checkpoint
CUDA_VISIBLE_DEVICES= .venv/bin/python -m serving.verificar \
    --etapa1 /mnt/SSD2/Treino/rsna_fold0_etapa1 -n 24      # compara com predicoes_val_imagem.csv (só validação)
```
