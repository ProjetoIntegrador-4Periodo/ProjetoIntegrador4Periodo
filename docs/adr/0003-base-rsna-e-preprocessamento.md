# 0003 - Base RSNA como dataset principal e pipeline de pré-processamento DICOM

Status: Aceito
Data: 2026-10-05

## Contexto

Avaliamos três bases públicas de mamografia: **RSNA Breast Cancer Detection**, **CBIS-DDSM** e **VinDr-Mammo**. O CBIS-DDSM possui máscaras de lesão, mas vem de filmes digitalizados antigos e tem alto custo de limpeza; o VinDr-Mammo exige cadastro e tem volume menor. Além disso, as imagens DICOM do RSNA vêm de diferentes fabricantes, com variações de fotometria (`MONOCHROME1` vs `MONOCHROME2`), bordas, artefatos e proporções distintas.

## Decisão

1. Usar o **RSNA Breast Cancer Detection** (~54,7 mil imagens de mamografia digital FFDM, prevalência ~2% de câncer) como base principal para classificação binária (câncer × não câncer), deixando CBIS-DDSM e VinDr-Mammo como candidatas futuras para validação externa.
2. Padronizar o pré-processamento em `src/data/preprocessamento.py` aplicando LUT de modalidade/VOI, inversão de `MONOCHROME1`, segmentação da mama para remoção de fundo/artefatos, recorte, normalização por percentis, espelhamento consistente das mamas direitas e redimensionamento com letterbox preservando a proporção.
3. Realizar toda divisão treino/validação/teste agrupada por `patient_id`, garantindo que imagens da mesma paciente nunca vazem entre conjuntos.

## Consequências

**Pontos positivos:**
- Imagens digitais modernas (FFDM) e volume grande de exames reais de rastreamento, permitindo avançar mais rápido para modelagem e explicabilidade dentro do prazo do semestre.
- O pré-processamento remove bordas e variações de equipamento que poderiam virar atalhos indesejados para o modelo.
- Divisão por paciente elimina vazamento de dados na validação.

**Pontos negativos:**
- O RSNA não fornece máscaras de segmentação (ROI) das lesões, exigindo métodos de avaliação de explicabilidade sem máscara (como sanity checks, deleção/inserção e análise qualitativa).
- O desbalanceamento severo (~2% de casos positivos) torna a acurácia inadequada e exige métricas como AUROC por mama, pF1, F2, sensibilidade e calibração (ECE/Brier).
