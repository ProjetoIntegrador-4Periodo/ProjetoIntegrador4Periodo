| modelo | representação | seeds | batch efetivo | tentativas de ajuste | pf1 | f1_melhor | f1_5_melhor | f2_melhor | roc_auc | pr_auc | sens_esp90 | esp_sens90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| convnext_tiny | cinza | 3 (1,2,3) | 36 | 12 | 0.144 ± 0.030 [0.112; 0.176] | 0.327 ± 0.011 [0.254; 0.423] | 0.355 ± 0.011 [0.278; 0.442] | 0.383 ± 0.016 [0.308; 0.471] | 0.847 ± 0.018 [0.799; 0.889] | 0.270 ± 0.011 [0.179; 0.373] | 0.599 ± 0.034 [0.488; 0.696] | 0.523 ± 0.049 [0.318; 0.694] |
| convnext_tiny | realce_3canais | 3 (1,2,3) | 36 | 12 | 0.094 ± 0.012 [0.071; 0.118] | 0.251 ± 0.023 [0.178; 0.352] | 0.261 ± 0.028 [0.201; 0.350] | 0.296 ± 0.022 [0.230; 0.379] | 0.783 ± 0.028 [0.729; 0.833] | 0.168 ± 0.042 [0.100; 0.259] | 0.480 ± 0.018 [0.372; 0.587] | 0.374 ± 0.083 [0.268; 0.516] |

Métricas por mama na validação (fold 0), na melhor época de cada seed: média ± desvio entre seeds e, entre colchetes, o IC95 por bootstrap médio entre as seeds.
