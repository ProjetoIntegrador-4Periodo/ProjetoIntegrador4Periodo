#!/usr/bin/env bash
# Ablação de batch size do ConvNeXt-Tiny (escopo, seção 2.6), em cinza, seed 0.
#
# Mesmo número de épocas (imagens vistas) para todos os batches: o orçamento do
# ajuste é contado em épocas de referência (configs/ablacao_batch.yaml, 6 épocas).
# batch_real fica em 8 em todos e o batch efetivo vem da acumulação; o ConvNeXt usa
# LayerNorm (não BatchNorm), então acumular equivale a um batch maior de verdade.
#   A) lr fixo 2e-5 (o do ajuste, escolhido com batch 36): batch 8, 16, 32, 64
#   B) regra linear (lr proporcional ao batch, 2e-5 em 36): batch 8, 16, 64
#
# Retomável: cada combinação concluída vai para o arquivo de concluídos e é pulada
# numa nova execução (uma tentativa interrompida recomeça do zero). Depois de cada
# tentativa, apaga o ultimo.pt dela (o melhor.pt fica), para poupar o SSD.
# Rode a partir da raiz, desacoplado do terminal:
#   setsid nohup bash scripts/rsna_ablacao_batch.sh > /mnt/SSD2/rsna_treino/logs/ablacao_batch.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
export PYTHONUNBUFFERED=1
CONCLUIDOS=${CONCLUIDOS:-/mnt/SSD2/rsna_treino/logs/ablacao_batch.concluidos}
CHECKPOINTS=${CHECKPOINTS:-/mnt/SSD2/rsna_treino/checkpoints/ajuste}
touch "$CONCLUIDOS"

# nome | batch efetivo | acumulação | lr
COMBINACOES=(
  "fixo_b8|8|1|2e-5"
  "fixo_b16|16|2|2e-5"
  "fixo_b32|32|4|2e-5"
  "fixo_b64|64|8|2e-5"
  "linear_b8|8|1|4.444e-6"
  "linear_b16|16|2|8.889e-6"
  "linear_b64|64|8|3.556e-5"
)

for combinacao in "${COMBINACOES[@]}"; do
  IFS='|' read -r nome batch acumulacao lr <<< "$combinacao"
  if grep -q "^$nome	" "$CONCLUIDOS"; then
    echo "=== $nome já concluído"
    continue
  fi
  antes=$(ls -d runs/ajuste/convnext_tiny_cinza_tentativa* 2>/dev/null | sort -V | tail -1)
  echo "=== $(date '+%F %T') $nome: batch $batch (8 x $acumulacao), lr $lr"
  if .venv/bin/python -m scripts.rsna_treinar --modo ajuste --config configs/ablacao_batch.yaml \
      --modelo convnext_tiny --representacao cinza --seed 0 \
      --set batch_real=8 acumulacao="$acumulacao" lr="$lr" \
      --estudo "convnext_tiny - Ablação - batch size" --destaque acumulacao lr; then
    run=$(ls -d runs/ajuste/convnext_tiny_cinza_tentativa* | sort -V | tail -1)
    if [ "$run" != "$antes" ] && [ -f "$run/metricas_finais.json" ]; then
      printf '%s\t%s\t%s\t%s\n' "$nome" "$batch" "$lr" "$run" >> "$CONCLUIDOS"
      rm -f "$CHECKPOINTS/$(basename "$run")/ultimo.pt"
      echo "=== $(date '+%F %T') $nome concluído em $run"
    else
      echo "=== $nome terminou sem metricas_finais.json; não marcado como concluído"
    fi
  else
    echo "=== FALHOU $nome (código $?)"
  fi
done
echo "=== $(date '+%F %T') fim"
