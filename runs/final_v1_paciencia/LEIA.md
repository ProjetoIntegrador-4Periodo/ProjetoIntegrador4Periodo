# Treino final, versão 1 (paciência 5)

ConvNeXt-Tiny, seeds 1, 2 e 3, cinza e realce_3canais, até 30 épocas de referência com paciência 5 (21/10/2026).
Todos os treinos pararam pela paciência com o lr ainda entre 9e-6 e 1,7e-5, antes do fim do cosine.
A comparação cinza contra realce_3canais desta versão é a definitiva: o realce perdeu nos três pares de seed e em todas as métricas.
O cinza foi refeito sem parada antecipada em `runs/convnext_tiny_cinza_seed<N>/`.
Detalhes em `docs/registro_experimentos_convnext_tiny.md`, seção 4. Checkpoints em `checkpoints/final_v1_paciencia/` (local.yaml).
