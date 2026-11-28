# 0002 - Uso de Python 3.12, PyTorch e timm (ConvNeXt)

Status: Aceito
Data: 2026-10-01

## Contexto

Precisávamos escolher a linguagem e o ecossistema principal para processar mamografias DICOM de alta resolução, treinar modelos de visão computacional e aplicar técnicas de explicabilidade (Grad-CAM, Captum) com suporte tanto em GPUs NVIDIA quanto em Apple Silicon (MPS), já que a equipe usa máquinas diferentes.

## Decisão

Adotar **Python 3.12** com **PyTorch**, **torchvision** e **timm** para modelagem, **pydicom/pylibjpeg/OpenCV** para leitura e pré-processamento de imagens médicas, e priorizar a família **ConvNeXt** (`convnext_tiny`) como arquitetura principal de classificação binária (câncer × não câncer), mantendo espaço para comparações com backbones pré-treinados (como DINOv2 e RAD-DINO).

## Consequências

**Pontos positivos:**
- Ecossistema maduro para visão computacional médica e explicabilidade (Captum, pytorch-grad-cam, timm).
- PyTorch oferece suporte nativo a CUDA e MPS, permitindo desenvolvimento local e treino em diferentes máquinas do grupo.
- `timm` permite trocar backbones por configuração com interface uniforme.
- `convnext_tiny` entregou bom equilíbrio entre custo de memória e desempenho em mamografia de alta resolução.

**Pontos negativos:**
- Dependências de decodificação DICOM (JPEG Lossless / JPEG 2000) exigem pacotes adicionais (`pylibjpeg`, `gdcm`) que aumentam o tempo de instalação.
- Algumas operações em MPS têm comportamento ligeiramente diferente de CUDA e precisam ser validadas nos testes.
