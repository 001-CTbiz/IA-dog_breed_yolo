# Dog Breed Recognition with YOLOv8 (Classification)

Projeto completo para treinar um modelo de classificação de raças de cães usando YOLOv8-CLS com Transfer Learning e exportação para mobile. Inclui sistema avançado de configurações, pipeline automatizado e suporte para comparação com outros frameworks (Keras/TensorFlow).

## 🎯 Características Principais

- **Dataset**: Stanford Dogs (120 raças, 20k+ imagens)
- **Framework**: Ultralytics YOLOv8 Classification
- **Arquitetura**: Transfer Learning com modelos pré-treinados
- **Mobile Export**: CoreML (iOS), ONNX/TorchScript (Android)
- **Sistema de Cenários**: 5 configurações predefinidas para diferentes necessidades
- **Pipeline Automatizado**: Scripts completos para todo o workflow
- **Comparação**: Configurações equivalentes para benchmark com Keras/TensorFlow

## 🏗️ Estrutura do Projeto

```
yolo/
├── src/                           # Código fonte (76.9KB)
│   ├── __init__.py               # Inicializador do pacote
│   ├── config_loader.py          # Sistema de configurações (5.4KB)
│   ├── prepare_dataset.py        # Preparação do dataset (11.5KB)
│   ├── train_cls.py              # Treinamento YOLOv8 (13.9KB)
│   ├── infer.py                  # Inferência (14.8KB)
│   └── export_mobile.py          # Exportação mobile (18.3KB)
├── data/                         # Dataset organizado
│   ├── train/                    # 120 classes, ~20k imagens
│   ├── val/                      # Validação (criado automaticamente)
│   ├── test/                     # Teste (criado automaticamente)
│   ├── dataset.yaml              # Configuração YOLOv8
│   └── dataset_stats.json        # Estatísticas do split
├── runs/classify/                # Resultados dos treinamentos
├── exports/                      # Modelos exportados
│   ├── coreml/                   # iOS CoreML
│   ├── onnx/                     # Android ONNX
│   └── torchscript/              # Android PyTorch Mobile
├── training_config.json          # Cenários de treinamento
├── requirements.txt              # Dependências
├── .cursorrules                  # Regras Cursor IDE
├── .mcp.json                     # Configuração MCP
└── demo_pipeline.py              # Demonstração do pipeline
```

## 🛠️ Setup e Instalação

### Pré-requisitos
- Python 3.10–3.12 recomendado (evitar Python 3.13)
- macOS (MPS), GPU CUDA ou CPU
- ~2GB espaço livre para dataset e modelos

### Instalação

```bash
# 1. Navegar para o diretório do projeto
cd "/Users/ceogrouppra/projects/IA/IA-dog_breed/deepLearning/yolo"

# 2. Criar ambiente virtual (recomendado)
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux
# ou
.venv\Scripts\activate     # Windows

# 3. Atualizar pip e instalar dependências
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Nota Importante**: O `requirements.txt` fixa `ultralytics>=8.2.0,<8.3.0` para evitar regressões conhecidas na validação final em versões 8.3.x.

## 🎯 Sistema de Cenários de Treinamento

O projeto inclui um sistema avançado de configurações que permite diferentes cenários de treinamento, facilitando comparações e otimizações:

### Cenários Disponíveis

| Cenário | Modelo | Épocas | Batch | Img Size | Acurácia Esperada | Uso |
|---------|--------|--------|-------|----------|-------------------|-----|
| `mvp_test` | yolov8n | 5 | 16 | 128 | 70% | Desenvolvimento rápido |
| `fast_test` | yolov8n | 15 | 16 | 128 | 75% | Testes e debug |
| `balanced` | yolov8n | 30 | 32 | 224 | 88% | **Recomendado para produção** |
| `high_accuracy` | yolov8s | 50 | 32 | 224 | 92% | Máxima acurácia |
| `production` | yolov8m | 100 | 64 | 224 | 95% | Dataset completo |

### Comandos do Sistema de Configuração

```bash
# Listar todos os cenários disponíveis
python3 -m src.config_loader --list

# Ver detalhes de um cenário específico
python3 -m src.config_loader --scenario balanced

# Ver comparação com Keras/TensorFlow
python3 -m src.config_loader --scenario balanced
```

## 📊 Preparação do Dataset

### 1. Verificar Estrutura Atual
```bash
# Demonstração completa do pipeline
python3 demo_pipeline.py
```

### 2. Preparar Split Train/Val/Test

```bash
# Dry-run (apenas mostra o que seria feito)
python3 -m src.prepare_dataset --data-root data --val-split 0.1 --test-split 0.1

# Para desenvolvimento rápido (limite de imagens por classe)
python3 -m src.prepare_dataset --data-root data --max-images 50 --apply

# Aplicar split completo (produção)
python3 -m src.prepare_dataset --data-root data --apply
```

### Parâmetros Disponíveis
- `--val-split`: Proporção para validação (padrão: 0.1)
- `--test-split`: Proporção para teste (padrão: 0.1)  
- `--max-images`: Limite de imagens por classe
- `--min-images`: Mínimo de imagens para validação (padrão: 10)
- `--seed`: Seed para reprodutibilidade (padrão: 42)
- `--apply`: Aplica as mudanças (sem essa flag é dry-run)

## 🚀 Treinamento YOLOv8

### Método Recomendado: Usando Cenários

```bash
# Treinamento rápido para testes
python3 -m src.train_cls --scenario fast_test --device cpu

# Treinamento balanceado (RECOMENDADO)
python3 -m src.train_cls --scenario balanced --device auto

# Máxima acurácia
python3 -m src.train_cls --scenario high_accuracy --device auto

# Produção com dataset completo
python3 -m src.train_cls --scenario production --device auto
```

### Método Tradicional: Parâmetros Manuais

```bash
# Treinamento customizado
python3 -m src.train_cls \
  --data-root data \
  --model yolov8n-cls.pt \
  --epochs 30 \
  --batch 32 \
  --imgsz 224 \
  --device auto \
  --patience 10
```

### Configurações de Device
- `--device auto`: Detecta automaticamente (MPS/CUDA/CPU)
- `--device cpu`: Força uso de CPU
- `--device mps`: Apple Silicon (M1/M2/M3/M4)
- `--device cuda`: NVIDIA GPU

### Saídas do Treinamento
- **Modelo treinado**: `runs/classify/train*/weights/best.pt`
- **Logs**: `runs/classify/train*/`
- **Configuração salva**: `runs/classify/train*/training_config.json`
- **Gráficos**: `runs/classify/train*/plots/`

> **Nota**: O script trata exceções na validação final mantendo os pesos salvos.

## 🔍 Inferência e Predição

### Inferência em Imagem Única
```bash
# Predição básica
python3 -m src.infer --weights runs/classify/train/weights/best.pt --image dog.jpg

# Top 3 predições com threshold
python3 -m src.infer \
  --weights runs/classify/train/weights/best.pt \
  --image dog.jpg \
  --topk 3 \
  --conf 0.5
```

### Inferência em Lote
```bash
# Processar diretório inteiro
python3 -m src.infer \
  --weights runs/classify/train/weights/best.pt \
  --directory test_images/ \
  --output results.json

# Múltiplas imagens específicas
python3 -m src.infer \
  --weights runs/classify/train/weights/best.pt \
  --batch image1.jpg image2.jpg image3.jpg
```

### Parâmetros de Inferência
- `--topk`: Número de predições (padrão: 5)
- `--conf`: Threshold de confiança (padrão: 0.0)
- `--device`: Device para inferência (auto/cpu/mps/cuda)
- `--output`: Salvar resultados em JSON
- `--show-all`: Mostrar todas as predições

## 📱 Exportação para Mobile

### Exportar Todos os Formatos (Recomendado)
```bash
# Export automático para iOS e Android
python3 -m src.export_mobile --weights runs/classify/train/weights/best.pt

# Com otimizações personalizadas
python3 -m src.export_mobile \
  --weights runs/classify/train/weights/best.pt \
  --imgsz 224 \
  --half \
  --save-summary
```

### Exportar Formatos Específicos
```bash
# Apenas iOS (CoreML)
python3 -m src.export_mobile --weights best.pt --formats coreml

# Apenas Android (ONNX + TorchScript)
python3 -m src.export_mobile --weights best.pt --formats onnx torchscript

# Com diretório customizado
python3 -m src.export_mobile \
  --weights best.pt \
  --formats coreml onnx \
  --output-dir my_exports/
```

### Formatos de Saída
- **CoreML**: `exports/coreml/best.mlmodel` (iOS - Swift/Objective-C)
- **ONNX**: `exports/onnx/best.onnx` (Android - ONNX Runtime)
- **TorchScript**: `exports/torchscript/best.torchscript` (Android - PyTorch Mobile)

### Otimizações Disponíveis
- `--half`: Precisão FP16 (menor tamanho)
- `--int8`: Quantização INT8 (CoreML)
- `--dynamic`: Shapes dinâmicos (ONNX)
- `--opset`: Versão ONNX opset (padrão: 12)

## 📊 Comparação Keras vs YOLOv8

Este projeto foi desenvolvido para permitir comparação direta com implementações Keras/TensorFlow:

### Equivalências de Parâmetros

| Keras/TensorFlow | YOLOv8 | Observações |
|------------------|--------|-------------|
| `learning_rate` | `lr0` | YOLOv8 usa scheduler automático |
| `model_type` | `model` | yolov8n-cls.pt, yolov8s-cls.pt, etc. |
| `img_size` | `imgsz` | Mantém 224 para consistência mobile |
| `batch_size` | `batch` | Valores similares |
| `early_stopping_patience` | `patience` | Funcionalidade idêntica |

### Cenários Equivalentes

```bash
# Equivalente ao seu cenário "balanced" do Keras
python3 -m src.train_cls --scenario balanced

# Equivalente ao seu cenário "fast_test" do Keras  
python3 -m src.train_cls --scenario fast_test

# Para benchmark completo
python3 -m src.train_cls --scenario production
```

## 🛠️ Workflow Completo

### Pipeline Recomendado

```bash
# 1. Verificar sistema
python3 demo_pipeline.py

# 2. Preparar dataset
python3 -m src.prepare_dataset --data-root data --apply

# 3. Treinamento
python3 -m src.train_cls --scenario balanced

# 4. Inferência de teste
python3 -m src.infer --weights runs/classify/train/weights/best.pt --image test_image.jpg

# 5. Export para mobile
python3 -m src.export_mobile --weights runs/classify/train/weights/best.pt
```

## 🔧 Solução de Problemas

### Problemas Comuns

1. **Erro de CUDA**: Use `--device cpu` ou `--device mps` (Apple Silicon)
2. **Memória insuficiente**: Reduza `--batch` ou use `--imgsz 128`
3. **Dataset não encontrado**: Execute `prepare_dataset.py` primeiro
4. **Ultralytics não instalado**: `pip install ultralytics==8.2.103`

### Logs e Debug

```bash
# Ver configuração específica
python3 -m src.config_loader --scenario balanced

# Verificar estrutura do dataset
python3 -m src.prepare_dataset --data-root data

# Dry-run sem mudanças
python3 -m src.prepare_dataset --data-root data --max-images 10
```

## 📱 Integração Mobile

### iOS (CoreML)
```swift
// Usar o arquivo .mlmodel gerado
import CoreML
import Vision

let model = try YourDogBreedModel(configuration: MLModelConfiguration())
```

### Android (ONNX Runtime)
```kotlin
// Usar o arquivo .onnx gerado
implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.16.0'
```

### Android (PyTorch Mobile)
```kotlin
// Usar o arquivo .torchscript gerado
implementation 'org.pytorch:pytorch_android:1.13.1'
```

> **Dica**: Consulte o arquivo `MOBILE_INTEGRATION.md` para exemplos detalhados de integração.

## 📈 Observações Importantes

- **Modelos**: `yolov8n-cls.pt` (leve/rápido) vs `yolov8s-cls.pt` (mais preciso)
- **Mobile First**: Sempre use `imgsz=224` para consistência mobile
- **Early Stopping**: `patience=10` evita overfitting
- **Reprodutibilidade**: `seed=42` garante resultados consistentes
- **Formato**: Este projeto usa **classificação** (não detecção de objetos)

## 🎯 Status e Estatísticas

### Pipeline Implementado
- ✅ **Dataset Preparation**: 11.5KB de código
- ✅ **Configuration System**: 5.4KB de código  
- ✅ **Training Module**: 13.9KB de código
- ✅ **Inference Module**: 14.8KB de código
- ✅ **Mobile Export**: 18.3KB de código
- ✅ **Total**: 76.9KB de código Python

### Dataset Atual
- **120 classes** de raças de cães
- **~20,000 imagens** no dataset completo
- **Split aplicado**: 80% train / 10% val / 10% test
- **Formato**: JPG, organizadas por pastas

🚀 **Pipeline completo e pronto para produção!**



## 📜 Licença
Este projeto é licenciado sob os termos da **GNU Affero General Public License v3.0 (AGPL-3.0)**.  
Veja o arquivo [LICENSE](./LICENSE.txt) para mais detalhes.

## 👨‍💻 Autor

**Jonas Santos da Silva**  
CEO | CONTADOR | Desenv. de Software | Pesquisador em IA  
[linkedin.com/in/jonas-ceo](https://linkedin.com/in/jonas-ceo)

## 🙏 Agradecimentos

- Yolo/YOLOv8 pelo framework
- Stanford Dogs Dataset pelos dados
- Comunidade de deep learning
- Contribuidores e testadores do projeto 