"""
Script para treinamento de classificação de raças de cães com YOLOv8
Suporta configurações de cenários e treinamento tradicional via argumentos
"""

import os
import argparse
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import json
from datetime import datetime

try:
    from ultralytics import YOLO
    from ultralytics.utils import checks
except ImportError:
    print("❌ Erro: ultralytics não está instalado.")
    print("Execute: pip install ultralytics>=8.2.0,<8.3.0")
    sys.exit(1)

from .config_loader import YOLOConfigLoader


def check_dataset_structure(data_root: Path) -> bool:
    """
    Verifica se a estrutura do dataset está correta para YOLOv8
    
    Args:
        data_root: Diretório raiz do dataset
        
    Returns:
        True se a estrutura estiver correta
    """
    required_dirs = ['train']
    optional_dirs = ['val', 'test']
    
    print(f"🔍 Verificando estrutura do dataset em: {data_root}")
    
    # Verifica diretórios obrigatórios
    for dir_name in required_dirs:
        dir_path = data_root / dir_name
        if not dir_path.exists():
            print(f"❌ Diretório obrigatório não encontrado: {dir_path}")
            return False
        
        # Verifica se tem classes (subdiretórios)
        class_dirs = [d for d in dir_path.iterdir() if d.is_dir()]
        if not class_dirs:
            print(f"❌ Nenhuma classe encontrada em: {dir_path}")
            return False
        
        print(f"✅ {dir_name}: {len(class_dirs)} classes encontradas")
    
    # Verifica diretórios opcionais
    for dir_name in optional_dirs:
        dir_path = data_root / dir_name
        if dir_path.exists():
            class_dirs = [d for d in dir_path.iterdir() if d.is_dir()]
            print(f"✅ {dir_name}: {len(class_dirs)} classes encontradas")
        else:
            print(f"⚠️  {dir_name}: não encontrado (opcional)")
    
    return True

def count_total_images(data_root: Path) -> Dict[str, int]:
    """
    Conta o total de imagens por split
    
    Args:
        data_root: Diretório raiz do dataset
        
    Returns:
        Dicionário {split: total_images}
    """
    splits = ['train', 'val', 'test']
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    counts = {}
    
    for split in splits:
        split_dir = data_root / split
        if split_dir.exists():
            total = 0
            for ext in image_extensions:
                total += len(list(split_dir.rglob(ext)))
            counts[split] = total
        else:
            counts[split] = 0
    
    return counts



def load_training_config(scenario_name: Optional[str] = None, config_file: str = "training_config.json") -> Dict[str, Any]:
    """
    Carrega configuração de treinamento
    
    Args:
        scenario_name: Nome do cenário ou None para config padrão
        config_file: Caminho do arquivo de configuração
        
    Returns:
        Dicionário com configurações
    """
    if scenario_name:
        try:
            loader = YOLOConfigLoader(config_file)
            config = loader.get_scenario(scenario_name)
            print(f"🎯 Usando cenário: {scenario_name}")
            print(f"📝 Descrição: {config.get('description', 'N/A')}")
            return config
        except Exception as e:
            print(f"❌ Erro ao carregar cenário '{scenario_name}': {e}")
            print("💡 Use 'python -m src.config_loader --list' para ver cenários disponíveis")
            sys.exit(1)
    else:
        return {}

def train_yolo_classifier(
    data_root: str,
    model: str = "yolov8n-cls.pt",
    epochs: int = 30,
    batch: int = 32,
    imgsz: int = 224,
    lr0: float = 0.01,
    patience: int = 10,
    save_period: int = 5,
    project: str = "runs/classify",
    name: str = "train",
    device: str = "auto",
    workers: int = 4,
    cache: bool = False,
    amp: bool = True,
    scenario_name: Optional[str] = None,
    resume: bool = False,
    **kwargs
) -> str:
    """
    Treina modelo YOLOv8 para classificação
    
    Args:
        data_root: Diretório raiz do dataset
        model: Modelo base (yolov8n-cls.pt, yolov8s-cls.pt, etc.)
        epochs: Número de épocas
        batch: Tamanho do batch
        imgsz: Tamanho da imagem
        lr0: Learning rate inicial
        patience: Patience para early stopping
        save_period: Frequência para salvar checkpoints
        project: Diretório do projeto
        name: Nome do experimento
        device: Device (auto, cpu, cuda, mps)
        workers: Número de workers
        cache: Usar cache do dataset
        amp: Automatic Mixed Precision
        scenario_name: Nome do cenário de configuração
        resume: Retomar treinamento anterior
        
    Returns:
        Caminho para o melhor modelo treinado
    """
    data_root = Path(data_root)
    
    # Verifica estrutura do dataset
    if not check_dataset_structure(data_root):
        raise ValueError("Estrutura do dataset inválida")
    
    # Conta imagens
    image_counts = count_total_images(data_root)
    total_images = sum(image_counts.values())
    
    print(f"\n📊 Estatísticas do Dataset:")
    print("=" * 40)
    for split, count in image_counts.items():
        if count > 0:
            percentage = (count / total_images) * 100
            print(f"  • {split.capitalize()}: {count:,} imagens ({percentage:.1f}%)")
    print(f"  • Total: {total_images:,} imagens")
    
    # Para YOLOv8 classificação, podemos usar diretamente o path do dataset
    # sem necessidade de arquivo YAML (formato mais simples)
    dataset_path = data_root.absolute()
    
    # Carrega modelo
    print(f"\n🤖 Carregando modelo: {model}")
    try:
        yolo_model = YOLO(model)
        print(f"✅ Modelo carregado com sucesso")
    except Exception as e:
        print(f"❌ Erro ao carregar modelo: {e}")
        raise
    
    # Configurações de treinamento
    train_args = {
        'data': str(dataset_path),
        'epochs': epochs,
        'batch': batch,
        'imgsz': imgsz,
        'lr0': lr0,
        'patience': patience,
        'save_period': save_period,
        'project': project,
        'name': name,
        'device': device,
        'workers': workers,
        'cache': cache,
        'amp': amp,
        'resume': resume,
        **kwargs
    }
    
    # Remove argumentos None
    train_args = {k: v for k, v in train_args.items() if v is not None}
    
    print(f"\n🚀 Iniciando treinamento...")
    print("=" * 40)
    print(f"📋 Configurações:")
    for key, value in train_args.items():
        print(f"  • {key}: {value}")
    
    if scenario_name:
        print(f"🎯 Cenário: {scenario_name}")
    
    print("=" * 40)
    
    try:
        # Inicia treinamento
        results = yolo_model.train(**train_args)
        
        # Caminho para o melhor modelo
        best_model_path = Path(project) / name / "weights" / "best.pt"
        
        print(f"\n✅ Treinamento concluído!")
        print(f"🏆 Melhor modelo salvo em: {best_model_path}")
        
        # Salva configurações usadas
        config_file = Path(project) / name / "training_config.json"
        config_data = {
            "scenario": scenario_name,
            "args": train_args,
            "dataset_stats": image_counts,
            "model_path": str(best_model_path),
            "timestamp": datetime.now().isoformat()
        }
        
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)
        
        print(f"📋 Configurações salvas em: {config_file}")
        
        return str(best_model_path)
        
    except Exception as e:
        print(f"❌ Erro durante treinamento: {e}")
        
        # Verifica se há weights salvos mesmo com erro
        weights_dir = Path(project) / name / "weights"
        if weights_dir.exists():
            saved_weights = list(weights_dir.glob("*.pt"))
            if saved_weights:
                print(f"💾 Weights encontrados mesmo com erro:")
                for weight in saved_weights:
                    print(f"  • {weight}")
                
                best_weight = weights_dir / "best.pt"
                if best_weight.exists():
                    print(f"🏆 Melhor modelo disponível: {best_weight}")
                    return str(best_weight)
        
        raise

def main():
    """Função principal CLI"""
    parser = argparse.ArgumentParser(
        description="Treinamento YOLOv8 para classificação de raças de cães",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:

  # Usando cenário predefinido
  python -m src.train_cls --scenario balanced

  # Treinamento tradicional
  python -m src.train_cls --data-root data --model yolov8n-cls.pt --epochs 30

  # Teste rápido
  python -m src.train_cls --scenario fast_test

  # Ver cenários disponíveis
  python -m src.config_loader --list
        """
    )
    
    # Argumentos principais
    parser.add_argument("--scenario", type=str,
                       help="Nome do cenário de configuração (balanced, fast_test, etc.)")
    parser.add_argument("--data-root", type=str, default="data",
                       help="Diretório raiz do dataset (padrão: data)")
    
    # Argumentos de modelo
    parser.add_argument("--model", type=str, default="yolov8n-cls.pt",
                       help="Modelo base (padrão: yolov8n-cls.pt)")
    parser.add_argument("--epochs", type=int, default=30,
                       help="Número de épocas (padrão: 30)")
    parser.add_argument("--batch", type=int, default=32,
                       help="Tamanho do batch (padrão: 32)")
    parser.add_argument("--imgsz", type=int, default=224,
                       help="Tamanho da imagem (padrão: 224)")
    parser.add_argument("--lr0", type=float, default=0.01,
                       help="Learning rate inicial (padrão: 0.01)")
    parser.add_argument("--patience", type=int, default=10,
                       help="Patience para early stopping (padrão: 10)")
    
    # Argumentos de sistema
    parser.add_argument("--device", type=str, default="auto",
                       help="Device (auto, cpu, cuda, mps) (padrão: auto)")
    parser.add_argument("--workers", type=int, default=4,
                       help="Número de workers (padrão: 4)")
    parser.add_argument("--project", type=str, default="runs/classify",
                       help="Diretório do projeto (padrão: runs/classify)")
    parser.add_argument("--name", type=str, default="train",
                       help="Nome do experimento (padrão: train)")
    
    # Flags
    parser.add_argument("--cache", action="store_true",
                       help="Usar cache do dataset")
    parser.add_argument("--no-amp", action="store_true",
                       help="Desabilitar Automatic Mixed Precision")
    parser.add_argument("--resume", action="store_true",
                       help="Retomar treinamento anterior")
    
    args = parser.parse_args()
    
    try:
        # Carrega configuração do cenário se especificado
        config = {}
        if args.scenario:
            config = load_training_config(args.scenario)
            # Cenário sobrescreve argumentos CLI, mas CLI pode sobrescrever cenário
            for key, value in config.items():
                if not hasattr(args, key) or getattr(args, key) == parser.get_default(key):
                    setattr(args, key, value)
        
        # Ajusta argumentos
        amp = not args.no_amp
        
        # Verifica se dataset existe
        if not Path(args.data_root).exists():
            print(f"❌ Dataset não encontrado: {args.data_root}")
            print("💡 Execute primeiro: python -m src.prepare_dataset --data-root data --apply")
            sys.exit(1)
        
        # Inicia treinamento
        best_model = train_yolo_classifier(
            data_root=args.data_root,
            model=args.model,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            lr0=args.lr0,
            patience=args.patience,
            project=args.project,
            name=args.name,
            device=args.device,
            workers=args.workers,
            cache=args.cache,
            amp=amp,
            scenario_name=args.scenario,
            resume=args.resume
        )
        
        print(f"\n🎉 Treinamento finalizado com sucesso!")
        print(f"🏆 Melhor modelo: {best_model}")
        print(f"\n💡 Próximos passos:")
        print(f"  • Teste o modelo: python -m src.infer --weights {best_model} --image <caminho_imagem>")
        print(f"  • Export para mobile: python -m src.export_mobile --weights {best_model}")
        
    except KeyboardInterrupt:
        print(f"\n⏹️  Treinamento interrompido pelo usuário")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Erro: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
