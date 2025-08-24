"""
Script para preparar o dataset Stanford Dogs para treinamento YOLOv8
Organiza as imagens em splits train/val/test mantendo a estrutura por classes
"""

import os
import shutil
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter
import json

def count_images_per_class(data_dir: Path) -> Dict[str, int]:
    """
    Conta o número de imagens por classe
    
    Args:
        data_dir: Diretório contendo as classes
        
    Returns:
        Dicionário {classe: número_de_imagens}
    """
    class_counts = {}
    
    for class_dir in data_dir.iterdir():
        if class_dir.is_dir():
            # Conta arquivos de imagem
            image_files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.png"))
            class_counts[class_dir.name] = len(image_files)
    
    return class_counts

def validate_dataset(data_dir: Path, min_images: int = 10) -> Tuple[bool, List[str]]:
    """
    Valida se o dataset tem imagens suficientes por classe
    
    Args:
        data_dir: Diretório do dataset
        min_images: Número mínimo de imagens por classe
        
    Returns:
        (is_valid, classes_with_few_images)
    """
    class_counts = count_images_per_class(data_dir)
    classes_with_few_images = [
        f"{cls}: {count} imagens" 
        for cls, count in class_counts.items() 
        if count < min_images
    ]
    
    return len(classes_with_few_images) == 0, classes_with_few_images

def create_split_dirs(base_dir: Path) -> None:
    """
    Cria os diretórios para train/val/test se não existirem
    
    Args:
        base_dir: Diretório base do dataset
    """
    for split in ['train', 'val', 'test']:
        split_dir = base_dir / split
        split_dir.mkdir(exist_ok=True)

def split_class_images(
    class_dir: Path, 
    output_dirs: Dict[str, Path], 
    val_split: float, 
    test_split: float, 
    seed: int,
    max_images_per_class: int = None,
    dry_run: bool = True
) -> Dict[str, int]:
    """
    Divide as imagens de uma classe entre train/val/test
    
    Args:
        class_dir: Diretório da classe
        output_dirs: Dicionário com os diretórios de saída {split: path}
        val_split: Proporção para validação
        test_split: Proporção para teste
        seed: Seed para reprodutibilidade
        max_images_per_class: Limite máximo de imagens por classe
        dry_run: Se True, apenas simula as operações
        
    Returns:
        Dicionário com contagens {split: count}
    """
    # Lista todas as imagens
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    all_images = []
    for ext in image_extensions:
        all_images.extend(list(class_dir.glob(ext)))
    
    if not all_images:
        print(f"⚠️  Nenhuma imagem encontrada em {class_dir.name}")
        return {'train': 0, 'val': 0, 'test': 0}
    
    # Limita o número de imagens se especificado
    if max_images_per_class and len(all_images) > max_images_per_class:
        random.seed(seed)
        all_images = random.sample(all_images, max_images_per_class)
    
    # Embaralha as imagens
    random.seed(seed)
    random.shuffle(all_images)
    
    # Calcula os splits
    total_images = len(all_images)
    test_count = max(1, int(total_images * test_split)) if total_images > 2 else 0
    val_count = max(1, int(total_images * val_split)) if total_images > 1 else 0
    train_count = total_images - test_count - val_count
    
    # Ajusta se não há imagens suficientes
    if train_count < 1 and total_images > 0:
        train_count = 1
        val_count = max(0, total_images - 1)
        test_count = 0
    
    # Divide as imagens
    splits = {
        'test': all_images[:test_count],
        'val': all_images[test_count:test_count + val_count],
        'train': all_images[test_count + val_count:]
    }
    
    # Cria diretórios de classe nos splits
    for split_name, split_dir in output_dirs.items():
        class_output_dir = split_dir / class_dir.name
        if not dry_run:
            class_output_dir.mkdir(exist_ok=True)
    
    # Move/copia as imagens
    counts = {}
    for split_name, images in splits.items():
        if split_name in output_dirs:
            target_dir = output_dirs[split_name] / class_dir.name
            
            if not dry_run:
                for img_path in images:
                    target_path = target_dir / img_path.name
                    if split_name == 'train':
                        # Para train, não precisa mover/copiar se já está no lugar certo
                        if img_path.parent != target_dir:
                            shutil.copy2(img_path, target_path)
                    else:
                        # Move para val/test
                        shutil.move(str(img_path), str(target_path))
            
            counts[split_name] = len(images)
        else:
            counts[split_name] = len(images)
    
    return counts

def prepare_dataset(
    data_root: str,
    val_split: float = 0.1,
    test_split: float = 0.1,
    seed: int = 42,
    max_images_per_class: int = None,
    min_images_per_class: int = 10,
    dry_run: bool = True
) -> None:
    """
    Prepara o dataset dividindo em train/val/test
    
    Args:
        data_root: Diretório raiz do dataset
        val_split: Proporção para validação (0.1 = 10%)
        test_split: Proporção para teste (0.1 = 10%)
        seed: Seed para reprodutibilidade
        max_images_per_class: Limite máximo de imagens por classe
        min_images_per_class: Mínimo de imagens por classe
        dry_run: Se True, apenas simula as operações
    """
    data_root = Path(data_root)
    train_dir = data_root / "train"
    
    print(f"🔍 Analisando dataset em: {train_dir}")
    
    # Valida o dataset
    is_valid, problematic_classes = validate_dataset(train_dir, min_images_per_class)
    
    if not is_valid:
        print(f"⚠️  Classes com poucas imagens (< {min_images_per_class}):")
        for cls_info in problematic_classes[:10]:  # Mostra apenas as primeiras 10
            print(f"   • {cls_info}")
        if len(problematic_classes) > 10:
            print(f"   ... e mais {len(problematic_classes) - 10} classes")
        
        if not dry_run:
            response = input("Continuar mesmo assim? (y/N): ")
            if response.lower() != 'y':
                print("❌ Operação cancelada")
                return
    
    # Cria diretórios de saída
    output_dirs = {
        'train': train_dir,  # Mantém no mesmo local
        'val': data_root / "val",
        'test': data_root / "test"
    }
    
    if not dry_run:
        create_split_dirs(data_root)
    
    # Processa cada classe
    class_counts = count_images_per_class(train_dir)
    total_classes = len(class_counts)
    total_stats = {'train': 0, 'val': 0, 'test': 0}
    
    print(f"\n📊 Processando {total_classes} classes...")
    print(f"📐 Split: {(1-val_split-test_split)*100:.0f}% train, {val_split*100:.0f}% val, {test_split*100:.0f}% test")
    
    if dry_run:
        print("🧪 MODO DRY-RUN (nenhum arquivo será movido)")
    
    print("\n" + "="*60)
    
    for i, (class_name, img_count) in enumerate(class_counts.items(), 1):
        class_dir = train_dir / class_name
        
        # Aplica limite de imagens se especificado
        effective_count = min(img_count, max_images_per_class) if max_images_per_class else img_count
        
        splits = split_class_images(
            class_dir, output_dirs, val_split, test_split, seed, 
            max_images_per_class, dry_run
        )
        
        # Atualiza estatísticas
        for split, count in splits.items():
            total_stats[split] += count
        
        # Progress
        if i % 20 == 0 or i == total_classes:
            print(f"Processado: {i}/{total_classes} classes")
    
    # Relatório final
    print("\n" + "="*60)
    print("📋 RELATÓRIO FINAL")
    print("="*60)
    print(f"Total de classes: {total_classes}")
    print(f"Total de imagens:")
    for split, count in total_stats.items():
        percentage = (count / sum(total_stats.values())) * 100
        print(f"  • {split.capitalize()}: {count:,} imagens ({percentage:.1f}%)")
    
    print(f"\n📁 Estrutura criada:")
    for split, split_dir in output_dirs.items():
        print(f"  • {split_dir}")
    
    if dry_run:
        print(f"\n✅ Dry-run concluído! Para aplicar as mudanças, use --apply")
    else:
        print(f"\n✅ Dataset preparado com sucesso!")
        
        # Salva estatísticas
        stats_file = data_root / "dataset_stats.json"
        stats = {
            "total_classes": total_classes,
            "splits": total_stats,
            "config": {
                "val_split": val_split,
                "test_split": test_split,
                "seed": seed,
                "max_images_per_class": max_images_per_class,
                "min_images_per_class": min_images_per_class
            }
        }
        
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        print(f"📊 Estatísticas salvas em: {stats_file}")

def main():
    """Função principal CLI"""
    parser = argparse.ArgumentParser(
        description="Prepara dataset Stanford Dogs para YOLOv8",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:

  # Dry-run (padrão - apenas mostra o que seria feito)
  python -m src.prepare_dataset --data-root data

  # Aplicar as mudanças
  python -m src.prepare_dataset --data-root data --apply

  # Usar menos imagens por classe para teste rápido
  python -m src.prepare_dataset --data-root data --max-images 50 --apply

  # Split personalizado (80/15/5)
  python -m src.prepare_dataset --data-root data --val-split 0.15 --test-split 0.05 --apply
        """
    )
    
    parser.add_argument("--data-root", type=str, required=True,
                       help="Diretório raiz do dataset")
    parser.add_argument("--val-split", type=float, default=0.1,
                       help="Proporção para validação (padrão: 0.1)")
    parser.add_argument("--test-split", type=float, default=0.1,
                       help="Proporção para teste (padrão: 0.1)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Seed para reprodutibilidade (padrão: 42)")
    parser.add_argument("--max-images", type=int, default=None,
                       help="Máximo de imagens por classe (padrão: todas)")
    parser.add_argument("--min-images", type=int, default=10,
                       help="Mínimo de imagens por classe para validação (padrão: 10)")
    parser.add_argument("--apply", action="store_true",
                       help="Aplicar as mudanças (padrão: dry-run)")
    
    args = parser.parse_args()
    
    # Validações
    if args.val_split + args.test_split >= 1.0:
        print("❌ Erro: val_split + test_split deve ser < 1.0")
        return
    
    if not Path(args.data_root).exists():
        print(f"❌ Erro: Diretório não encontrado: {args.data_root}")
        return
    
    try:
        prepare_dataset(
            data_root=args.data_root,
            val_split=args.val_split,
            test_split=args.test_split,
            seed=args.seed,
            max_images_per_class=args.max_images,
            min_images_per_class=args.min_images,
            dry_run=not args.apply
        )
    except Exception as e:
        print(f"❌ Erro durante processamento: {e}")
        raise

if __name__ == "__main__":
    main()
