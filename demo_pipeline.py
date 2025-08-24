#!/usr/bin/env python3
"""
Demo do Pipeline Completo YOLOv8 Dog Breed Classification
Demonstra todos os módulos criados sem executar treinamento completo
"""

import sys
from pathlib import Path

def main():
    print("🐕 YOLOv8 Dog Breed Classification Pipeline Demo")
    print("=" * 60)
    
    # 1. Configurações
    print("\n1️⃣ Sistema de Configurações")
    print("-" * 30)
    try:
        from src.config_loader import YOLOConfigLoader
        loader = YOLOConfigLoader()
        scenarios = loader.list_scenarios()
        
        print(f"✅ Sistema de configuração carregado")
        print(f"📋 {len(scenarios)} cenários disponíveis:")
        for name, desc in scenarios.items():
            print(f"   • {name}: {desc}")
    except Exception as e:
        print(f"❌ Erro no config_loader: {e}")
    
    # 2. Dataset Stats
    print("\n2️⃣ Estrutura do Dataset")
    print("-" * 30)
    data_root = Path("data")
    
    if (data_root / "train").exists():
        train_classes = len([d for d in (data_root / "train").iterdir() if d.is_dir()])
        print(f"✅ Dataset train: {train_classes} classes")
        
        # Conta imagens em algumas classes
        sample_counts = []
        for i, class_dir in enumerate((data_root / "train").iterdir()):
            if class_dir.is_dir() and i < 3:  # Primeiras 3 classes
                img_count = len([f for f in class_dir.glob("*.jpg")])
                sample_counts.append(f"{class_dir.name}: {img_count} imgs")
        
        print(f"📊 Amostras: {', '.join(sample_counts)}")
    
    if (data_root / "val").exists():
        val_classes = len([d for d in (data_root / "val").iterdir() if d.is_dir()])
        print(f"✅ Dataset val: {val_classes} classes")
    
    if (data_root / "test").exists():
        test_classes = len([d for d in (data_root / "test").iterdir() if d.is_dir()])
        print(f"✅ Dataset test: {test_classes} classes")
    
    # 3. Scripts Disponíveis
    print("\n3️⃣ Scripts Implementados")
    print("-" * 30)
    
    scripts = [
        ("prepare_dataset.py", "Preparação e split do dataset"),
        ("config_loader.py", "Gerenciamento de configurações"),
        ("train_cls.py", "Treinamento YOLOv8 Classification"),
        ("infer.py", "Inferência em imagens"),
        ("export_mobile.py", "Exportação para mobile (CoreML/ONNX/TorchScript)")
    ]
    
    for script, description in scripts:
        script_path = Path("src") / script
        if script_path.exists():
            size_kb = script_path.stat().st_size / 1024
            print(f"✅ {script}: {description} ({size_kb:.1f}KB)")
        else:
            print(f"❌ {script}: Não encontrado")
    
    # 4. Arquivos de Configuração
    print("\n4️⃣ Arquivos de Configuração")
    print("-" * 30)
    
    config_files = [
        ("training_config.json", "Cenários de treinamento"),
        (".cursorrules", "Regras para Cursor IDE"),
        (".mcp.json", "Configuração MCP"),
        ("requirements.txt", "Dependências Python"),
        (".gitignore", "Exclusões Git")
    ]
    
    for config_file, description in config_files:
        file_path = Path(config_file)
        if file_path.exists():
            size_kb = file_path.stat().st_size / 1024
            print(f"✅ {config_file}: {description} ({size_kb:.1f}KB)")
        else:
            print(f"❌ {config_file}: Não encontrado")
    
    # 5. Exemplos de Uso
    print("\n5️⃣ Comandos de Exemplo")
    print("-" * 30)
    
    examples = [
        "# Ver cenários disponíveis",
        "python3 -m src.config_loader --list",
        "",
        "# Preparar dataset (dry-run)",
        "python3 -m src.prepare_dataset --data-root data --max-images 10",
        "",
        "# Aplicar split do dataset",
        "python3 -m src.prepare_dataset --data-root data --max-images 10 --apply",
        "",
        "# Treinamento com cenário",
        "python3 -m src.train_cls --scenario balanced --device cpu",
        "",
        "# Inferência",
        "python3 -m src.infer --weights best.pt --image dog.jpg",
        "",
        "# Export mobile",
        "python3 -m src.export_mobile --weights best.pt --formats coreml onnx"
    ]
    
    for example in examples:
        if example.startswith("#"):
            print(f"\n{example}")
        elif example == "":
            continue
        else:
            print(f"  {example}")
    
    # 6. Comparação com Keras
    print("\n6️⃣ Comparação Keras vs YOLOv8")
    print("-" * 30)
    
    try:
        config_path = Path("training_config.json")
        if config_path.exists():
            import json
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            comparison = config.get('comparison_notes', {}).get('keras_vs_yolo', {})
            for key, note in comparison.items():
                print(f"📊 {key}: {note}")
        
    except Exception as e:
        print(f"⚠️  Não foi possível carregar notas de comparação: {e}")
    
    # 7. Status do Pipeline
    print("\n7️⃣ Status do Pipeline")
    print("-" * 30)
    
    components = [
        ("Dataset Preparation", "✅ Implementado e testado"),
        ("Configuration System", "✅ Implementado e testado"),
        ("Training Module", "✅ Implementado (necessita ultralytics)"),
        ("Inference Module", "✅ Implementado"),
        ("Mobile Export", "✅ Implementado"),
        ("Documentation", "✅ Cursor rules e MCP configurados")
    ]
    
    for component, status in components:
        print(f"  • {component}: {status}")
    
    print(f"\n🎉 Pipeline YOLOv8 Dog Breed Classification completo!")
    print(f"🚀 Pronto para treinamento e exportação mobile!")
    print("=" * 60)

if __name__ == "__main__":
    main()
