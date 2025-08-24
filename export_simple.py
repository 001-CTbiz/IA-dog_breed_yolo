#!/usr/bin/env python3
"""
Script simples para exportar modelo YOLOv8 para CoreML
Contorna o problema dos nomes das classes
"""

import sys
from pathlib import Path

try:
    from ultralytics import YOLO
    import torch
except ImportError as e:
    print(f"❌ Erro de importação: {e}")
    sys.exit(1)

def export_coreml_simple(weights_path: str, output_dir: str = "exports/coreml"):
    """Exporta modelo para CoreML de forma simples"""
    
    print(f"🚀 Exportação simples para CoreML")
    print(f"📁 Modelo: {weights_path}")
    print(f"📁 Saída: {output_dir}")
    
    try:
        # Cria diretório de saída
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Carrega modelo
        print(f"🤖 Carregando modelo...")
        model = YOLO(str(weights_path))
        print(f"✅ Modelo carregado")
        
        # Corrige nomes das classes antes da exportação
        print(f"🔧 Corrigindo nomes das classes...")
        
        # Acessa diretamente o modelo interno para evitar o erro
        if hasattr(model, 'model') and hasattr(model.model, 'names'):
            # Lê nomes limpos do dataset
            dataset_path = Path("data/train")
            if dataset_path.exists():
                clean_names = sorted([d.name for d in dataset_path.iterdir() if d.is_dir()])
                
                if len(clean_names) == len(model.model.names):
                    print(f"📝 Substituindo {len(clean_names)} nomes de classes...")
                    
                    # Substitui nomes diretamente no modelo interno
                    for i, clean_name in enumerate(clean_names):
                        if i < len(model.model.names):
                            model.model.names[i] = clean_name
                    
                    print(f"✅ Nomes das classes corrigidos")
                    print(f"📝 Exemplo: {list(model.model.names.values())[:5]}")
                else:
                    print(f"⚠️ Número de classes não confere: {len(clean_names)} vs {len(model.model.names)}")
            else:
                print(f"⚠️ Dataset não encontrado")
        else:
            print(f"⚠️ Modelo interno não tem atributo 'names'")
        
        # Exporta para CoreML
        print(f"🍎 Exportando para CoreML...")
        exported_path = model.export(
            format='coreml',
            imgsz=224,
            half=True,  # FP16 para melhor performance
            nms=False
        )
        
        # Move para diretório de saída
        exported_path = Path(exported_path)
        final_path = output_path / exported_path.name
        
        if exported_path != final_path:
            if final_path.exists():
                final_path.unlink()
            exported_path.rename(final_path)
        
        print(f"✅ CoreML exportado com sucesso!")
        print(f"📁 Arquivo: {final_path}")
        
        # Informações do arquivo
        file_size = final_path.stat().st_size / (1024 * 1024)  # MB
        print(f"📊 Tamanho: {file_size:.1f} MB")
        
        return str(final_path)
        
    except Exception as e:
        print(f"❌ Erro na exportação: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    weights_path = "runs/classify/high_accuracy/weights/best.pt"
    
    if not Path(weights_path).exists():
        print(f"❌ Arquivo não encontrado: {weights_path}")
        return
    
    print(f"🎯 Iniciando exportação simples...")
    result = export_coreml_simple(weights_path)
    
    if result:
        print(f"\n🎉 Exportação concluída com sucesso!")
        print(f"📱 Modelo CoreML disponível em: {result}")
        print(f"🚀 Pronto para integração iOS!")
    else:
        print(f"\n❌ Exportação falhou")

if __name__ == "__main__":
    main()
