#!/usr/bin/env python3
"""
Script de debug para identificar problema com nomes de classes na exportação
"""

import sys
from pathlib import Path

try:
    from ultralytics import YOLO
    import torch
except ImportError as e:
    print(f"❌ Erro de importação: {e}")
    sys.exit(1)

def debug_model_loading(weights_path: str):
    """Debug do carregamento do modelo"""
    print(f"🔍 Debug: Carregando modelo {weights_path}")
    
    try:
        # Carrega o modelo
        model = YOLO(str(weights_path))
        print(f"✅ Modelo carregado com sucesso")
        
        # Verifica atributos
        print(f"📊 Tipo do modelo: {type(model)}")
        print(f"🔧 Device: {model.device}")
        
        # Verifica nomes das classes
        if hasattr(model, 'names'):
            print(f"📝 Nomes das classes: {len(model.names)} classes")
            print(f"🔍 Primeiros 5 nomes: {list(model.names.values())[:5]}")
            
            # Verifica se há nomes problemáticos
            problematic_names = []
            for i, name in model.names.items():
                if not isinstance(name, str) or len(name) == 0:
                    problematic_names.append((i, name))
                elif any(char in name for char in ['/', '\\', ':', '*', '?', '"', '<', '>', '|']):
                    problematic_names.append((i, name))
            
            if problematic_names:
                print(f"⚠️ Nomes problemáticos encontrados: {problematic_names[:5]}")
            else:
                print(f"✅ Todos os nomes parecem válidos")
                
        else:
            print(f"❌ Modelo não tem atributo 'names'")
            
        # Tenta acessar nomes das classes
        try:
            names_list = list(model.names.values())
            print(f"✅ Lista de nomes acessada: {len(names_list)} elementos")
        except Exception as e:
            print(f"❌ Erro ao acessar nomes: {e}")
            
    except Exception as e:
        print(f"❌ Erro ao carregar modelo: {e}")
        import traceback
        traceback.print_exc()

def main():
    weights_path = "runs/classify/high_accuracy/weights/best.pt"
    
    if not Path(weights_path).exists():
        print(f"❌ Arquivo não encontrado: {weights_path}")
        return
    
    debug_model_loading(weights_path)

if __name__ == "__main__":
    main()
