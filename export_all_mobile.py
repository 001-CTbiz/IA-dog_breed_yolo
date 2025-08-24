#!/usr/bin/env python3
"""
Script para exportar modelo YOLOv8 para todos os formatos mobile
CoreML (iOS), ONNX (Android), TorchScript (Android PyTorch Mobile)
"""

import sys
from pathlib import Path

try:
    from ultralytics import YOLO
    import torch
except ImportError as e:
    print(f"❌ Erro de importação: {e}")
    sys.exit(1)

def export_all_formats(weights_path: str, output_base: str = "exports"):
    """Exporta modelo para todos os formatos mobile"""
    
    print(f"🚀 Exportação para todos os formatos mobile")
    print(f"📁 Modelo: {weights_path}")
    print(f"📁 Saída base: {output_base}")
    print("=" * 60)
    
    results = {}
    
    try:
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
        
        # 1. CoreML para iOS
        print(f"\n🍎 Exportando para CoreML (iOS)...")
        try:
            coreml_output = Path(f"{output_base}/coreml")
            coreml_output.mkdir(parents=True, exist_ok=True)
            
            exported_path = model.export(
                format='coreml',
                imgsz=224,
                half=True,  # FP16 para melhor performance
                nms=False
            )
            
            # Move para diretório específico
            exported_path = Path(exported_path)
            final_path = coreml_output / exported_path.name
            
            if exported_path != final_path:
                if final_path.exists():
                    final_path.unlink()
                exported_path.rename(final_path)
            
            file_size = final_path.stat().st_size / (1024 * 1024)  # MB
            print(f"✅ CoreML exportado: {final_path}")
            print(f"📊 Tamanho: {file_size:.1f} MB")
            
            results['coreml'] = {
                'path': str(final_path),
                'size_mb': file_size,
                'format': 'CoreML',
                'target': 'iOS'
            }
            
        except Exception as e:
            print(f"❌ Erro na exportação CoreML: {e}")
            results['coreml'] = None
        
        # 2. ONNX para Android
        print(f"\n🤖 Exportando para ONNX (Android)...")
        try:
            onnx_output = Path(f"{output_base}/onnx")
            onnx_output.mkdir(parents=True, exist_ok=True)
            
            exported_path = model.export(
                format='onnx',
                imgsz=224,
                half=True,  # FP16 para melhor performance
                simplify=True,
                opset=12
            )
            
            # Move para diretório específico
            exported_path = Path(exported_path)
            final_path = onnx_output / exported_path.name
            
            if exported_path != final_path:
                if final_path.exists():
                    final_path.unlink()
                exported_path.rename(final_path)
            
            file_size = final_path.stat().st_size / (1024 * 1024)  # MB
            print(f"✅ ONNX exportado: {final_path}")
            print(f"📊 Tamanho: {file_size:.1f} MB")
            
            results['onnx'] = {
                'path': str(final_path),
                'size_mb': file_size,
                'format': 'ONNX',
                'target': 'Android'
            }
            
        except Exception as e:
            print(f"❌ Erro na exportação ONNX: {e}")
            results['onnx'] = None
        
        # 3. TorchScript para Android PyTorch Mobile
        print(f"\n🔥 Exportando para TorchScript (Android PyTorch)...")
        try:
            torchscript_output = Path(f"{output_base}/torchscript")
            torchscript_output.mkdir(parents=True, exist_ok=True)
            
            exported_path = model.export(
                format='torchscript',
                imgsz=224,
                optimize=True
            )
            
            # Move para diretório específico
            exported_path = Path(exported_path)
            final_path = torchscript_output / exported_path.name
            
            if exported_path != final_path:
                if final_path.exists():
                    final_path.unlink()
                exported_path.rename(final_path)
            
            file_size = final_path.stat().st_size / (1024 * 1024)  # MB
            print(f"✅ TorchScript exportado: {final_path}")
            print(f"📊 Tamanho: {file_size:.1f} MB")
            
            results['torchscript'] = {
                'path': str(final_path),
                'size_mb': file_size,
                'format': 'TorchScript',
                'target': 'Android PyTorch'
            }
            
        except Exception as e:
            print(f"❌ Erro na exportação TorchScript: {e}")
            results['torchscript'] = None
        
        return results
        
    except Exception as e:
        print(f"❌ Erro geral na exportação: {e}")
        import traceback
        traceback.print_exc()
        return None

def print_summary(results):
    """Imprime resumo das exportações"""
    print(f"\n" + "=" * 60)
    print(f"📋 RESUMO DAS EXPORTAÇÕES")
    print(f"=" * 60)
    
    successful = 0
    total_size = 0
    
    for format_name, result in results.items():
        if result:
            print(f"✅ {format_name.upper()}: {result['format']} ({result['target']})")
            print(f"   📁 {result['path']}")
            print(f"   📊 {result['size_mb']:.1f} MB")
            successful += 1
            total_size += result['size_mb']
        else:
            print(f"❌ {format_name.upper()}: Falhou")
    
    print(f"\n📊 Estatísticas:")
    print(f"   🎯 Formatos exportados: {successful}/{len(results)}")
    print(f"   💾 Tamanho total: {total_size:.1f} MB")
    
    if successful > 0:
        print(f"\n🚀 Modelos prontos para integração mobile!")
        print(f"   📱 iOS: CoreML")
        print(f"   🤖 Android: ONNX ou TorchScript")

def main():
    # weights_path = "runs/classify/high_accuracy/weights/best.pt"
    weights_path = "runs/classify/no_chihuahua_test/weights/best.pt"
    
    if not Path(weights_path).exists():
        print(f"❌ Arquivo não encontrado: {weights_path}")
        return
    
    print(f"🎯 Iniciando exportação para todos os formatos mobile...")
    results = export_all_formats(weights_path)
    
    if results:
        print_summary(results)
    else:
        print(f"\n❌ Exportação falhou")

if __name__ == "__main__":
    main()
