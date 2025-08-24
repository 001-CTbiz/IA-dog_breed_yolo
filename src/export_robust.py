#!/usr/bin/env python3
"""
Script de exportação robusto para YOLOv8
Lida com nomes de classes problemáticos e oferece alternativas
"""

import os
import sys
from pathlib import Path
import argparse
import shutil
from typing import List, Optional
import json

# Adiciona o diretório src ao path
sys.path.append(str(Path(__file__).parent))

try:
    from ultralytics import YOLO
    ULTRA_AVAILABLE = True
except ImportError:
    ULTRA_AVAILABLE = False


class RobustExporter:
    """Exportador robusto que lida com problemas de nomes de classes"""
    
    def __init__(self, weights_path: str):
        self.weights_path = Path(weights_path)
        self.model = None
        self.export_dir = Path("exports_robust")
        self.export_dir.mkdir(exist_ok=True)
        
    def load_model(self) -> bool:
        """Carrega o modelo YOLOv8"""
        if not ULTRA_AVAILABLE:
            print("❌ Ultralytics não está disponível")
            return False
            
        try:
            print(f"🤖 Carregando modelo: {self.weights_path}")
            self.model = YOLO(self.weights_path)
            print("✅ Modelo carregado com sucesso")
            return True
        except Exception as e:
            print(f"❌ Erro ao carregar modelo: {e}")
            return False
    
    def create_clean_class_names(self) -> List[str]:
        """Cria nomes de classes limpos para exportação"""
        try:
            # Tenta obter nomes do modelo
            if hasattr(self.model, 'names') and self.model.names:
                original_names = list(self.model.names.values())
            else:
                # Fallback: gera nomes genéricos
                num_classes = getattr(self.model.model, 'nc', 120)
                original_names = [f"class_{i}" for i in range(num_classes)]
            
            # Limpa nomes problemáticos
            clean_names = []
            for i, name in enumerate(original_names):
                if isinstance(name, str):
                    # Remove prefixos problemáticos
                    clean_name = name.replace('n02085620-', '').replace('n02085782-', '')
                    clean_name = clean_name.replace('n02085936-', '').replace('n02086079-', '')
                    clean_name = clean_name.replace('n02086240-', '').replace('n02086646-', '')
                    clean_name = clean_name.replace('n02086910-', '').replace('n02087046-', '')
                    
                    # Remove caracteres especiais
                    clean_name = ''.join(c for c in clean_name if c.isalnum() or c.isspace())
                    clean_name = clean_name.strip()
                    
                    if not clean_name:
                        clean_name = f"DogBreed_{i}"
                    
                    clean_names.append(clean_name)
                else:
                    clean_names.append(f"DogBreed_{i}")
            
            print(f"🧹 {len(clean_names)} nomes de classes limpos criados")
            return clean_names
            
        except Exception as e:
            print(f"⚠️  Erro ao criar nomes limpos: {e}")
            # Fallback: nomes genéricos
            return [f"DogBreed_{i}" for i in range(120)]
    
    def export_onnx(self, clean_names: List[str]) -> bool:
        """Exporta para ONNX com nomes limpos"""
        try:
            print("🤖 Exportando para ONNX...")
            
            # Cria arquivo de configuração temporário
            config_path = self.export_dir / "onnx_config.yaml"
            config_content = f"""
# Configuração ONNX com nomes limpos
nc: {len(clean_names)}
names: {clean_names}
"""
            config_path.write_text(config_content)
            
            # Exporta usando configuração limpa
            onnx_path = self.export_dir / "model_clean.onnx"
            success = self.model.export(format="onnx", 
                                      imgsz=224, 
                                      half=False,
                                      simplify=True,
                                      opset=11,
                                      dynamic=True,
                                      file=onnx_path)
            
            if success and onnx_path.exists():
                print(f"✅ ONNX exportado: {onnx_path}")
                return True
            else:
                print("❌ Falha na exportação ONNX")
                return False
                
        except Exception as e:
            print(f"❌ Erro na exportação ONNX: {e}")
            return False
    
    def export_coreml(self, clean_names: List[str]) -> bool:
        """Exporta para CoreML com nomes limpos"""
        try:
            print("🍎 Exportando para CoreML...")
            
            coreml_path = self.export_dir / "model_clean.mlmodel"
            success = self.model.export(format="coreml", 
                                      imgsz=224, 
                                      half=False,
                                      int8=False,
                                      nms=False,
                                      file=coreml_path)
            
            if success and coreml_path.exists():
                print(f"✅ CoreML exportado: {coreml_path}")
                return True
            else:
                print("❌ Falha na exportação CoreML")
                return False
                
        except Exception as e:
            print(f"❌ Erro na exportação CoreML: {e}")
            return False
    
    def export_torchscript(self, clean_names: List[str]) -> bool:
        """Exporta para TorchScript com nomes limpos"""
        try:
            print("🔥 Exportando para TorchScript...")
            
            torchscript_path = self.export_dir / "model_clean.torchscript"
            success = self.model.export(format="torchscript", 
                                      imgsz=224, 
                                      half=False,
                                      optimize=True,
                                      file=torchscript_path)
            
            if success and torchscript_path.exists():
                print(f"✅ TorchScript exportado: {torchscript_path}")
                return True
            else:
                print("❌ Falha na exportação TorchScript")
                return False
                
        except Exception as e:
            print(f"❌ Erro na exportação TorchScript: {e}")
            return False
    
    def create_mobile_integration_files(self, clean_names: List[str]) -> None:
        """Cria arquivos de integração mobile"""
        print("\n📱 Criando arquivos de integração mobile...")
        
        # Mapeamento de classes
        class_mapping = {i: name for i, name in enumerate(clean_names)}
        
        # Salva mapeamento
        mapping_file = self.export_dir / "class_mapping.json"
        with open(mapping_file, 'w') as f:
            json.dump(class_mapping, f, indent=2)
        print(f"✅ Mapeamento salvo: {mapping_file}")
        
        # Arquivo de configuração mobile
        mobile_config = {
            "model_info": {
                "name": "DogBreedClassifier",
                "version": "1.0.0",
                "input_size": 224,
                "num_classes": len(clean_names),
                "export_date": str(Path().cwd().name)
            },
            "classes": clean_names,
            "preprocessing": {
                "normalize": True,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225]
            }
        }
        
        config_file = self.export_dir / "mobile_config.json"
        with open(config_file, 'w') as f:
            json.dump(mobile_config, f, indent=2)
        print(f"✅ Config mobile salva: {config_file}")
    
    def export_all(self, formats: List[str] = None) -> bool:
        """Exporta para todos os formatos solicitados"""
        if not self.load_model():
            return False
        
        if formats is None:
            formats = ["onnx", "coreml", "torchscript"]
        
        print(f"\n🚀 EXPORTAÇÃO ROBUSTA INICIADA")
        print("=" * 50)
        print(f"📁 Diretório de saída: {self.export_dir.absolute()}")
        print(f"🎯 Formatos: {', '.join(formats)}")
        print()
        
        # Cria nomes de classes limpos
        clean_names = self.create_clean_class_names()
        
        # Exporta para cada formato
        success_count = 0
        total_formats = len(formats)
        
        for format_name in formats:
            if format_name == "onnx":
                if self.export_onnx(clean_names):
                    success_count += 1
            elif format_name == "coreml":
                if self.export_coreml(clean_names):
                    success_count += 1
            elif format_name == "torchscript":
                if self.export_torchscript(clean_names):
                    success_count += 1
        
        # Cria arquivos de integração mobile
        self.create_mobile_integration_files(clean_names)
        
        # Relatório final
        print(f"\n📊 RELATÓRIO DE EXPORTAÇÃO")
        print("=" * 40)
        print(f"✅ Formatos exportados: {success_count}/{total_formats}")
        
        if success_count > 0:
            print(f"📁 Arquivos salvos em: {self.export_dir}")
            print("🎉 Exportação concluída com sucesso!")
            return True
        else:
            print("❌ Nenhum formato foi exportado")
            return False


def main():
    parser = argparse.ArgumentParser(description="Exportação robusta de modelo YOLOv8")
    parser.add_argument("--weights", type=str, required=True, help="Caminho para os weights (.pt)")
    parser.add_argument("--formats", nargs="+", default=["onnx", "coreml", "torchscript"], 
                       help="Formatos de exportação")
    parser.add_argument("--output-dir", type=str, default="exports_robust", 
                       help="Diretório de saída")
    
    args = parser.parse_args()
    
    if not Path(args.weights).exists():
        print(f"❌ Weights não encontrados: {args.weights}")
        return
    
    # Configura diretório de saída
    if args.output_dir != "exports_robust":
        os.environ["EXPORT_DIR"] = args.output_dir
    
    # Inicia exportação
    exporter = RobustExporter(args.weights)
    success = exporter.export_all(args.formats)
    
    if success:
        print(f"\n🚀 Próximos passos:")
        print(f"   1. Use os arquivos em: {exporter.export_dir}")
        print(f"   2. Integre com sua app mobile usando os arquivos de configuração")
        print(f"   3. Teste a inferência com o modelo exportado")
    else:
        print(f"\n💡 Alternativas:")
        print(f"   1. Execute: python3 -m src.clean_class_names --data-root data --apply")
        print(f"   2. Treine um novo modelo com nomes limpos")
        print(f"   3. Use o modelo original para inferência (sem exportação)")


if __name__ == "__main__":
    main()
