"""
Script para exportar modelos YOLOv8 treinados para formatos mobile
Suporta CoreML (iOS), ONNX (Android) e TorchScript (Android PyTorch Mobile)
"""

import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
from datetime import datetime
import os
import re

try:
    from ultralytics import YOLO
    import torch
except ImportError as e:
    print(f"❌ Erro de importação: {e}")
    print("Execute: pip install ultralytics torch")
    sys.exit(1)


def clean_class_names(class_names: List[str]) -> List[str]:
    """
    Limpa nomes de classes removendo prefixos e caracteres especiais
    
    Args:
        class_names: Lista de nomes originais das classes
        
    Returns:
        Lista de nomes limpos das classes
    """
    cleaned_names = []
    
    for name in class_names:
        # Remove prefixos como 'n02085620-', 'n02085782-', etc.
        cleaned = re.sub(r'^n\d+-', '', name)
        
        # Remove caracteres especiais e substitui por underscore
        cleaned = re.sub(r'[^a-zA-Z0-9\s]', '_', cleaned)
        
        # Remove underscores múltiplos
        cleaned = re.sub(r'_+', '_', cleaned)
        
        # Remove underscores no início e fim
        cleaned = cleaned.strip('_')
        
        # Capitaliza primeira letra
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:].lower()
        
        cleaned_names.append(cleaned)
    
    return cleaned_names


class ModelExporter:
    """Classe para exportar modelos YOLOv8 para formatos mobile"""
    
    def __init__(self, weights_path: str):
        """
        Inicializa o exportador
        
        Args:
            weights_path: Caminho para o modelo treinado (.pt)
        """
        self.weights_path = Path(weights_path)
        self.model = None
        self.export_results = {}
        
        self._load_model()
    
    def _load_model(self) -> None:
        """Carrega o modelo YOLOv8"""
        try:
            print(f"🤖 Carregando modelo: {self.weights_path}")
            
            # Verifica se o dataset atual tem nomes limpos
            dataset_path = Path("data")
            if dataset_path.exists():
                # Lê nomes das classes do dataset atual
                train_path = dataset_path / "train"
                if train_path.exists():
                    current_class_names = sorted([d.name for d in train_path.iterdir() if d.is_dir()])
                    
                    if current_class_names:
                        print(f"🔍 Dataset atual tem {len(current_class_names)} classes")
                        print(f"📝 Exemplo de nomes atuais: {current_class_names[:5]}")
                        
                        # Abordagem radical: recria modelo com nomes limpos
                        print(f"🔄 Recriando modelo com nomes limpos...")
                        
                        try:
                            # Carrega o modelo original
                            original_model = YOLO(str(self.weights_path))
                            
                            # Cria um novo modelo com a mesma arquitetura
                            print(f"🏗️ Criando novo modelo com nomes limpos...")
                            
                            # Usa o modelo base e transfere os pesos
                            base_model = YOLO('yolov8n-cls.pt')  # Modelo base limpo
                            
                            # Atualiza nomes das classes no modelo base
                            if hasattr(base_model, 'names'):
                                new_names = {}
                                for i, class_name in enumerate(current_class_names):
                                    new_names[i] = class_name
                                base_model.names = new_names
                            
                            # Carrega os pesos treinados
                            base_model.load(str(self.weights_path))
                            
                            self.model = base_model
                            
                            print(f"✅ Modelo recriado com nomes limpos")
                            print(f"📝 Nomes finais: {list(self.model.names.values())[:5]}")
                            
                        except Exception as e:
                            print(f"⚠️ Erro ao recriar modelo: {e}")
                            print(f"🔄 Tentando carregamento simples...")
                            
                            # Fallback: carregamento simples
                            self.model = YOLO(str(self.weights_path))
                            
                    else:
                        print(f"⚠️ Nenhuma classe encontrada no dataset atual")
                        self.model = YOLO(str(self.weights_path))
                else:
                    print(f"⚠️ Diretório de treino não encontrado")
                    self.model = YOLO(str(self.weights_path))
            else:
                print(f"⚠️ Dataset não encontrado, usando nomes originais do modelo")
                self.model = YOLO(str(self.weights_path))
                
        except Exception as e:
            print(f"❌ Erro ao carregar modelo: {e}")
            raise
    
    def export_coreml(
        self, 
        imgsz: int = 224,
        half: bool = False,
        int8: bool = False,
        nms: bool = False,
        output_dir: Optional[str] = None
    ) -> str:
        """
        Exporta modelo para CoreML (iOS)
        
        Args:
            imgsz: Tamanho da imagem de entrada
            half: Usar precisão FP16
            int8: Usar quantização INT8
            nms: Incluir NMS no modelo
            output_dir: Diretório de saída customizado
            
        Returns:
            Caminho do arquivo exportado
        """
        print(f"\n🍎 Exportando para CoreML...")
        
        try:
            # Diretório de saída
            if output_dir:
                export_dir = Path(output_dir)
            else:
                export_dir = Path("exports/coreml")
            
            export_dir.mkdir(parents=True, exist_ok=True)
            
            # Export
            exported_model = self.model.export(
                format='coreml',
                imgsz=imgsz,
                half=half,
                int8=int8,
                nms=nms
            )
            
            # Move para diretório específico se necessário
            exported_path = Path(exported_model)
            final_path = export_dir / exported_path.name
            
            if exported_path != final_path:
                if final_path.exists():
                    final_path.unlink()
                exported_path.rename(final_path)
            
            print(f"✅ CoreML exportado: {final_path}")
            
            # Informações do arquivo
            file_size = final_path.stat().st_size / (1024 * 1024)  # MB
            print(f"📊 Tamanho: {file_size:.1f} MB")
            
            self.export_results['coreml'] = {
                'path': str(final_path),
                'size_mb': file_size,
                'format': 'CoreML',
                'target': 'iOS',
                'precision': 'FP16' if half else 'INT8' if int8 else 'FP32'
            }
            
            return str(final_path)
            
        except Exception as e:
            print(f"❌ Erro na exportação CoreML: {e}")
            raise
    
    def export_onnx(
        self, 
        imgsz: int = 224,
        half: bool = False,
        dynamic: bool = False,
        simplify: bool = True,
        opset: int = 12,
        output_dir: Optional[str] = None
    ) -> str:
        """
        Exporta modelo para ONNX (Android/Desktop)
        
        Args:
            imgsz: Tamanho da imagem de entrada
            half: Usar precisão FP16
            dynamic: Shapes dinâmicos
            simplify: Simplificar o grafo
            opset: Versão do opset ONNX
            output_dir: Diretório de saída customizado
            
        Returns:
            Caminho do arquivo exportado
        """
        print(f"\n🤖 Exportando para ONNX...")
        
        try:
            # Diretório de saída
            if output_dir:
                export_dir = Path(output_dir)
            else:
                export_dir = Path("exports/onnx")
            
            export_dir.mkdir(parents=True, exist_ok=True)
            
            # Export
            exported_model = self.model.export(
                format='onnx',
                imgsz=imgsz,
                half=half,
                dynamic=dynamic,
                simplify=simplify,
                opset=opset
            )
            
            # Move para diretório específico se necessário
            exported_path = Path(exported_model)
            final_path = export_dir / exported_path.name
            
            if exported_path != final_path:
                if final_path.exists():
                    final_path.unlink()
                exported_path.rename(final_path)
            
            print(f"✅ ONNX exportado: {final_path}")
            
            # Informações do arquivo
            file_size = final_path.stat().st_size / (1024 * 1024)  # MB
            print(f"📊 Tamanho: {file_size:.1f} MB")
            print(f"🔧 ONNX Opset: {opset}")
            
            self.export_results['onnx'] = {
                'path': str(final_path),
                'size_mb': file_size,
                'format': 'ONNX',
                'target': 'Android/Desktop',
                'opset': opset,
                'precision': 'FP16' if half else 'FP32',
                'dynamic': dynamic
            }
            
            return str(final_path)
            
        except Exception as e:
            print(f"❌ Erro na exportação ONNX: {e}")
            raise
    
    def export_torchscript(
        self, 
        imgsz: int = 224,
        optimize: bool = True,
        output_dir: Optional[str] = None
    ) -> str:
        """
        Exporta modelo para TorchScript (Android PyTorch Mobile)
        
        Args:
            imgsz: Tamanho da imagem de entrada
            optimize: Otimizar o modelo
            output_dir: Diretório de saída customizado
            
        Returns:
            Caminho do arquivo exportado
        """
        print(f"\n🔥 Exportando para TorchScript...")
        
        try:
            # Diretório de saída
            if output_dir:
                export_dir = Path(output_dir)
            else:
                export_dir = Path("exports/torchscript")
            
            export_dir.mkdir(parents=True, exist_ok=True)
            
            # Export
            exported_model = self.model.export(
                format='torchscript',
                imgsz=imgsz,
                optimize=optimize
            )
            
            # Move para diretório específico se necessário
            exported_path = Path(exported_model)
            final_path = export_dir / exported_path.name
            
            if exported_path != final_path:
                if final_path.exists():
                    final_path.unlink()
                exported_path.rename(final_path)
            
            print(f"✅ TorchScript exportado: {final_path}")
            
            # Informações do arquivo
            file_size = final_path.stat().st_size / (1024 * 1024)  # MB
            print(f"📊 Tamanho: {file_size:.1f} MB")
            
            self.export_results['torchscript'] = {
                'path': str(final_path),
                'size_mb': file_size,
                'format': 'TorchScript',
                'target': 'Android PyTorch Mobile',
                'optimized': optimize
            }
            
            return str(final_path)
            
        except Exception as e:
            print(f"❌ Erro na exportação TorchScript: {e}")
            raise
    
    def export_all_mobile_formats(
        self, 
        imgsz: int = 224,
        optimize: bool = True,
        base_output_dir: str = "exports"
    ) -> Dict[str, str]:
        """
        Exporta para todos os formatos mobile principais
        
        Args:
            imgsz: Tamanho da imagem de entrada
            optimize: Otimizar modelos
            base_output_dir: Diretório base para saídas
            
        Returns:
            Dicionário {formato: caminho}
        """
        print(f"\n🚀 Exportando para todos os formatos mobile...")
        print(f"📱 Formatos: CoreML (iOS), ONNX (Android), TorchScript (Android)")
        print("=" * 60)
        
        # Garante que os nomes das classes estão limpos
        if hasattr(self.model, 'names') and self.model.names:
            print(f"🔍 Verificando nomes das classes para exportação...")
            original_names = list(self.model.names.values())
            cleaned_names = clean_class_names(original_names)
            
            # Atualiza nomes no modelo se necessário
            for i, cleaned_name in enumerate(cleaned_names):
                if i < len(self.model.names):
                    self.model.names[i] = cleaned_name
            
            print(f"✅ Nomes das classes preparados para exportação")
            print(f"📝 Exemplo de nomes limpos: {cleaned_names[:5]}")
        
        exported_models = {}
        
        try:
            # CoreML para iOS
            coreml_path = self.export_coreml(
                imgsz=imgsz,
                output_dir=f"{base_output_dir}/coreml"
            )
            exported_models['coreml'] = coreml_path
            
            # ONNX para Android
            onnx_path = self.export_onnx(
                imgsz=imgsz,
                simplify=optimize,
                output_dir=f"{base_output_dir}/onnx"
            )
            exported_models['onnx'] = onnx_path
            
            # TorchScript para Android PyTorch Mobile
            torchscript_path = self.export_torchscript(
                imgsz=imgsz,
                optimize=optimize,
                output_dir=f"{base_output_dir}/torchscript"
            )
            exported_models['torchscript'] = torchscript_path
            
        except Exception as e:
            print(f"❌ Erro durante exportação: {e}")
            raise
        
        return exported_models
    
    def save_export_summary(self, output_path: str) -> None:
        """
        Salva resumo das exportações
        
        Args:
            output_path: Caminho do arquivo de resumo
        """
        summary = {
            "source_model": str(self.weights_path),
            "export_timestamp": datetime.now().isoformat(),
            "exports": self.export_results,
            "total_exports": len(self.export_results),
            "total_size_mb": sum(r.get('size_mb', 0) for r in self.export_results.values())
        }
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"📋 Resumo salvo em: {output_path}")


def validate_model(weights_path: str) -> bool:
    """
    Valida se o modelo é adequado para exportação
    
    Args:
        weights_path: Caminho do modelo
        
    Returns:
        True se válido
    """
    weights_path = Path(weights_path)
    
    if not weights_path.exists():
        print(f"❌ Modelo não encontrado: {weights_path}")
        return False
    
    if not weights_path.suffix == '.pt':
        print(f"❌ Formato inválido: {weights_path.suffix} (esperado: .pt)")
        return False
    
    try:
        # Tenta carregar o modelo
        model = YOLO(str(weights_path))
        
        # Verifica se é modelo de classificação
        if hasattr(model, 'task') and model.task != 'classify':
            print(f"❌ Modelo não é de classificação: {model.task}")
            return False
        
        print(f"✅ Modelo válido para exportação")
        return True
        
    except Exception as e:
        print(f"❌ Erro ao validar modelo: {e}")
        return False

def print_mobile_integration_tips(exported_models: Dict[str, str]) -> None:
    """
    Imprime dicas de integração mobile
    
    Args:
        exported_models: Dicionário com modelos exportados
    """
    print("\n" + "="*60)
    print("📱 DICAS DE INTEGRAÇÃO MOBILE")
    print("="*60)
    
    if 'coreml' in exported_models:
        print(f"\n🍎 iOS (CoreML):")
        print(f"  • Arquivo: {exported_models['coreml']}")
        print(f"  • Adicione ao Xcode Project")
        print(f"  • Use Vision + CoreML para inferência")
        print(f"  • Tamanho da entrada: 224x224 pixels")
    
    if 'onnx' in exported_models:
        print(f"\n🤖 Android (ONNX):")
        print(f"  • Arquivo: {exported_models['onnx']}")
        print(f"  • Use ONNX Runtime Android")
        print(f"  • Gradle: implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.16.0'")
        print(f"  • Preprocessamento: RGB, 224x224, normalizado [0,1]")
    
    if 'torchscript' in exported_models:
        print(f"\n🔥 Android (PyTorch Mobile):")
        print(f"  • Arquivo: {exported_models['torchscript']}")
        print(f"  • Use PyTorch Mobile Android")
        print(f"  • Gradle: implementation 'org.pytorch:pytorch_android:1.13.1'")
        print(f"  • Preprocessamento: RGB, 224x224, normalizado")
    
    print(f"\n💡 Dicas Gerais:")
    print(f"  • Teste performance no dispositivo target")
    print(f"  • Use batch size = 1 para mobile")
    print(f"  • Considere quantização para modelos menores")
    print(f"  • Consulte MOBILE_INTEGRATION.md para exemplos de código")

def main():
    """Função principal CLI"""
    parser = argparse.ArgumentParser(
        description="Exportação YOLOv8 para formatos mobile",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:

  # Exportar todos os formatos
  python -m src.export_mobile --weights runs/classify/train/weights/best.pt

  # Exportar apenas CoreML
  python -m src.export_mobile --weights best.pt --formats coreml

  # Exportar ONNX e TorchScript
  python -m src.export_mobile --weights best.pt --formats onnx torchscript

  # Com tamanho de imagem customizado
  python -m src.export_mobile --weights best.pt --imgsz 256

  # Para diretório específico
  python -m src.export_mobile --weights best.pt --output-dir my_exports/
        """
    )
    
    # Argumentos obrigatórios
    parser.add_argument("--weights", type=str, required=True,
                       help="Caminho para o modelo treinado (.pt)")
    
    # Formatos de exportação
    parser.add_argument("--formats", type=str, nargs='+', 
                       choices=['coreml', 'onnx', 'torchscript', 'all'],
                       default=['all'],
                       help="Formatos para exportar (padrão: all)")
    
    # Parâmetros de exportação
    parser.add_argument("--imgsz", type=int, default=224,
                       help="Tamanho da imagem (padrão: 224)")
    parser.add_argument("--half", action="store_true",
                       help="Usar precisão FP16")
    parser.add_argument("--int8", action="store_true",
                       help="Usar quantização INT8 (CoreML)")
    parser.add_argument("--dynamic", action="store_true",
                       help="Shapes dinâmicos (ONNX)")
    parser.add_argument("--opset", type=int, default=12,
                       help="Versão ONNX opset (padrão: 12)")
    parser.add_argument("--no-optimize", action="store_true",
                       help="Desabilitar otimizações")
    
    # Saída
    parser.add_argument("--output-dir", type=str, default="exports",
                       help="Diretório base de saída (padrão: exports)")
    parser.add_argument("--save-summary", action="store_true",
                       help="Salvar resumo das exportações")
    
    args = parser.parse_args()
    
    try:
        # Valida modelo
        if not validate_model(args.weights):
            sys.exit(1)
        
        # Inicializa exportador
        print(f"🚀 Inicializando exportador...")
        exporter = ModelExporter(args.weights)
        
        # Determina formatos
        formats = args.formats
        if 'all' in formats:
            formats = ['coreml', 'onnx', 'torchscript']
        
        optimize = not args.no_optimize
        exported_models = {}
        
        print(f"📦 Exportando para: {', '.join(formats)}")
        print(f"🖼️  Tamanho da imagem: {args.imgsz}x{args.imgsz}")
        print(f"⚡ Otimização: {'Habilitada' if optimize else 'Desabilitada'}")
        
        # Exporta cada formato
        for fmt in formats:
            try:
                if fmt == 'coreml':
                    path = exporter.export_coreml(
                        imgsz=args.imgsz,
                        half=args.half,
                        int8=args.int8,
                        output_dir=f"{args.output_dir}/coreml"
                    )
                    exported_models['coreml'] = path
                    
                elif fmt == 'onnx':
                    path = exporter.export_onnx(
                        imgsz=args.imgsz,
                        half=args.half,
                        dynamic=args.dynamic,
                        simplify=optimize,
                        opset=args.opset,
                        output_dir=f"{args.output_dir}/onnx"
                    )
                    exported_models['onnx'] = path
                    
                elif fmt == 'torchscript':
                    path = exporter.export_torchscript(
                        imgsz=args.imgsz,
                        optimize=optimize,
                        output_dir=f"{args.output_dir}/torchscript"
                    )
                    exported_models['torchscript'] = path
                    
            except Exception as e:
                print(f"❌ Falha na exportação {fmt}: {e}")
                continue
        
        # Resumo
        if exported_models:
            print(f"\n✅ Exportação concluída!")
            print(f"📦 {len(exported_models)} formato(s) exportado(s)")
            
            total_size = sum(
                exporter.export_results.get(fmt, {}).get('size_mb', 0) 
                for fmt in exported_models.keys()
            )
            print(f"💾 Tamanho total: {total_size:.1f} MB")
            
            # Salva resumo se solicitado
            if args.save_summary:
                summary_path = f"{args.output_dir}/export_summary.json"
                exporter.save_export_summary(summary_path)
            
            # Dicas de integração
            print_mobile_integration_tips(exported_models)
            
        else:
            print(f"❌ Nenhum formato foi exportado com sucesso")
            sys.exit(1)
        
    except KeyboardInterrupt:
        print(f"\n⏹️  Exportação interrompida pelo usuário")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Erro: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
