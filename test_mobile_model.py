#!/usr/bin/env python3
"""
Script para testar modelos exportados para mobile
Diagnóstica problemas de mapeamento de classes e performance
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np

try:
    from ultralytics import YOLO
    import torch
    from PIL import Image
    import yaml
except ImportError as e:
    print(f"❌ Erro de importação: {e}")
    print("Execute: pip install ultralytics Pillow torch pyyaml")
    sys.exit(1)

# Tenta importar onnxruntime para testar ONNX
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("⚠️  onnxruntime não disponível. Instale com: pip install onnxruntime")

class MobileModelTester:
    """Testa modelos exportados para mobile"""
    
    def __init__(self, base_path: str = "runs/classify/no_chihuahua_test/weights"):
        self.base_path = Path(base_path)
        self.dataset_yaml = Path("data/dataset.yaml")
        
        # Carrega informações do dataset
        self.dataset_info = self._load_dataset_info()
        self.class_names = self.dataset_info.get("names", {})
        self.num_classes = len(self.class_names)
        
        print(f"📋 Dataset: {self.num_classes} classes")
        print(f"🔍 Exemplos: {list(self.class_names.values())[:5]}")
    
    def _load_dataset_info(self) -> Dict:
        """Carrega informações do dataset.yaml"""
        try:
            with open(self.dataset_yaml, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"⚠️  Erro ao carregar dataset.yaml: {e}")
            return {}
    
    def test_pytorch_model(self, image_path: str) -> Dict[str, Any]:
        """Testa o modelo PyTorch original"""
        print("\n🔥 Testando modelo PyTorch (.pt)")
        
        pt_path = self.base_path / "best.pt"
        if not pt_path.exists():
            return {"error": f"Modelo não encontrado: {pt_path}"}
        
        try:
            model = YOLO(str(pt_path))
            
            # Faz predição
            start_time = time.time()
            results = model(image_path)
            inference_time = (time.time() - start_time) * 1000
            
            predictions = []
            if results and len(results) > 0:
                result = results[0]
                if hasattr(result, 'probs') and result.probs is not None:
                    probs = result.probs.data.cpu().numpy()
                    top_indices = probs.argsort()[::-1][:5]
                    
                    for i, idx in enumerate(top_indices):
                        confidence = float(probs[idx])
                        class_name = self.class_names.get(idx, f"class_{idx}")
                        
                        predictions.append({
                            "rank": i + 1,
                            "class_id": int(idx),
                            "class_name": class_name,
                            "confidence": confidence,
                            "confidence_percent": confidence * 100
                        })
            
            return {
                "success": True,
                "inference_time_ms": inference_time,
                "predictions": predictions,
                "model_classes": len(model.names) if hasattr(model, 'names') else "unknown",
                "model_names_sample": list(model.names.values())[:5] if hasattr(model, 'names') else []
            }
            
        except Exception as e:
            return {"error": f"Erro no modelo PyTorch: {e}"}
    
    def test_onnx_model(self, image_path: str) -> Dict[str, Any]:
        """Testa o modelo ONNX"""
        print("\n🤖 Testando modelo ONNX (.onnx)")
        
        if not ONNX_AVAILABLE:
            return {"error": "ONNX Runtime não disponível"}
        
        onnx_path = Path("exports/onnx/best.onnx")
        if not onnx_path.exists():
            return {"error": f"Modelo ONNX não encontrado: {onnx_path}"}
        
        try:
            # Carrega modelo ONNX
            session = ort.InferenceSession(str(onnx_path))
            
            # Prepara imagem
            image = Image.open(image_path).convert('RGB')
            image = image.resize((224, 224))
            
            # Converte para array numpy e normaliza
            img_array = np.array(image).astype(np.float32) / 255.0
            img_array = np.transpose(img_array, (2, 0, 1))  # CHW
            img_array = np.expand_dims(img_array, axis=0)   # NCHW
            
            # Inferência
            input_name = session.get_inputs()[0].name
            output_name = session.get_outputs()[0].name
            
            start_time = time.time()
            outputs = session.run([output_name], {input_name: img_array})
            inference_time = (time.time() - start_time) * 1000
            
            # Processa resultados
            logits = outputs[0][0]  # Remove batch dimension
            probs = self._softmax(logits)
            
            # Top 5 predições
            top_indices = np.argsort(probs)[::-1][:5]
            predictions = []
            
            for i, idx in enumerate(top_indices):
                confidence = float(probs[idx])
                class_name = self.class_names.get(idx, f"class_{idx}")
                
                predictions.append({
                    "rank": i + 1,
                    "class_id": int(idx),
                    "class_name": class_name,
                    "confidence": confidence,
                    "confidence_percent": confidence * 100
                })
            
            return {
                "success": True,
                "inference_time_ms": inference_time,
                "predictions": predictions,
                "output_shape": outputs[0].shape,
                "input_shape": img_array.shape
            }
            
        except Exception as e:
            return {"error": f"Erro no modelo ONNX: {e}"}
    
    def _softmax(self, x):
        """Aplica softmax"""
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
    
    def test_coreml_info(self) -> Dict[str, Any]:
        """Verifica informações do modelo CoreML"""
        print("\n🍎 Verificando modelo CoreML")
        
        coreml_path = self.base_path / "best.mlpackage"
        if not coreml_path.exists():
            return {"error": f"Modelo CoreML não encontrado: {coreml_path}"}
        
        try:
            # Informações básicas do arquivo
            size_mb = sum(f.stat().st_size for f in coreml_path.rglob('*') if f.is_file()) / (1024*1024)
            
            # Verifica se é um diretório válido do mlpackage
            data_json = coreml_path / "Data" / "com.apple.CoreML" / "model.mlmodel"
            manifest_json = coreml_path / "Manifest.json"
            
            return {
                "success": True,
                "path": str(coreml_path),
                "size_mb": round(size_mb, 2),
                "has_manifest": manifest_json.exists(),
                "has_model": data_json.exists(),
                "structure": [p.name for p in coreml_path.iterdir()] if coreml_path.exists() else []
            }
            
        except Exception as e:
            return {"error": f"Erro ao verificar CoreML: {e}"}
    
    def diagnose_class_mapping(self, test_images: List[Tuple[str, str]]) -> Dict[str, Any]:
        """Diagnóstica problemas de mapeamento de classes"""
        print("\n🔍 Diagnosticando mapeamento de classes...")
        
        results = {}
        pt_model = None
        
        try:
            pt_path = self.base_path / "best.pt"
            pt_model = YOLO(str(pt_path))
        except Exception as e:
            return {"error": f"Erro ao carregar modelo: {e}"}
        
        for image_path, expected_class in test_images:
            if not os.path.exists(image_path):
                continue
                
            try:
                # Predição
                result = pt_model(image_path)
                if result and len(result) > 0 and hasattr(result[0], 'probs'):
                    probs = result[0].probs.data.cpu().numpy()
                    predicted_idx = np.argmax(probs)
                    predicted_class = self.class_names.get(predicted_idx, f"class_{predicted_idx}")
                    confidence = float(probs[predicted_idx])
                    
                    # Verifica se a classe esperada está nas top-5
                    top5_indices = probs.argsort()[::-1][:5]
                    expected_rank = None
                    expected_confidence = None
                    
                    for rank, idx in enumerate(top5_indices):
                        class_name = self.class_names.get(idx, f"class_{idx}")
                        if class_name.lower() == expected_class.lower():
                            expected_rank = rank + 1
                            expected_confidence = float(probs[idx])
                            break
                    
                    results[image_path] = {
                        "expected_class": expected_class,
                        "predicted_class": predicted_class,
                        "predicted_confidence": confidence * 100,
                        "expected_rank": expected_rank,
                        "expected_confidence": expected_confidence * 100 if expected_confidence else None,
                        "correct": predicted_class.lower() == expected_class.lower()
                    }
                    
            except Exception as e:
                results[image_path] = {"error": str(e)}
        
        return results
    
    def run_full_test(self, image_path: str) -> Dict[str, Any]:
        """Executa teste completo"""
        print(f"🚀 Iniciando teste completo do modelo mobile")
        print(f"📸 Imagem de teste: {image_path}")
        print("=" * 60)
        
        if not os.path.exists(image_path):
            return {"error": f"Imagem não encontrada: {image_path}"}
        
        results = {
            "image_path": image_path,
            "dataset_info": {
                "num_classes": self.num_classes,
                "class_names_sample": list(self.class_names.values())[:10]
            },
            "pytorch": self.test_pytorch_model(image_path),
            "onnx": self.test_onnx_model(image_path),
            "coreml": self.test_coreml_info()
        }
        
        return results

def main():
    """Função principal"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Testa modelos exportados para mobile")
    parser.add_argument("--image", required=True, help="Caminho para imagem de teste")
    parser.add_argument("--weights", default="runs/classify/no_chihuahua_test/weights", 
                       help="Diretório dos pesos do modelo")
    parser.add_argument("--diagnose", action="store_true", 
                       help="Executa diagnóstico de mapeamento de classes")
    
    args = parser.parse_args()
    
    tester = MobileModelTester(args.weights)
    
    if args.diagnose:
        # Teste com algumas imagens do dataset
        test_images = [
            ("data/train/American_staffordshire_terrier/n02093428_582.jpg", "American_staffordshire_terrier"),
            ("data/sample/IMG_8680.jpg", "French_bulldog"),  # Baseado no resultado anterior
        ]
        
        diagnosis = tester.diagnose_class_mapping(test_images)
        print("\n📊 DIAGNÓSTICO DE MAPEAMENTO:")
        print("=" * 50)
        for img_path, result in diagnosis.items():
            if "error" in result:
                print(f"❌ {img_path}: {result['error']}")
            else:
                correct = "✅" if result["correct"] else "❌"
                print(f"{correct} {os.path.basename(img_path)}")
                print(f"   Esperado: {result['expected_class']}")
                print(f"   Predito: {result['predicted_class']} ({result['predicted_confidence']:.1f}%)")
                if result['expected_rank']:
                    print(f"   Classe esperada em #{result['expected_rank']} ({result['expected_confidence']:.1f}%)")
                else:
                    print(f"   Classe esperada não está no top-5")
                print()
    
    # Teste principal
    results = tester.run_full_test(args.image)
    
    print("\n📋 RESUMO DOS TESTES:")
    print("=" * 50)
    
    # PyTorch
    pt_result = results["pytorch"]
    if "error" in pt_result:
        print(f"❌ PyTorch: {pt_result['error']}")
    else:
        print(f"✅ PyTorch: {pt_result['inference_time_ms']:.1f}ms")
        print(f"   Top predição: {pt_result['predictions'][0]['class_name']} ({pt_result['predictions'][0]['confidence_percent']:.1f}%)")
    
    # ONNX
    onnx_result = results["onnx"]
    if "error" in onnx_result:
        print(f"❌ ONNX: {onnx_result['error']}")
    else:
        print(f"✅ ONNX: {onnx_result['inference_time_ms']:.1f}ms")
        print(f"   Top predição: {onnx_result['predictions'][0]['class_name']} ({onnx_result['predictions'][0]['confidence_percent']:.1f}%)")
    
    # CoreML
    coreml_result = results["coreml"]
    if "error" in coreml_result:
        print(f"❌ CoreML: {coreml_result['error']}")
    else:
        print(f"✅ CoreML: {coreml_result['size_mb']:.1f}MB")
        print(f"   Estrutura: {', '.join(coreml_result['structure'])}")
    
    # Salva resultados detalhados
    output_file = "mobile_test_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n💾 Resultados salvos em: {output_file}")
    
    # Recomendações
    print("\n💡 RECOMENDAÇÕES:")
    print("=" * 50)
    
    if "error" not in pt_result and "error" not in onnx_result:
        pt_pred = pt_result['predictions'][0]['class_name']
        onnx_pred = onnx_result['predictions'][0]['class_name']
        
        if pt_pred == onnx_pred:
            print("✅ Modelos PyTorch e ONNX são consistentes")
        else:
            print("⚠️  Inconsistência entre PyTorch e ONNX detectada")
            print("   Isso pode indicar problema na exportação")
    
    if "error" not in coreml_result:
        print("✅ Modelo CoreML está estruturalmente correto")
        print("   Teste no iOS para confirmar funcionamento")
    
    print("\n📱 Para debugging no iOS:")
    print("   1. Verifique se o modelo está no bundle")
    print("   2. Confirme o nome do arquivo (best.mlpackage)")
    print("   3. Use os logs do Swift para identificar problemas")
    print("   4. Teste com imagem simples primeiro")

if __name__ == "__main__":
    main()
