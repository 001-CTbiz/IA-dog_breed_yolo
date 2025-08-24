#!/usr/bin/env python3
"""
Script para testar o modelo CoreML diretamente no macOS
Verifica se o modelo está corrompido ou tem problemas
"""

import os
import sys
from pathlib import Path

def test_coreml_on_macos():
    """Testa o modelo CoreML diretamente no macOS"""
    
    print("🍎 TESTE DIRETO DO MODELO COREML NO MACOS")
    print("=" * 60)
    
    # Verifica se coremltools está disponível
    try:
        import coremltools as ct
        print("✅ coremltools disponível")
    except ImportError:
        print("❌ coremltools não disponível")
        print("💡 Instale com: pip install coremltools")
        return
    
    # Caminho do modelo no iOS
    model_path = "/Users/ceogrouppra/projects/IA/IA-dog_breed/mobile/dog_breed_app_new/ios/Runner/Models/best.mlpackage"
    test_image = "data/sample/IMG_8680.jpg"
    
    if not Path(model_path).exists():
        print(f"❌ Modelo não encontrado: {model_path}")
        return
    
    if not Path(test_image).exists():
        print(f"❌ Imagem de teste não encontrada: {test_image}")
        return
    
    try:
        # Carrega o modelo CoreML
        print(f"📦 Carregando modelo: {model_path}")
        model = ct.models.MLModel(model_path)
        print("✅ Modelo CoreML carregado com sucesso!")
        
        # Informações do modelo
        spec = model.get_spec()
        print(f"\n📋 INFORMAÇÕES DO MODELO:")
        print(f"   📝 Descrição: {spec.description}")
        print(f"   🔢 Versão: {spec.specificationVersion}")
        
        # Entradas e saídas
        print(f"\n📥 ENTRADAS:")
        for input_name, input_desc in model.input_description.items():
            print(f"   {input_name}: {input_desc}")
        
        print(f"\n📤 SAÍDAS:")
        for output_name, output_desc in model.output_description.items():
            print(f"   {output_name}: {output_desc}")
        
        # Tenta fazer predição
        print(f"\n🎯 TESTANDO PREDIÇÃO:")
        print(f"📸 Imagem: {test_image}")
        
        # Carrega e prepara imagem
        from PIL import Image
        import numpy as np
        
        # Carrega imagem
        pil_image = Image.open(test_image).convert('RGB')
        print(f"✅ Imagem carregada: {pil_image.size}")
        
        # Redimensiona para 224x224 (padrão YOLOv8)
        pil_image = pil_image.resize((224, 224))
        print(f"✅ Imagem redimensionada: {pil_image.size}")
        
        # Faz predição
        try:
            print("🚀 Executando predição...")
            prediction = model.predict({"image": pil_image})
            print("✅ Predição executada com sucesso!")
            
            print(f"\n📊 RESULTADOS:")
            for key, value in prediction.items():
                print(f"   {key}: {type(value)} - {str(value)[:100]}...")
                
                # Se for array, mostra estatísticas
                if hasattr(value, 'shape'):
                    print(f"      Shape: {value.shape}")
                    if len(value.shape) == 1:
                        # Vetor de probabilidades
                        max_idx = np.argmax(value)
                        max_prob = value[max_idx]
                        print(f"      Max probability: {max_prob:.4f} at index {max_idx}")
                        
                        # Top 5
                        top_indices = np.argsort(value)[::-1][:5]
                        print(f"      Top 5 índices: {top_indices}")
                        print(f"      Top 5 valores: {[value[i] for i in top_indices]}")
            
            return True
            
        except Exception as e:
            print(f"❌ Erro na predição: {e}")
            print(f"🔍 Tipo do erro: {type(e)}")
            return False
            
    except Exception as e:
        print(f"❌ Erro ao carregar modelo: {e}")
        print(f"🔍 Tipo do erro: {type(e)}")
        return False

def create_minimal_swift_test():
    """Cria versão mínima do Swift apenas para testar se o modelo funciona"""
    
    swift_code = '''import Foundation
import Vision
import CoreML
import UIKit

@objc class CoreMLClassifier: NSObject {
    private let vnModel: VNCoreMLModel
    
    override init() {
        print("🔥 SWIFT MINIMAL: Iniciando...")
        
        guard let url = Bundle.main.url(forResource: "best", withExtension: "mlpackage") else {
            print("❌ SWIFT: Modelo não encontrado")
            fatalError("Modelo não encontrado")
        }
        
        do {
            let ml = try MLModel(contentsOf: url)
            let vnm = try VNCoreMLModel(for: ml)
            vnModel = vnm
            print("✅ SWIFT MINIMAL: Modelo carregado")
        } catch {
            print("❌ SWIFT: Erro: \\(error)")
            fatalError("Erro: \\(error)")
        }
        
        super.init()
    }
    
    @objc func classifyImage(atPath path: String, topK: Int = 5, completion: @escaping ([[String: Any]]) -> Void) {
        print("🚀 SWIFT MINIMAL: classifyImage")
        
        guard let img = UIImage(contentsOfFile: path),
              let cg = img.cgImage else {
            print("❌ SWIFT: Falha na imagem")
            completion([])
            return
        }
        
        print("✅ SWIFT: Imagem: \\(cg.width)x\\(cg.height)")
        
        let req = VNCoreMLRequest(model: vnModel) { request, error in
            print("🎯 SWIFT: Callback executado")
            
            if let error = error {
                print("❌ SWIFT: ERRO: \\(error)")
                completion([])
                return
            }
            
            print("📊 SWIFT: request.results = \\(request.results?.count ?? -1) itens")
            
            // Log RAW dos resultados
            if let results = request.results {
                print("📋 SWIFT: Tipos dos resultados:")
                for (i, result) in results.enumerated() {
                    print("   \\(i): \\(type(of: result))")
                }
            }
            
            // Tenta VNClassificationObservation
            if let classifications = request.results as? [VNClassificationObservation] {
                print("✅ SWIFT: \\(classifications.count) classificações")
                
                if classifications.isEmpty {
                    print("⚠️ SWIFT: LISTA VAZIA!")
                } else {
                    print("🎯 SWIFT: Primeira: \\(classifications[0].identifier) = \\(classifications[0].confidence)")
                    
                    let top = classifications.prefix(topK).map { obs in
                        return ["label": obs.identifier, "confidence": obs.confidence] as [String: Any]
                    }
                    
                    completion(Array(top))
                    return
                }
            } else {
                print("❌ SWIFT: NÃO é VNClassificationObservation!")
            }
            
            completion([])
        }
        
        req.imageCropAndScaleOption = .centerCrop
        
        let handler = VNImageRequestHandler(cgImage: cg, orientation: .up)
        
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                try handler.perform([req])
            } catch {
                print("❌ SWIFT: Erro perform: \\(error)")
                completion([])
            }
        }
    }
    
    @objc func isAvailable() -> Bool {
        return true
    }
}'''
    
    output_path = "/Users/ceogrouppra/projects/IA/IA-dog_breed/mobile/dog_breed_app_new/ios/Runner/CoreMLClassifier_Minimal.swift"
    
    try:
        with open(output_path, 'w') as f:
            f.write(swift_code)
        print(f"\n📝 CoreMLClassifier_Minimal.swift criado!")
        print(f"💾 Local: {output_path}")
        
        print(f"\n🎯 TESTE ALTERNATIVO:")
        print("1. Use CoreMLClassifier_Minimal.swift")
        print("2. Rebuild e teste")
        print("3. Logs mais simples e diretos")
        
    except Exception as e:
        print(f"❌ Erro ao criar arquivo: {e}")

def main():
    """Função principal"""
    print("🔍 DIAGNÓSTICO AVANÇADO DO PROBLEMA COREML")
    print("=" * 60)
    
    # Testa modelo CoreML no macOS
    macos_works = test_coreml_on_macos()
    
    if macos_works:
        print(f"\n✅ MODELO FUNCIONA NO MACOS!")
        print("🔍 Problema é específico do iOS/Vision framework")
        print("💡 Possíveis causas:")
        print("   • Diferença entre coremltools e Vision")
        print("   • Problema no formato da imagem")
        print("   • Bug no código Swift")
    else:
        print(f"\n❌ MODELO NÃO FUNCIONA NO MACOS!")
        print("🔍 Problema é com o modelo CoreML")
        print("💡 Soluções:")
        print("   • Re-exportar modelo")
        print("   • Verificar compatibilidade")
        print("   • Usar modelo PyTorch original")
    
    # Cria versão minimal do Swift
    create_minimal_swift_test()
    
    print(f"\n🎯 PRÓXIMOS PASSOS:")
    print("=" * 40)
    print("1. Verificar se modelo funciona no macOS")
    print("2. Se funcionar, problema é no iOS")
    print("3. Se não funcionar, re-exportar modelo")
    print("4. Usar CoreMLClassifier_Minimal.swift para teste")

if __name__ == "__main__":
    main()
