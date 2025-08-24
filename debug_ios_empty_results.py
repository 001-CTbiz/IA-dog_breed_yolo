#!/usr/bin/env python3
"""
Script para diagnosticar problema de resultados vazios no iOS
"""

def analyze_ios_logs():
    """Analisa os logs do iOS para identificar o problema"""
    
    print("🔍 DIAGNÓSTICO: RESULTADOS VAZIOS NO IOS")
    print("=" * 60)
    
    print("📊 ANÁLISE DOS LOGS:")
    print("-" * 40)
    print("✅ Flutter está chamando o iOS corretamente")
    print("✅ Threshold (0.4) está sendo aplicado")
    print("✅ iOS está respondendo rapidamente (27-98ms)")
    print("❌ iOS está retornando lista vazia []")
    print("")
    
    print("🔍 POSSÍVEIS CAUSAS:")
    print("-" * 40)
    print("1. 🧠 Modelo CoreML não está fazendo predições")
    print("2. 🖼️  Problema no pré-processamento da imagem")
    print("3. 📊 Erro na conversão de resultados")
    print("4. 🔧 Bug no código Swift")
    print("")
    
    print("🛠️ SOLUÇÕES RECOMENDADAS:")
    print("-" * 40)
    print("1. Usar CoreMLClassifier_Debug.swift para logs detalhados")
    print("2. Verificar se o modelo está gerando predições")
    print("3. Testar com imagem de tamanho específico")
    print("4. Verificar se há erros silenciosos no Swift")

def create_enhanced_swift_debug():
    """Cria versão ainda mais detalhada do Swift para debug"""
    
    swift_code = '''import Foundation
import Vision
import CoreML
import UIKit

@objc class CoreMLClassifier: NSObject {
    private let vnModel: VNCoreMLModel
    
    override init() {
        print("🔥 SWIFT DEBUG: CoreMLClassifier.init() INICIADO")
        
        // Verifica recursos disponíveis
        if let packagePaths = Bundle.main.paths(forResourcesOfType: "mlpackage", inDirectory: nil) {
            print("📦 SWIFT: Modelos encontrados: \\(packagePaths.count)")
            for (index, path) in packagePaths.enumerated() {
                print("   \\(index + 1). \\(path)")
            }
        }
        
        guard let url = Bundle.main.url(forResource: "best", withExtension: "mlpackage") else {
            print("❌ SWIFT: best.mlpackage não encontrado")
            fatalError("Modelo não encontrado")
        }
        
        print("✅ SWIFT: URL do modelo: \\(url)")
        
        do {
            let ml = try MLModel(contentsOf: url)
            print("✅ SWIFT: MLModel carregado")
            
            // Log detalhado do modelo
            let description = ml.modelDescription
            print("📋 SWIFT: Metadados do modelo:")
            print("   📝 Descrição: \\(description.metadata[.description] ?? "N/A")")
            print("   📊 Inputs: \\(description.inputDescriptionsByName.count)")
            print("   📤 Outputs: \\(description.outputDescriptionsByName.count)")
            
            // Verifica entrada e saída
            for (name, input) in description.inputDescriptionsByName {
                print("   📥 Input '\\(name)': \\(input.type)")
                if case .image = input.type {
                    print("      🖼️ É uma imagem")
                }
            }
            
            for (name, output) in description.outputDescriptionsByName {
                print("   📤 Output '\\(name)': \\(output.type)")
                if case .multiArray(let constraint) = output.type {
                    print("      📊 MultiArray: \\(constraint)")
                }
            }
            
            let vnm = try VNCoreMLModel(for: ml)
            vnModel = vnm
            print("✅ SWIFT: VNCoreMLModel criado")
            
        } catch {
            print("❌ SWIFT: Erro ao carregar modelo: \\(error)")
            fatalError("Erro: \\(error)")
        }
        
        super.init()
        
        if #available(iOS 13.0, *) {
            vnModel.inputImageFeatureName = "image"
            print("✅ SWIFT: inputImageFeatureName configurado")
        }
        
        print("🎉 SWIFT: Inicialização completa!")
    }
    
    @objc func classifyImage(atPath path: String, topK: Int = 5, completion: @escaping ([[String: Any]]) -> Void) {
        print("")
        print("🚀 SWIFT DEBUG: classifyImage INICIADO")
        print("📁 SWIFT: Caminho: \\(path)")
        print("🔢 SWIFT: TopK: \\(topK)")
        
        // Verifica arquivo
        let fileManager = FileManager.default
        guard fileManager.fileExists(atPath: path) else {
            print("❌ SWIFT: Arquivo não existe: \\(path)")
            completion([])
            return
        }
        
        print("✅ SWIFT: Arquivo existe")
        
        // Verifica atributos do arquivo
        do {
            let attributes = try fileManager.attributesOfItem(atPath: path)
            if let size = attributes[.size] as? Int64 {
                print("📊 SWIFT: Tamanho do arquivo: \\(size) bytes")
            }
        } catch {
            print("⚠️ SWIFT: Erro ao ler atributos: \\(error)")
        }
        
        // Carrega UIImage
        guard let img = UIImage(contentsOfFile: path) else {
            print("❌ SWIFT: Falha ao carregar UIImage")
            completion([])
            return
        }
        
        print("✅ SWIFT: UIImage carregada")
        print("📐 SWIFT: Dimensões: \\(img.size.width)x\\(img.size.height)")
        print("🎨 SWIFT: Scale: \\(img.scale)")
        
        // Verifica CGImage
        guard let cg = img.cgImage else {
            print("❌ SWIFT: Falha ao obter CGImage")
            completion([])
            return
        }
        
        print("✅ SWIFT: CGImage obtida")
        print("📐 SWIFT: CGImage: \\(cg.width)x\\(cg.height)")
        print("🎨 SWIFT: Bits per component: \\(cg.bitsPerComponent)")
        print("🎨 SWIFT: Color space: \\(cg.colorSpace?.name ?? "unknown")")
        
        // Cria requisição Vision
        let req = VNCoreMLRequest(model: vnModel) { request, error in
            print("")
            print("🎯 SWIFT DEBUG: Callback da classificação")
            
            if let error = error {
                print("❌ SWIFT: ERRO na classificação: \\(error)")
                print("❌ SWIFT: Descrição: \\(error.localizedDescription)")
                DispatchQueue.main.async {
                    completion([])
                }
                return
            }
            
            print("✅ SWIFT: Classificação sem erro")
            print("🔍 SWIFT: Verificando resultados...")
            
            // Log detalhado dos resultados
            print("📊 SWIFT: request.results tipo: \\(type(of: request.results))")
            print("📊 SWIFT: request.results count: \\(request.results?.count ?? -1)")
            
            if let results = request.results {
                print("📋 SWIFT: Resultados brutos:")
                for (index, result) in results.enumerated() {
                    print("   \\(index): \\(type(of: result)) - \\(result)")
                }
            }
            
            // Tenta conversão para VNClassificationObservation
            guard let classificationResults = request.results as? [VNClassificationObservation] else {
                print("❌ SWIFT: FALHA na conversão para VNClassificationObservation")
                print("❌ SWIFT: Tipo real: \\(type(of: request.results))")
                
                // Tenta outras conversões
                if let results = request.results {
                    print("🔍 SWIFT: Tentando análise alternativa...")
                    for (index, result) in results.enumerated() {
                        print("   \\(index): \\(result)")
                        
                        // Verifica se é VNCoreMLFeatureValueObservation
                        if let featureResult = result as? VNCoreMLFeatureValueObservation {
                            print("   📊 VNCoreMLFeatureValueObservation: \\(featureResult.featureName)")
                            print("   📊 Feature value: \\(featureResult.featureValue)")
                        }
                    }
                }
                
                DispatchQueue.main.async {
                    completion([])
                }
                return
            }
            
            print("✅ SWIFT: Conversão bem-sucedida!")
            print("🎯 SWIFT: \\(classificationResults.count) classificações encontradas")
            
            if classificationResults.isEmpty {
                print("⚠️ SWIFT: NENHUMA classificação retornada pelo modelo!")
                DispatchQueue.main.async {
                    completion([])
                }
                return
            }
            
            // Log de TODAS as classificações
            print("📋 SWIFT: TODAS as classificações:")
            for (index, observation) in classificationResults.enumerated() {
                let percentage = String(format: "%.4f%%", observation.confidence * 100)
                print("   \\(index + 1). \\(observation.identifier): \\(percentage)")
                
                if index >= 9 { // Mostra apenas top 10
                    print("   ... (total: \\(classificationResults.count))")
                    break
                }
            }
            
            // Prepara resposta
            let top = classificationResults.prefix(topK).map { observation in
                let result = [
                    "label": observation.identifier,
                    "confidence": observation.confidence
                ] as [String : Any]
                return result
            }
            
            print("✅ SWIFT: \\(top.count) predições preparadas")
            print("🎯 SWIFT: Top predição: \\(classificationResults.first?.identifier ?? "N/A") (\\(String(format: "%.2f%%", (classificationResults.first?.confidence ?? 0) * 100)))")
            
            DispatchQueue.main.async {
                completion(Array(top))
            }
        }
        
        // Configurações da requisição
        req.imageCropAndScaleOption = .centerCrop
        print("🔧 SWIFT: Configuração centerCrop aplicada")
        
        // Testa diferentes orientações se necessário
        let handler = VNImageRequestHandler(cgImage: cg, orientation: .up)
        print("📐 SWIFT: Handler criado com orientação .up")
        
        DispatchQueue.global(qos: .userInitiated).async {
            print("🚀 SWIFT: Executando classificação...")
            do {
                try handler.perform([req])
                print("✅ SWIFT: handler.perform concluído")
            } catch {
                print("❌ SWIFT: ERRO em handler.perform: \\(error)")
                print("❌ SWIFT: Descrição: \\(error.localizedDescription)")
                DispatchQueue.main.async {
                    completion([])
                }
            }
        }
    }
    
    @objc func isAvailable() -> Bool {
        print("🔍 SWIFT: isAvailable() = true")
        return true
    }
}'''
    
    output_path = "/Users/ceogrouppra/projects/IA/IA-dog_breed/mobile/dog_breed_app_new/ios/Runner/CoreMLClassifier_SuperDebug.swift"
    
    print("📝 CÓDIGO SWIFT SUPER DEBUG:")
    print("=" * 50)
    print(f"💾 Salvando em: {output_path}")
    
    try:
        with open(output_path, 'w') as f:
            f.write(swift_code)
        print("✅ CoreMLClassifier_SuperDebug.swift criado!")
        
        print("\n🎯 INSTRUÇÕES URGENTES:")
        print("=" * 50)
        print("1. 🔄 SUBSTITUA CoreMLClassifier.swift pelo CoreMLClassifier_SuperDebug.swift")
        print("2. 🏗️ REBUILD o projeto iOS")
        print("3. 📱 EXECUTE o app e tire uma foto")
        print("4. 👀 OBSERVE os logs no Xcode Console")
        print("5. 📋 Os logs dirão EXATAMENTE onde está o problema")
        
        print("\n🔍 O QUE PROCURAR NOS LOGS:")
        print("-" * 40)
        print("• Se o modelo está carregando")
        print("• Se a imagem está sendo processada")
        print("• Se o modelo está gerando predições")
        print("• Se há erro na conversão de resultados")
        print("• Quantas classificações são retornadas")
        
    except Exception as e:
        print(f"❌ Erro ao criar arquivo: {e}")

def main():
    """Função principal"""
    analyze_ios_logs()
    create_enhanced_swift_debug()
    
    print(f"\n💡 DIAGNÓSTICO RÁPIDO:")
    print("=" * 50)
    print("🔍 PROBLEMA: iOS retorna [] em vez de predições")
    print("🎯 CAUSA MAIS PROVÁVEL: Modelo não está gerando predições")
    print("🛠️ SOLUÇÃO: Usar logs super detalhados para identificar onde falha")
    print("⏰ URGÊNCIA: Alta - use o CoreMLClassifier_SuperDebug.swift AGORA")

if __name__ == "__main__":
    main()
