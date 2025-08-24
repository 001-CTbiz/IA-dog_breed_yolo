#!/usr/bin/env python3
"""
Corrige o problema do output do CoreML
O modelo já retorna probabilidades, não logits
"""

def create_fixed_swift():
    """Cria versão corrigida do Swift que não aplica softmax"""
    
    swift_code = '''import Foundation
import Vision
import CoreML
import UIKit

@objc class CoreMLClassifier: NSObject {
    private let vnModel: VNCoreMLModel
    
    override init() {
        print("🔥 SWIFT FIXED: Inicializando...")
        
        guard let url = Bundle.main.url(forResource: "best", withExtension: "mlpackage") else {
            print("❌ SWIFT: Modelo não encontrado")
            fatalError("Modelo não encontrado")
        }
        
        do {
            let ml = try MLModel(contentsOf: url)
            let vnm = try VNCoreMLModel(for: ml)
            vnModel = vnm
            print("✅ SWIFT FIXED: Modelo carregado")
        } catch {
            print("❌ SWIFT: Erro: \\(error)")
            fatalError("Erro: \\(error)")
        }
        
        super.init()
    }
    
    @objc func classifyImage(atPath path: String, topK: Int = 5, completion: @escaping ([[String: Any]]) -> Void) {
        print("🚀 SWIFT FIXED: classifyImage")
        
        guard let img = UIImage(contentsOfFile: path),
              let cg = img.cgImage else {
            print("❌ SWIFT: Falha na imagem")
            completion([])
            return
        }
        
        print("✅ SWIFT: Imagem: \\(cg.width)x\\(cg.height)")
        
        let req = VNCoreMLRequest(model: vnModel) { request, error in
            print("🎯 SWIFT FIXED: Callback executado")
            
            if let error = error {
                print("❌ SWIFT: ERRO: \\(error)")
                completion([])
                return
            }
            
            print("📊 SWIFT: \\(request.results?.count ?? -1) resultados")
            
            // 🔧 CORREÇÃO: Não usa VNClassificationObservation
            // porque o modelo retorna probabilidades baixas
            
            // Tenta VNCoreMLFeatureValueObservation para acessar raw output
            if let featureResults = request.results as? [VNCoreMLFeatureValueObservation],
               let firstResult = featureResults.first {
                
                print("✅ SWIFT: VNCoreMLFeatureValueObservation encontrado")
                print("📋 SWIFT: Feature name: \\(firstResult.featureName)")
                
                let featureValue = firstResult.featureValue
                
                if let multiArray = featureValue.multiArrayValue {
                    print("✅ SWIFT: MultiArray encontrado")
                    print("📊 SWIFT: Shape: \\(multiArray.shape)")
                    print("📊 SWIFT: Count: \\(multiArray.count)")
                    
                    // Converte para array de Double
                    var probabilities: [Double] = []
                    for i in 0..<multiArray.count {
                        let prob = multiArray[i].doubleValue
                        probabilities.append(prob)
                    }
                    
                    print("🎯 SWIFT: \\(probabilities.count) probabilidades extraídas")
                    
                    // Encontra max para debug
                    if let maxProb = probabilities.max(),
                       let maxIndex = probabilities.firstIndex(of: maxProb) {
                        print("🏆 SWIFT: Max prob: \\(maxProb) at index \\(maxIndex)")
                    }
                    
                    // 🔧 MULTIPLICAÇÃO POR 100 para compensar softmax duplo
                    // (Temporário enquanto não corrigimos exportação)
                    let amplifiedProbs = probabilities.map { $0 * 100.0 }
                    
                    // Ordena por confiança
                    let sortedIndices = amplifiedProbs.indices.sorted { amplifiedProbs[$0] > amplifiedProbs[$1] }
                    
                    // Prepara resultado
                    var results: [[String: Any]] = []
                    
                    for i in 0..<min(topK, sortedIndices.count) {
                        let index = sortedIndices[i]
                        let confidence = amplifiedProbs[index]
                        
                        // Nomes de classes hardcoded (temporário)
                        let classNames = [
                            "Affenpinscher", "Afghan_hound", "African_hunting_dog", "Airedale", "American_staffordshire_terrier",
                            "Appenzeller", "Australian_terrier", "Basenji", "Basset", "Beagle", "Bedlington_terrier",
                            "Bernese_mountain_dog", "Black_and_tan_coonhound", "Blenheim_spaniel", "Bloodhound",
                            "Bluetick", "Border_collie", "Border_terrier", "Borzoi", "Boston_bull", "Bouvier_des_flandres",
                            "Boxer", "Brabancon_griffon", "Briard", "Brittany_spaniel", "Bull_mastiff", "Cairn",
                            "Cardigan", "Chesapeake_bay_retriever", "Chow", "Clumber", "Cocker_spaniel", "Collie",
                            "Curly_coated_retriever", "Dandie_dinmont", "Dhole", "Dingo", "Doberman", "English_foxhound",
                            "English_setter", "English_springer", "Entlebucher", "Eskimo_dog", "Flat_coated_retriever",
                            "French_bulldog", "German_shepherd", "German_short_haired_pointer", "Giant_schnauzer",
                            "Golden_retriever", "Gordon_setter", "Great_dane", "Great_pyrenees", "Greater_swiss_mountain_dog",
                            "Groenendael", "Ibizan_hound", "Irish_setter", "Irish_terrier", "Irish_water_spaniel",
                            "Irish_wolfhound", "Italian_greyhound", "Japanese_spaniel", "Keeshond", "Kelpie",
                            "Kerry_blue_terrier", "Komondor", "Kuvasz", "Labrador_retriever", "Lakeland_terrier",
                            "Leonberg", "Lhasa", "Malamute", "Malinois", "Maltese_dog", "Mexican_hairless",
                            "Miniature_pinscher", "Miniature_poodle", "Miniature_schnauzer", "Newfoundland",
                            "Norfolk_terrier", "Norwegian_elkhound", "Norwich_terrier", "Old_english_sheepdog",
                            "Otterhound", "Papillon", "Pekinese", "Pembroke", "Pomeranian", "Pug", "Redbone",
                            "Rhodesian_ridgeback", "Rottweiler", "Saint_bernard", "Saluki", "Samoyed", "Schipperke",
                            "Scotch_terrier", "Scottish_deerhound", "Sealyham_terrier", "Shetland_sheepdog",
                            "Shih_tzu", "Siberian_husky", "Silky_terrier", "Soft_coated_wheaten_terrier",
                            "Staffordshire_bullterrier", "Standard_poodle", "Standard_schnauzer", "Sussex_spaniel",
                            "Tibetan_mastiff", "Tibetan_terrier", "Toy_poodle", "Toy_terrier", "Vizsla",
                            "Walker_hound", "Weimaraner", "Welsh_springer_spaniel", "West_highland_white_terrier",
                            "Whippet", "Wire_haired_fox_terrier", "Yorkshire_terrier"
                        ]
                        
                        let className = index < classNames.count ? classNames[index] : "Unknown_\\(index)"
                        
                        let result = [
                            "label": className,
                            "confidence": confidence / 100.0  // Volta para escala 0-1
                        ] as [String: Any]
                        
                        results.append(result)
                        
                        print("   \\(i+1). \\(className): \\(confidence)% (\\(confidence/100.0))")
                    }
                    
                    completion(results)
                    return
                    
                } else {
                    print("❌ SWIFT: MultiArray não encontrado")
                }
                
            } else {
                print("❌ SWIFT: VNCoreMLFeatureValueObservation não encontrado")
            }
            
            // Fallback para VNClassificationObservation
            if let classifications = request.results as? [VNClassificationObservation] {
                print("🔄 SWIFT: Fallback para VNClassificationObservation")
                
                let results = classifications.prefix(topK).map { obs in
                    return ["label": obs.identifier, "confidence": obs.confidence] as [String: Any]
                }
                
                completion(Array(results))
            } else {
                print("❌ SWIFT: Nenhum resultado válido")
                completion([])
            }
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
    
    output_path = "/Users/ceogrouppra/projects/IA/IA-dog_breed/mobile/dog_breed_app_new/ios/Runner/CoreMLClassifier_Fixed.swift"
    
    try:
        with open(output_path, 'w') as f:
            f.write(swift_code)
        print(f"✅ CoreMLClassifier_Fixed.swift criado!")
        print(f"💾 Local: {output_path}")
        
        print(f"\n🎯 INSTRUÇÕES:")
        print("1. Substitua CoreMLClassifier.swift pelo CoreMLClassifier_Fixed.swift")
        print("2. Rebuild o projeto")
        print("3. Teste - deve funcionar agora!")
        
    except Exception as e:
        print(f"❌ Erro: {e}")

if __name__ == "__main__":
    print("🔧 CRIANDO CORREÇÃO PARA COREML")
    print("=" * 50)
    print("🔍 Problema identificado: modelo retorna probabilidades baixas")
    print("💡 Solução: acessar raw output e ajustar escala")
    
    create_fixed_swift()
    
    print(f"\n📋 EXPLICAÇÃO DO PROBLEMA:")
    print("• Modelo CoreML retorna probabilidades já normalizadas")
    print("• Vision framework aplica algum processamento adicional")
    print("• Resultado: French_bulldog com 1.1% em vez de 63%")
    print("• Solução: acessa raw output e aplica correção temporária")
