#!/usr/bin/env python3
"""
Script para debug específico do modelo iOS
Compara modelos e gera versão atualizada
"""

import json
import shutil
import os
from pathlib import Path
from datetime import datetime

def compare_models():
    """Compara modelo atual vs modelo no iOS"""
    
    # Caminhos dos modelos
    current_model = Path("runs/classify/no_chihuahua_test/weights/best.mlpackage")
    ios_model = Path("/Users/ceogrouppra/projects/IA/IA-dog_breed/mobile/dog_breed_app_new/ios/Runner/Models/best.mlpackage")
    
    print("🔍 COMPARANDO MODELOS:")
    print("=" * 50)
    
    # Informações do modelo atual
    if current_model.exists():
        current_size = sum(f.stat().st_size for f in current_model.rglob('*') if f.is_file()) / (1024*1024)
        current_weight = current_model / "Data/com.apple.CoreML/weights/weight.bin"
        current_weight_size = current_weight.stat().st_size / (1024*1024) if current_weight.exists() else 0
        
        print(f"✅ MODELO ATUAL (YOLO):")
        print(f"   📁 {current_model}")
        print(f"   📊 Tamanho total: {current_size:.1f} MB")
        print(f"   ⚖️  Pesos: {current_weight_size:.1f} MB")
        print(f"   📅 Modificado: {datetime.fromtimestamp(current_model.stat().st_mtime)}")
    else:
        print(f"❌ MODELO ATUAL não encontrado: {current_model}")
    
    # Informações do modelo iOS
    if ios_model.exists():
        ios_size = sum(f.stat().st_size for f in ios_model.rglob('*') if f.is_file()) / (1024*1024)
        ios_weight = ios_model / "Data/com.apple.CoreML/weights/weight.bin"
        ios_weight_size = ios_weight.stat().st_size / (1024*1024) if ios_weight.exists() else 0
        
        print(f"\n📱 MODELO iOS (FLUTTER):")
        print(f"   📁 {ios_model}")
        print(f"   📊 Tamanho total: {ios_size:.1f} MB")
        print(f"   ⚖️  Pesos: {ios_weight_size:.1f} MB")
        print(f"   📅 Modificado: {datetime.fromtimestamp(ios_model.stat().st_mtime)}")
        
        # Verifica se são diferentes
        if abs(current_size - ios_size) > 0.1:
            print(f"\n⚠️  MODELOS SÃO DIFERENTES!")
            print(f"   📊 Diferença: {abs(current_size - ios_size):.1f} MB")
            return True
        else:
            print(f"\n✅ Modelos têm tamanho similar")
            return False
    else:
        print(f"❌ MODELO iOS não encontrado: {ios_model}")
        return True

def test_ios_model_with_python():
    """Testa o modelo que está no iOS usando Python"""
    ios_model = Path("/Users/ceogrouppra/projects/IA/IA-dog_breed/mobile/dog_breed_app_new/ios/Runner/Models/best.mlpackage")
    
    if not ios_model.exists():
        print("❌ Modelo iOS não encontrado")
        return
    
    print("\n🧪 TESTANDO MODELO DO iOS:")
    print("=" * 50)
    
    try:
        # Importa dependências
        from ultralytics import YOLO
        import tempfile
        import shutil
        
        # Cria cópia temporária do modelo iOS
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_model = Path(temp_dir) / "ios_model.mlpackage"
            shutil.copytree(ios_model, temp_model)
            
            # Tenta converter de volta para .pt para testar
            print("🔄 Tentando carregar modelo iOS...")
            
            # Como CoreML não pode ser carregado diretamente pelo YOLO,
            # vamos verificar apenas a estrutura
            print("📋 Estrutura do modelo iOS:")
            for root, dirs, files in os.walk(ios_model):
                level = root.replace(str(ios_model), '').count(os.sep)
                indent = '  ' * level
                print(f"{indent}{os.path.basename(root)}/")
                subindent = '  ' * (level + 1)
                for file in files:
                    file_path = Path(root) / file
                    size_kb = file_path.stat().st_size / 1024
                    print(f"{subindent}{file} ({size_kb:.1f} KB)")
            
            # Verifica manifest
            manifest_path = ios_model / "Manifest.json"
            if manifest_path.exists():
                with open(manifest_path, 'r') as f:
                    manifest = json.load(f)
                print(f"\n📄 Manifest do modelo iOS:")
                print(json.dumps(manifest, indent=2))
            
    except Exception as e:
        print(f"❌ Erro ao testar modelo iOS: {e}")

def update_ios_model():
    """Atualiza o modelo no projeto iOS"""
    current_model = Path("runs/classify/no_chihuahua_test/weights/best.mlpackage")
    ios_model = Path("/Users/ceogrouppra/projects/IA/IA-dog_breed/mobile/dog_breed_app_new/ios/Runner/Models/best.mlpackage")
    
    print("\n🔄 ATUALIZANDO MODELO NO iOS:")
    print("=" * 50)
    
    if not current_model.exists():
        print(f"❌ Modelo atual não encontrado: {current_model}")
        return False
    
    try:
        # Backup do modelo atual
        backup_path = ios_model.parent / f"best_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mlpackage"
        if ios_model.exists():
            print(f"💾 Fazendo backup: {backup_path}")
            shutil.copytree(ios_model, backup_path)
            shutil.rmtree(ios_model)
        
        # Copia novo modelo
        print(f"📥 Copiando novo modelo...")
        print(f"   📁 De: {current_model}")
        print(f"   📁 Para: {ios_model}")
        shutil.copytree(current_model, ios_model)
        
        # Verifica a cópia
        new_size = sum(f.stat().st_size for f in ios_model.rglob('*') if f.is_file()) / (1024*1024)
        print(f"✅ Modelo atualizado com sucesso!")
        print(f"   📊 Novo tamanho: {new_size:.1f} MB")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro ao atualizar modelo: {e}")
        return False

def create_debug_swift():
    """Cria versão melhorada do código Swift para debug"""
    
    swift_code = '''import Foundation
import Vision
import CoreML
import UIKit

@objc class CoreMLClassifier: NSObject {
    private let vnModel: VNCoreMLModel
    
    override init() {
        print("🔥 SWIFT: CoreMLClassifier.init() INICIADO")
        
        // Log de todos os recursos disponíveis
        print("🔍 SWIFT: Listando todos os recursos .mlpackage no bundle:")
        if let packagePaths = Bundle.main.paths(forResourcesOfType: "mlpackage", inDirectory: nil) {
            for (index, path) in packagePaths.enumerated() {
                print("   \\(index + 1). \\(path)")
                
                // Verifica tamanho do arquivo
                if let attrs = try? FileManager.default.attributesOfItem(atPath: path),
                   let size = attrs[.size] as? Int64 {
                    let sizeMB = Double(size) / (1024 * 1024)
                    print("      📊 Tamanho: \\(String(format: "%.1f", sizeMB)) MB")
                }
            }
        } else {
            print("❌ SWIFT: Nenhum .mlpackage encontrado no bundle!")
        }
        
        // Tenta carregar o modelo com logs detalhados
        guard let url = Bundle.main.url(forResource: "best", withExtension: "mlpackage") else {
            print("❌ SWIFT: URL para 'best.mlpackage' não encontrada")
            print("🔍 SWIFT: Verificando bundle resources:")
            if let resourcePath = Bundle.main.resourcePath {
                print("   📁 Resource path: \\(resourcePath)")
                do {
                    let contents = try FileManager.default.contentsOfDirectory(atPath: resourcePath)
                    print("   📋 Conteúdo do bundle:")
                    for item in contents.prefix(10) {
                        print("      - \\(item)")
                    }
                } catch {
                    print("   ❌ Erro ao listar conteúdo: \\(error)")
                }
            }
            fatalError("Modelo best.mlpackage não encontrado no bundle")
        }
        
        print("✅ SWIFT: URL encontrada: \\(url)")
        print("🔍 SWIFT: Verificando se arquivo existe: \\(FileManager.default.fileExists(atPath: url.path))")
        
        do {
            print("🔄 SWIFT: Carregando MLModel...")
            let ml = try MLModel(contentsOf: url)
            print("✅ SWIFT: MLModel carregado com sucesso!")
            print("📊 SWIFT: Descrição do modelo: \\(ml.modelDescription)")
            
            // Log das especificações do modelo
            let description = ml.modelDescription
            print("🧠 SWIFT: Metadados do modelo:")
            print("   📝 Autor: \\(description.metadata[.author] ?? "N/A")")
            print("   📅 Versão: \\(description.metadata[.versionString] ?? "N/A")")
            print("   📋 Descrição: \\(description.metadata[.description] ?? "N/A")")
            
            // Log das características de entrada e saída
            if let inputDescription = description.inputDescriptionsByName.first {
                print("📥 SWIFT: Input: \\(inputDescription.key) - \\(inputDescription.value)")
            }
            if let outputDescription = description.outputDescriptionsByName.first {
                print("📤 SWIFT: Output: \\(outputDescription.key) - \\(outputDescription.value)")
            }
            
            print("🔄 SWIFT: Criando VNCoreMLModel...")
            let vnm = try VNCoreMLModel(for: ml)
            vnModel = vnm
            print("✅ SWIFT: VNCoreMLModel criado com sucesso!")
            
        } catch {
            print("❌ SWIFT: Erro ao carregar modelo: \\(error)")
            print("🔍 SWIFT: Detalhes do erro: \\(error.localizedDescription)")
            if let coreMLError = error as? MLModelError {
                print("🔍 SWIFT: MLModelError específico: \\(coreMLError)")
            }
            fatalError("Falha ao carregar modelo: \\(error)")
        }
        
        super.init()
        
        // Configurações específicas do iOS
        if #available(iOS 13.0, *) {
            vnModel.inputImageFeatureName = "image"
            print("✅ SWIFT: inputImageFeatureName configurado para iOS 13+")
        }
        
        print("🎉 SWIFT: CoreMLClassifier inicializado com SUCESSO!")
    }
    
    @objc func classifyImage(atPath path: String, topK: Int = 5, completion: @escaping ([[String: Any]]) -> Void) {
        print("🚀 SWIFT: classifyImage iniciado")
        print("📁 SWIFT: Caminho da imagem: \\(path)")
        print("🔢 SWIFT: TopK solicitado: \\(topK)")
        
        // Verifica se arquivo existe
        guard FileManager.default.fileExists(atPath: path) else {
            print("❌ SWIFT: Arquivo não existe: \\(path)")
            completion([])
            return
        }
        
        // Carrega UIImage
        guard let img = UIImage(contentsOfFile: path) else {
            print("❌ SWIFT: Falha ao carregar UIImage do caminho: \\(path)")
            completion([])
            return
        }
        
        print("✅ SWIFT: UIImage carregada - \\(img.size.width)x\\(img.size.height)")
        
        // Converte para CGImage
        guard let cg = img.cgImage else {
            print("❌ SWIFT: Falha ao obter CGImage da UIImage")
            completion([])
            return
        }
        
        print("✅ SWIFT: CGImage obtida - \\(cg.width)x\\(cg.height)")
        
        // Cria requisição Vision
        let req = VNCoreMLRequest(model: vnModel) { request, error in
            print("🎯 SWIFT: Callback da classificação executado")
            
            if let error = error {
                print("❌ SWIFT: Erro na classificação: \\(error.localizedDescription)")
                DispatchQueue.main.async {
                    completion([])
                }
                return
            }
            
            print("✅ SWIFT: Classificação executada sem erros")
            
            guard let results = request.results as? [VNClassificationObservation] else {
                print("❌ SWIFT: Falha ao converter resultados para VNClassificationObservation")
                print("🔍 SWIFT: Tipo dos resultados: \\(type(of: request.results))")
                print("🔍 SWIFT: Resultados: \\(request.results?.count ?? 0) itens")
                DispatchQueue.main.async {
                    completion([])
                }
                return
            }
            
            print("🎯 SWIFT: \\(results.count) classificações obtidas")
            
            // Log de todas as predições (não apenas top-K)
            print("📋 SWIFT: Todas as predições (top 10):")
            for (index, observation) in results.prefix(10).enumerated() {
                let percentage = String(format: "%.2f%%", observation.confidence * 100)
                print("   \\(index + 1). \\(observation.identifier): \\(percentage)")
            }
            
            // Verifica se há resultados suficientes
            if results.isEmpty {
                print("⚠️ SWIFT: Nenhuma classificação encontrada!")
                DispatchQueue.main.async {
                    completion([])
                }
                return
            }
            
            // Cria resposta
            let top = results.prefix(topK).map { observation in
                let result = [
                    "label": observation.identifier, 
                    "confidence": observation.confidence
                ] as [String : Any]
                return result
            }
            
            print("✅ SWIFT: \\(top.count) predições preparadas para retorno")
            
            DispatchQueue.main.async {
                completion(Array(top))
            }
        }
        
        // Configurações da requisição
        req.imageCropAndScaleOption = .centerCrop
        print("🔧 SWIFT: Configuração centerCrop aplicada")
        
        let handler = VNImageRequestHandler(cgImage: cg, orientation: .up)
        
        DispatchQueue.global(qos: .userInitiated).async {
            print("🚀 SWIFT: Executando classificação em background...")
            do {
                try handler.perform([req])
                print("✅ SWIFT: handler.perform executado com sucesso")
            } catch {
                print("❌ SWIFT: Erro em handler.perform: \\(error.localizedDescription)")
                DispatchQueue.main.async {
                    completion([])
                }
            }
        }
    }
    
    @objc func isAvailable() -> Bool {
        print("🔍 SWIFT: isAvailable() chamado")
        return true
    }
}'''
    
    output_path = "/Users/ceogrouppra/projects/IA/IA-dog_breed/mobile/dog_breed_app_new/ios/Runner/CoreMLClassifier_Debug.swift"
    
    print(f"\n📝 CÓDIGO SWIFT MELHORADO:")
    print("=" * 50)
    print(f"💾 Salvando em: {output_path}")
    
    try:
        with open(output_path, 'w') as f:
            f.write(swift_code)
        print("✅ Arquivo Swift de debug criado!")
        print("\n📋 INSTRUÇÕES:")
        print("1. Substitua CoreMLClassifier.swift pelo CoreMLClassifier_Debug.swift")
        print("2. Rebuild o projeto iOS")
        print("3. Execute o app e observe os logs no Xcode")
        print("4. Os logs detalhados ajudarão a identificar o problema")
        
    except Exception as e:
        print(f"❌ Erro ao criar arquivo Swift: {e}")

def main():
    """Função principal"""
    print("🔍 DEBUG DO MODELO iOS")
    print("=" * 60)
    print(f"⏰ Executado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 1. Compara modelos
    models_different = compare_models()
    
    # 2. Testa modelo iOS
    test_ios_model_with_python()
    
    # 3. Pergunta se deve atualizar
    if models_different:
        print(f"\n❓ ATUALIZAR MODELO NO IOS?")
        print("O modelo atual é diferente do modelo no iOS.")
        print("Deseja atualizar? (y/n): ", end="")
        
        # Em ambiente automatizado, sempre atualizar
        update = True  # input().strip().lower() == 'y'
        
        if update:
            success = update_ios_model()
            if success:
                print("✅ Modelo atualizado! Rebuild o projeto iOS.")
            else:
                print("❌ Falha na atualização do modelo.")
        else:
            print("⏭️ Atualização cancelada pelo usuário.")
    
    # 4. Cria código Swift de debug
    create_debug_swift()
    
    print(f"\n🎯 PRÓXIMOS PASSOS:")
    print("=" * 50)
    print("1. ✅ Verificar se modelo foi atualizado")
    print("2. 🔄 Usar CoreMLClassifier_Debug.swift para logs detalhados")
    print("3. 🏗️ Rebuild projeto iOS no Xcode")
    print("4. 📱 Testar no simulador/device")
    print("5. 📋 Analisar logs detalhados para identificar problema")

if __name__ == "__main__":
    main()
