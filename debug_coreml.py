#!/usr/bin/env python3
"""
Script para debug específico do modelo CoreML
Gera informações detalhadas para debugging no iOS
"""

import json
import os
from pathlib import Path

def analyze_coreml_model():
    """Analisa o modelo CoreML em detalhes"""
    model_path = Path("runs/classify/no_chihuahua_test/weights/best.mlpackage")
    
    if not model_path.exists():
        print(f"❌ Modelo não encontrado: {model_path}")
        return
    
    print(f"🍎 Analisando modelo CoreML: {model_path}")
    print("=" * 60)
    
    # Estrutura do diretório
    print("📁 ESTRUTURA DO MODELO:")
    for root, dirs, files in os.walk(model_path):
        level = root.replace(str(model_path), '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        sub_indent = ' ' * 2 * (level + 1)
        for file in files:
            file_path = Path(root) / file
            size_kb = file_path.stat().st_size / 1024
            print(f"{sub_indent}{file} ({size_kb:.1f} KB)")
    
    # Verifica arquivos específicos
    manifest_path = model_path / "Manifest.json"
    model_file = model_path / "Data" / "com.apple.CoreML" / "model.mlmodel"
    
    print(f"\n📋 ARQUIVOS IMPORTANTES:")
    print(f"  Manifest.json: {'✅' if manifest_path.exists() else '❌'}")
    print(f"  model.mlmodel: {'✅' if model_file.exists() else '❌'}")
    
    # Lê o manifest se existir
    if manifest_path.exists():
        try:
            with open(manifest_path, 'r') as f:
                manifest = json.load(f)
            print(f"\n📄 MANIFEST.JSON:")
            print(json.dumps(manifest, indent=2))
        except Exception as e:
            print(f"⚠️  Erro ao ler manifest: {e}")
    
    # Informações para o iOS
    print(f"\n📱 INFORMAÇÕES PARA iOS:")
    print("=" * 40)
    print(f"🔹 Nome do arquivo: best.mlpackage")
    print(f"🔹 Caminho completo: {model_path.absolute()}")
    print(f"🔹 Tamanho total: {sum(f.stat().st_size for f in model_path.rglob('*') if f.is_file()) / (1024*1024):.1f} MB")
    
    # Gera código Swift atualizado
    print(f"\n📝 CÓDIGO SWIFT RECOMENDADO:")
    print("=" * 40)
    swift_code = '''
// 1. Verificação de existência do modelo
override init() {
    // Adicione logs detalhados
    print("🔍 SWIFT: Verificando modelos disponíveis...")
    
    // Lista todos os recursos .mlpackage
    if let packagePaths = Bundle.main.paths(forResourcesOfType: "mlpackage", inDirectory: nil) {
        print("📦 Modelos .mlpackage encontrados:")
        for path in packagePaths {
            print("   - \\(path)")
        }
    } else {
        print("❌ Nenhum .mlpackage encontrado no bundle")
    }
    
    // Tenta carregar o modelo MLPackage
    guard let url = Bundle.main.url(forResource: "best", withExtension: "mlpackage") else {
        print("❌ URL do modelo não encontrada")
        fatalError("Modelo best.mlpackage não encontrado no bundle")
    }
    
    print("✅ URL encontrada: \\(url)")
    
    do {
        let ml = try MLModel(contentsOf: url)
        print("✅ MLModel carregado com sucesso")
        print("📊 Descrição: \\(ml.modelDescription)")
        
        let vnm = try VNCoreMLModel(for: ml)
        vnModel = vnm
        print("✅ VNCoreMLModel criado com sucesso")
        
    } catch {
        print("❌ Erro ao carregar modelo: \\(error)")
        fatalError("Falha ao carregar modelo: \\(error)")
    }
    
    super.init()
    print("🧠 CoreMLClassifier inicializado com sucesso!")
}

// 2. Verificação de classificação com logs detalhados
@objc func classifyImage(atPath path: String, topK: Int = 5, completion: @escaping ([[String: Any]]) -> Void) {
    print("🔍 SWIFT: Iniciando classificação...")
    print("🔍 SWIFT: Caminho da imagem: \\(path)")
    
    guard let img = UIImage(contentsOfFile: path) else {
        print("❌ SWIFT: Falha ao carregar UIImage")
        completion([])
        return
    }
    
    print("✅ SWIFT: UIImage carregada - \\(img.size)")
    
    guard let cg = img.cgImage else {
        print("❌ SWIFT: Falha ao obter CGImage")
        completion([])
        return
    }
    
    print("✅ SWIFT: CGImage obtida - \\(cg.width)x\\(cg.height)")
    
    let req = VNCoreMLRequest(model: vnModel) { request, error in
        if let error = error {
            print("❌ SWIFT: Erro na classificação: \\(error)")
            DispatchQueue.main.async { completion([]) }
            return
        }
        
        print("✅ SWIFT: Classificação executada com sucesso")
        
        guard let results = request.results as? [VNClassificationObservation] else {
            print("❌ SWIFT: Falha ao converter resultados")
            DispatchQueue.main.async { completion([]) }
            return
        }
        
        print("🎯 SWIFT: \\(results.count) resultados obtidos")
        
        let top = results.prefix(topK).map { observation in
            print("   📊 SWIFT: \\(observation.identifier): \\(observation.confidence)")
            return [
                "label": observation.identifier, 
                "confidence": observation.confidence
            ] as [String : Any]
        }
        
        DispatchQueue.main.async {
            completion(Array(top))
        }
    }
    
    req.imageCropAndScaleOption = .centerCrop
    print("🔧 SWIFT: Configuração da requisição definida")
    
    let handler = VNImageRequestHandler(cgImage: cg, orientation: .up)
    
    DispatchQueue.global(qos: .userInitiated).async {
        do {
            print("🚀 SWIFT: Executando classificação...")
            try handler.perform([req])
        } catch {
            print("❌ SWIFT: Erro na execução: \\(error)")
            DispatchQueue.main.async { completion([]) }
        }
    }
}
'''
    
    print(swift_code)
    
    # Checklist de debugging
    print(f"\n✅ CHECKLIST DE DEBUGGING:")
    print("=" * 40)
    print("□ 1. Modelo best.mlpackage está no bundle do iOS")
    print("□ 2. Bundle target inclui o arquivo .mlpackage")
    print("□ 3. Logs detalhados estão habilitados")
    print("□ 4. Teste com imagem de 224x224 pixels")
    print("□ 5. Verificar se a imagem está sendo carregada corretamente")
    print("□ 6. Conferir se os resultados estão sendo retornados")
    
    print(f"\n🔧 COMANDOS ÚTEIS:")
    print("=" * 40)
    print("# Copiar modelo para iOS project:")
    print(f"cp -r {model_path} /path/to/ios/project/Resources/")
    print()
    print("# Verificar modelo no simulador iOS:")
    print("xcrun simctl list devices")

if __name__ == "__main__":
    analyze_coreml_model()
