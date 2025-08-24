#!/usr/bin/env python3
"""
Teste detalhado do modelo CoreML
"""

import coremltools as ct
from PIL import Image
import numpy as np
import yaml

def test_coreml_detailed():
    """Teste detalhado do modelo CoreML"""
    
    model_path = "exports_fixed/coreml/best.mlpackage"
    test_image = "data/sample/IMG_8680.jpg"
    
    print("🧪 TESTE DETALHADO DO COREML")
    print("=" * 50)
    
    # Carrega nomes das classes
    with open("data/dataset.yaml", "r") as f:
        dataset = yaml.safe_load(f)
    class_names = dataset["names"]
    
    try:
        # Carrega modelo
        model = ct.models.MLModel(model_path)
        print("✅ Modelo carregado!")
        
        # Carrega imagem
        pil_image = Image.open(test_image).convert('RGB')
        pil_image = pil_image.resize((224, 224))
        print("✅ Imagem preparada!")
        
        # Predição
        prediction = model.predict({"image": pil_image})
        
        # Análise dos resultados
        for key, value in prediction.items():
            print(f"\n📊 Output '{key}':")
            print(f"   Shape: {value.shape}")
            print(f"   Min: {np.min(value):.4f}")
            print(f"   Max: {np.max(value):.4f}")
            print(f"   Sum: {np.sum(value):.4f}")
            
            # Pega o vetor (remove dimensão batch)
            if len(value.shape) == 2:
                logits = value[0]  # Remove batch dimension
            else:
                logits = value
            
            print(f"   Logits shape: {logits.shape}")
            print(f"   Sample values: {logits[:5]}")
            
            # Aplica softmax
            exp_logits = np.exp(logits - np.max(logits))  # Numerical stability
            probs = exp_logits / np.sum(exp_logits)
            
            print(f"   Softmax sum: {np.sum(probs):.6f}")
            print(f"   Max prob: {np.max(probs):.4f}")
            
            # Top 5
            top_indices = np.argsort(probs)[::-1][:5]
            
            print(f"\n🏆 TOP 5 PREDIÇÕES:")
            for i, idx in enumerate(top_indices):
                conf = probs[idx]
                class_name = class_names.get(idx, f"Class_{idx}")
                print(f"   {i+1}. {class_name}: {conf:.4f} ({conf*100:.1f}%)")
            
            # Verifica confiança
            max_conf = np.max(probs)
            best_class = class_names.get(top_indices[0], f"Class_{top_indices[0]}")
            
            print(f"\n🎯 RESULTADO:")
            print(f"   Melhor predição: {best_class}")
            print(f"   Confiança: {max_conf:.1%}")
            
            if max_conf >= 0.4:
                print(f"   ✅ Confiança adequada para threshold 0.4")
                return True, best_class, max_conf
            else:
                print(f"   ⚠️  Confiança baixa")
                return False, best_class, max_conf
                
    except Exception as e:
        print(f"❌ Erro: {e}")
        return False, None, 0

if __name__ == "__main__":
    success, best_class, confidence = test_coreml_detailed()
    
    print(f"\n📋 RESUMO:")
    print("=" * 30)
    
    if success:
        print(f"✅ Modelo FUNCIONA!")
        print(f"🎯 Predição: {best_class} ({confidence:.1%})")
        print(f"🚀 Atualizando modelo no iOS...")
        
        # Atualiza modelo no iOS
        import shutil
        from pathlib import Path
        
        source = Path("exports_fixed/coreml/best.mlpackage")
        dest = Path("/Users/ceogrouppra/projects/IA/IA-dog_breed/mobile/dog_breed_app_new/ios/Runner/Models/best.mlpackage")
        
        # Backup
        if dest.exists():
            backup = dest.parent / "best_old.mlpackage"
            if backup.exists():
                shutil.rmtree(backup)
            shutil.move(dest, backup)
            print(f"💾 Backup: best_old.mlpackage")
        
        # Copia novo
        shutil.copytree(source, dest)
        print(f"✅ Modelo atualizado no iOS!")
        
        print(f"\n🎯 PRÓXIMOS PASSOS:")
        print("1. 🏗️ Rebuild o app Flutter")
        print("2. 📱 Teste no simulador/device")
        print("3. 👀 Observe logs para confirmar funcionamento")
        
    else:
        print(f"❌ Modelo NÃO funciona adequadamente")
        print(f"🎯 Melhor predição: {best_class} ({confidence:.1%})")
        print(f"💡 Considere treinar modelo melhor")
