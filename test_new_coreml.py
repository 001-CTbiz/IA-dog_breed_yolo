#!/usr/bin/env python3
"""
Testa o novo modelo CoreML exportado
"""

import coremltools as ct
from PIL import Image
import numpy as np

def test_new_coreml():
    """Testa o novo modelo CoreML"""
    
    model_path = "exports_fixed/coreml/best.mlpackage"
    test_image = "data/sample/IMG_8680.jpg"
    
    print("🧪 TESTANDO NOVO MODELO COREML")
    print("=" * 50)
    
    try:
        # Carrega modelo
        print(f"📦 Carregando: {model_path}")
        model = ct.models.MLModel(model_path)
        print("✅ Modelo carregado!")
        
        # Carrega imagem
        print(f"📸 Carregando: {test_image}")
        pil_image = Image.open(test_image).convert('RGB')
        pil_image = pil_image.resize((224, 224))
        print("✅ Imagem preparada!")
        
        # Predição
        print("🚀 Executando predição...")
        prediction = model.predict({"image": pil_image})
        print("✅ Predição executada!")
        
        # Análise dos resultados
        for key, value in prediction.items():
            print(f"\n📊 Output '{key}':")
            print(f"   Tipo: {type(value)}")
            
            if hasattr(value, 'shape'):
                print(f"   Shape: {value.shape}")
                
                if len(value.shape) == 1 and value.shape[0] == 119:
                    # Vetor de probabilidades
                    print("   🎯 Detectado vetor de probabilidades!")
                    
                    # Aplica softmax se necessário
                    if np.max(value) > 1.0:
                        probs = np.exp(value) / np.sum(np.exp(value))
                        print("   🔧 Softmax aplicado")
                    else:
                        probs = value
                    
                    # Top 5
                    top_indices = np.argsort(probs)[::-1][:5]
                    
                    print(f"   🏆 TOP 5:")
                    for i, idx in enumerate(top_indices):
                        conf = probs[idx]
                        print(f"     {i+1}. Índice {idx}: {conf:.4f} ({conf*100:.1f}%)")
                    
                    # Verifica se tem confiança > 40%
                    max_conf = np.max(probs)
                    if max_conf >= 0.4:
                        print(f"   ✅ Confiança adequada: {max_conf:.1%}")
                        return True
                    else:
                        print(f"   ⚠️  Confiança baixa: {max_conf:.1%}")
                        return False
        
        return False
        
    except Exception as e:
        print(f"❌ Erro: {e}")
        return False

if __name__ == "__main__":
    success = test_new_coreml()
    
    if success:
        print("\n🎉 MODELO FUNCIONA! Atualizando iOS...")
        
        # Copia para iOS
        import shutil
        from pathlib import Path
        
        source = Path("exports_fixed/coreml/best.mlpackage")
        dest = Path("/Users/ceogrouppra/projects/IA/IA-dog_breed/mobile/dog_breed_app_new/ios/Runner/Models/best.mlpackage")
        
        # Backup do antigo
        if dest.exists():
            backup = dest.parent / "best_old.mlpackage"
            if backup.exists():
                shutil.rmtree(backup)
            shutil.move(dest, backup)
            print(f"💾 Backup criado: {backup}")
        
        # Copia novo
        shutil.copytree(source, dest)
        print(f"✅ Novo modelo copiado para iOS!")
        print(f"📱 Rebuild o app e teste novamente!")
        
    else:
        print("\n❌ Modelo ainda não funciona. Verificar problema...")
