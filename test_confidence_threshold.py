#!/usr/bin/env python3
"""
Script para testar threshold de confiança
Identifica se o problema é threshold muito alto
"""

import json
from pathlib import Path
from ultralytics import YOLO
import yaml

def test_confidence_thresholds():
    """Testa diferentes thresholds de confiança"""
    
    model_path = "runs/classify/no_chihuahua_test/weights/best.pt"
    test_image = "data/sample/IMG_8680.jpg"
    
    print("🎯 TESTE DE THRESHOLD DE CONFIANÇA")
    print("=" * 50)
    print(f"📦 Modelo: {model_path}")
    print(f"📸 Imagem: {test_image}")
    
    # Carrega modelo
    model = YOLO(model_path)
    
    # Carrega nomes das classes
    with open("data/dataset.yaml", "r") as f:
        dataset = yaml.safe_load(f)
    class_names = dataset["names"]
    
    # Faz predição
    results = model(test_image)
    
    if results and len(results) > 0:
        result = results[0]
        if hasattr(result, 'probs') and result.probs is not None:
            probs = result.probs.data.cpu().numpy()
            
            # Testa diferentes thresholds
            thresholds = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            
            print(f"\n📊 RESULTADOS POR THRESHOLD:")
            print("-" * 60)
            
            for threshold in thresholds:
                # Filtra predições acima do threshold
                valid_indices = [i for i, prob in enumerate(probs) if prob >= threshold]
                
                if valid_indices:
                    # Ordena por confiança
                    sorted_indices = sorted(valid_indices, key=lambda i: probs[i], reverse=True)
                    top_pred = sorted_indices[0]
                    confidence = probs[top_pred]
                    class_name = class_names[top_pred]
                    
                    print(f"Threshold {threshold:3.1f}: ✅ {class_name} ({confidence*100:.1f}%)")
                else:
                    print(f"Threshold {threshold:3.1f}: ❌ Nenhuma raça identificada")
            
            # Análise detalhada das top 10
            print(f"\n🔍 TOP 10 PREDIÇÕES DETALHADAS:")
            print("-" * 60)
            
            top_indices = probs.argsort()[::-1][:10]
            for i, idx in enumerate(top_indices):
                confidence = probs[idx]
                class_name = class_names[idx]
                bar_length = int(confidence * 50)  # Barra visual de 50 chars
                bar = "█" * bar_length + "░" * (50 - bar_length)
                
                print(f"{i+1:2d}. {class_name:30s} {confidence*100:5.1f}% |{bar}|")
            
            # Recomendações
            print(f"\n💡 RECOMENDAÇÕES:")
            print("-" * 60)
            
            max_confidence = probs.max()
            max_class = class_names[probs.argmax()]
            
            if max_confidence >= 0.7:
                print("✅ Confiança alta (≥70%): Use threshold 0.6 ou 0.7")
                recommended_threshold = 0.6
            elif max_confidence >= 0.5:
                print("⚠️  Confiança média (50-70%): Use threshold 0.4 ou 0.5")
                recommended_threshold = 0.4
            elif max_confidence >= 0.3:
                print("🔴 Confiança baixa (30-50%): Use threshold 0.2 ou 0.3")
                recommended_threshold = 0.2
            else:
                print("❌ Confiança muito baixa (<30%): Modelo precisa de retreinamento")
                recommended_threshold = 0.1
            
            print(f"\n🎯 THRESHOLD RECOMENDADO: {recommended_threshold}")
            print(f"🏆 Melhor predição: {max_class} ({max_confidence*100:.1f}%)")
            
            # Gera código Flutter atualizado
            generate_flutter_fix(recommended_threshold, max_confidence)

def generate_flutter_fix(recommended_threshold, max_confidence):
    """Gera correção para o código Flutter"""
    
    print(f"\n🔧 CORREÇÃO PARA O FLUTTER:")
    print("=" * 50)
    
    if max_confidence < 0.3:
        print("⚠️  PROBLEMA PRINCIPAL: Modelo com baixa confiança")
        print("💡 SOLUÇÕES:")
        print("   1. Aguardar modelo 'mobile_optimized' terminar treinamento")
        print("   2. Usar threshold muito baixo temporariamente")
        print("   3. Mostrar aviso de baixa confiança")
    
    flutter_code = f'''
// 📝 CORREÇÃO PARA lib/services/dog_breed_classifier.dart

class DogBreedClassifier {{
  // ... código existente ...

  /// Classifica uma imagem usando o modelo CoreML
  static Future<ClassificationResult?> classifyImage(
    String imagePath, {{
    int topK = 5,
    double confidenceThreshold = {recommended_threshold}, // 🔧 THRESHOLD AJUSTADO
  }}) async {{
    try {{
      print('🎯 DogBreedClassifier: Iniciando classificação');
      print('   📁 Caminho da imagem: $imagePath');
      print('   🔢 TopK: $topK');
      print('   📊 Threshold: $confidenceThreshold'); // 🔧 LOG ADICIONADO
      
      // ... código de web ...
      
      final stopwatch = Stopwatch()..start();

      final result = await _channel.invokeMethod('classifyImage', {{
        'path': imagePath,
        'topK': topK,
      }});

      stopwatch.stop();
      print('⏱️ DogBreedClassifier: Tempo de processamento: ${{stopwatch.elapsedMilliseconds}}ms');

      print('📊 DogBreedClassifier: Resultado recebido: $result');
      
      if (result == null || result is! List) {{
        print('❌ DogBreedClassifier: Resultado inválido');
        return null;
      }}
      
      print('✅ DogBreedClassifier: Resultado é uma List com ${{result.length}} itens');

      // 🔧 FILTRO DE CONFIANÇA ADICIONADO
      final predictions = (result as List)
          .map((e) => e as Map<String, dynamic>)
          .map((map) => Prediction.fromMap(map))
          .where((prediction) => prediction.confidence >= confidenceThreshold) // 🔧 FILTRO
          .toList();

      print('🎯 DogBreedClassifier: ${{predictions.length}} predições após filtro de confiança');
      
      // 🔧 LOG DETALHADO DAS PREDIÇÕES
      for (var i = 0; i < predictions.length; i++) {{
        final pred = predictions[i];
        print('   ${{i + 1}}. ${{pred.label}}: ${{(pred.confidence * 100).toStringAsFixed(1)}}%');
      }}

      final classificationResult = ClassificationResult(
        predictions: predictions,
        imagePath: imagePath,
        timestamp: DateTime.now(),
        processingTime: stopwatch.elapsed,
      );
      
      print('✅ DogBreedClassifier: ClassificationResult criado com ${{predictions.length}} predições!');
      return classificationResult;
    }} catch (e, stackTrace) {{
      print('❌ DogBreedClassifier: Erro - $e');
      print('   StackTrace: $stackTrace');
      return null;
    }}
  }}
  
  // ... resto do código ...
}}
'''
    
    print(flutter_code)
    
    # Salva a correção em arquivo
    flutter_fix_path = "/Users/ceogrouppra/projects/IA/IA-dog_breed/mobile/dog_breed_app_new/dog_breed_classifier_fix.dart"
    try:
        with open(flutter_fix_path, 'w') as f:
            f.write(flutter_code)
        print(f"💾 Correção salva em: {flutter_fix_path}")
    except Exception as e:
        print(f"⚠️  Erro ao salvar correção: {e}")
    
    print(f"\n🎯 INSTRUÇÕES DE APLICAÇÃO:")
    print("1. Substitua o método classifyImage() no arquivo original")
    print(f"2. Use confidenceThreshold = {recommended_threshold}")
    print("3. Rebuild e teste o app")
    print("4. Monitore os logs para confirmar o funcionamento")

def main():
    """Função principal"""
    test_confidence_thresholds()

if __name__ == "__main__":
    main()
