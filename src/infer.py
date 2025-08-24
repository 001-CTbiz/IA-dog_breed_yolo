"""
Script para inferência de classificação de raças de cães com YOLOv8
Suporta inferência em imagens individuais, batches e diretórios
"""

import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json
from datetime import datetime
import time

try:
    from ultralytics import YOLO
    from PIL import Image
    import torch
except ImportError as e:
    print(f"❌ Erro de importação: {e}")
    print("Execute: pip install ultralytics Pillow torch")
    sys.exit(1)


class DogBreedPredictor:
    """Classe para predição de raças de cães usando YOLOv8"""
    
    def __init__(self, weights_path: str, device: str = "auto"):
        """
        Inicializa o preditor
        
        Args:
            weights_path: Caminho para o modelo treinado (.pt)
            device: Device para inferência (auto, cpu, cuda, mps)
        """
        self.weights_path = Path(weights_path)
        self.device = device
        self.model = None
        self.class_names = {}
        
        self._load_model()
        self._load_class_names()
    
    def _load_model(self) -> None:
        """Carrega o modelo YOLOv8"""
        try:
            print(f"🤖 Carregando modelo: {self.weights_path}")
            self.model = YOLO(str(self.weights_path))
            
            # Configura device
            if self.device != "auto":
                self.model.to(self.device)
            
            print(f"✅ Modelo carregado com sucesso")
            
            # Informações do modelo
            if hasattr(self.model, 'model') and hasattr(self.model.model, 'nc'):
                num_classes = self.model.model.nc
                print(f"📊 Número de classes: {num_classes}")
            
        except Exception as e:
            print(f"❌ Erro ao carregar modelo: {e}")
            raise
    
    def _load_class_names(self) -> None:
        """Carrega nomes das classes"""
        try:
            # Tenta carregar do modelo
            if hasattr(self.model, 'names') and self.model.names:
                self.class_names = self.model.names
                print(f"📋 {len(self.class_names)} classes carregadas do modelo")
                return
            
            # Fallback: criar nomes baseados em índices
            if hasattr(self.model, 'model') and hasattr(self.model.model, 'nc'):
                num_classes = self.model.model.nc
                self.class_names = {i: f"class_{i}" for i in range(num_classes)}
                print(f"📋 {num_classes} classes criadas com índices")
                return
            
            # Fallback: tenta encontrar dataset.yaml
            possible_paths = [
                self.weights_path.parent.parent / "dataset.yaml",
                Path("data/dataset.yaml"),
                Path("dataset.yaml")
            ]
            
            for yaml_path in possible_paths:
                if yaml_path.exists():
                    # Aqui você poderia parsear o YAML, mas por simplicidade
                    # vamos usar os nomes do modelo
                    break
            
            if not self.class_names:
                print("⚠️  Nomes das classes não encontrados, usando índices")
                
        except Exception as e:
            print(f"⚠️  Erro ao carregar nomes das classes: {e}")
            # Fallback final: criar dicionário vazio
            self.class_names = {}
    
    def predict_image(
        self, 
        image_path: str, 
        topk: int = 5, 
        conf_threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Prediz a raça de cão em uma imagem
        
        Args:
            image_path: Caminho para a imagem
            topk: Número de predições top-k
            conf_threshold: Threshold mínimo de confiança
            
        Returns:
            Lista de predições ordenadas por confiança
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            raise FileNotFoundError(f"Imagem não encontrada: {image_path}")
        
        try:
            # Realiza predição
            start_time = time.time()
            results = self.model(str(image_path))
            inference_time = time.time() - start_time
            
            # Processa resultados
            predictions = []
            
            if results and len(results) > 0:
                result = results[0]
                
                # YOLOv8 classificação retorna probabilidades
                if hasattr(result, 'probs') and result.probs is not None:
                    probs = result.probs.data.cpu().numpy()
                    
                    # Ordena por confiança
                    top_indices = probs.argsort()[::-1][:topk]
                    
                    for idx in top_indices:
                        confidence = float(probs[idx])
                        
                        if confidence >= conf_threshold:
                            class_name = self.class_names.get(idx, f"class_{idx}")
                            
                            predictions.append({
                                "class_id": int(idx),
                                "class_name": class_name,
                                "confidence": confidence,
                                "confidence_percent": confidence * 100
                            })
            
            # Adiciona metadados
            metadata = {
                "image_path": str(image_path),
                "image_size": self._get_image_size(image_path),
                "inference_time_ms": inference_time * 1000,
                "model_path": str(self.weights_path),
                "timestamp": datetime.now().isoformat(),
                "predictions": predictions
            }
            
            return metadata
            
        except Exception as e:
            print(f"❌ Erro na predição: {e}")
            raise
    
    def _get_image_size(self, image_path: Path) -> Tuple[int, int]:
        """Obtém dimensões da imagem"""
        try:
            with Image.open(image_path) as img:
                return img.size  # (width, height)
        except Exception:
            return (0, 0)
    
    def predict_batch(
        self, 
        image_paths: List[str], 
        topk: int = 5,
        conf_threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Prediz raças para múltiplas imagens
        
        Args:
            image_paths: Lista de caminhos para imagens
            topk: Número de predições top-k
            conf_threshold: Threshold mínimo de confiança
            
        Returns:
            Lista de resultados para cada imagem
        """
        results = []
        
        print(f"🔄 Processando {len(image_paths)} imagens...")
        
        for i, image_path in enumerate(image_paths, 1):
            try:
                result = self.predict_image(image_path, topk, conf_threshold)
                results.append(result)
                
                if i % 10 == 0 or i == len(image_paths):
                    print(f"Processado: {i}/{len(image_paths)}")
                    
            except Exception as e:
                print(f"❌ Erro em {image_path}: {e}")
                results.append({
                    "image_path": str(image_path),
                    "error": str(e),
                    "predictions": []
                })
        
        return results
    
    def predict_directory(
        self, 
        directory: str, 
        topk: int = 5,
        conf_threshold: float = 0.0,
        recursive: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Prediz raças para todas as imagens em um diretório
        
        Args:
            directory: Diretório com imagens
            topk: Número de predições top-k
            conf_threshold: Threshold mínimo de confiança
            recursive: Buscar recursivamente em subdiretórios
            
        Returns:
            Lista de resultados para cada imagem
        """
        directory = Path(directory)
        
        if not directory.exists():
            raise FileNotFoundError(f"Diretório não encontrado: {directory}")
        
        # Busca imagens
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp']
        image_paths = []
        
        for ext in image_extensions:
            if recursive:
                image_paths.extend(list(directory.rglob(ext)))
            else:
                image_paths.extend(list(directory.glob(ext)))
        
        if not image_paths:
            print(f"⚠️  Nenhuma imagem encontrada em: {directory}")
            return []
        
        print(f"📁 Encontradas {len(image_paths)} imagens em: {directory}")
        
        return self.predict_batch([str(p) for p in image_paths], topk, conf_threshold)


def print_predictions(results: Dict[str, Any], show_all: bool = False) -> None:
    """
    Imprime resultados de predição formatados
    
    Args:
        results: Resultado da predição
        show_all: Mostrar todas as predições ou apenas a principal
    """
    print(f"\n📸 Imagem: {results['image_path']}")
    
    if 'error' in results:
        print(f"❌ Erro: {results['error']}")
        return
    
    predictions = results.get('predictions', [])
    
    if not predictions:
        print("⚠️  Nenhuma predição encontrada")
        return
    
    # Mostra imagem info
    size = results.get('image_size', (0, 0))
    inference_time = results.get('inference_time_ms', 0)
    print(f"📐 Dimensões: {size[0]}x{size[1]} pixels")
    print(f"⚡ Tempo de inferência: {inference_time:.1f}ms")
    
    # Mostra predições
    print(f"🏆 Top predições:")
    
    for i, pred in enumerate(predictions[:5 if not show_all else len(predictions)], 1):
        confidence = pred['confidence_percent']
        class_name = pred['class_name']
        
        # Formatação com emoji baseada na confiança
        if confidence >= 80:
            emoji = "🟢"
        elif confidence >= 60:
            emoji = "🟡"
        else:
            emoji = "🔴"
        
        # Remove prefixo do dataset se presente
        display_name = class_name.replace('n02', '').strip('-_')
        display_name = display_name.replace('_', ' ').title()
        
        print(f"  {i}. {emoji} {display_name}: {confidence:.1f}%")

def save_results(results: List[Dict[str, Any]], output_path: str) -> None:
    """
    Salva resultados em arquivo JSON
    
    Args:
        results: Lista de resultados
        output_path: Caminho do arquivo de saída
    """
    output_path = Path(output_path)
    
    # Adiciona metadados do batch
    output_data = {
        "metadata": {
            "total_images": len(results),
            "timestamp": datetime.now().isoformat(),
            "successful_predictions": len([r for r in results if 'error' not in r])
        },
        "results": results
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Resultados salvos em: {output_path}")

def main():
    """Função principal CLI"""
    parser = argparse.ArgumentParser(
        description="Inferência YOLOv8 para classificação de raças de cães",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:

  # Predição em imagem única
  python -m src.infer --weights runs/classify/train/weights/best.pt --image dog.jpg

  # Top 3 predições
  python -m src.infer --weights best.pt --image dog.jpg --topk 3

  # Processar diretório
  python -m src.infer --weights best.pt --directory test_images/

  # Salvar resultados
  python -m src.infer --weights best.pt --image dog.jpg --output results.json

  # Com threshold de confiança
  python -m src.infer --weights best.pt --image dog.jpg --conf 0.5
        """
    )
    
    # Argumentos obrigatórios
    parser.add_argument("--weights", type=str, required=True,
                       help="Caminho para o modelo treinado (.pt)")
    
    # Entrada (mutuamente exclusivos)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--image", type=str,
                           help="Caminho para imagem única")
    input_group.add_argument("--directory", type=str,
                           help="Diretório com imagens")
    input_group.add_argument("--batch", type=str, nargs='+',
                           help="Lista de caminhos de imagens")
    
    # Parâmetros de predição
    parser.add_argument("--topk", type=int, default=5,
                       help="Número de predições top-k (padrão: 5)")
    parser.add_argument("--conf", type=float, default=0.0,
                       help="Threshold mínimo de confiança (padrão: 0.0)")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device (auto, cpu, cuda, mps) (padrão: auto)")
    
    # Saída
    parser.add_argument("--output", type=str,
                       help="Arquivo para salvar resultados (JSON)")
    parser.add_argument("--no-recursive", action="store_true",
                       help="Não buscar recursivamente em subdiretórios")
    parser.add_argument("--show-all", action="store_true",
                       help="Mostrar todas as predições (não apenas top 5)")
    
    args = parser.parse_args()
    
    try:
        # Verifica se o modelo existe
        if not Path(args.weights).exists():
            print(f"❌ Modelo não encontrado: {args.weights}")
            sys.exit(1)
        
        # Inicializa preditor
        print(f"🚀 Inicializando preditor...")
        predictor = DogBreedPredictor(args.weights, args.device)
        
        # Realiza predições
        results = []
        
        if args.image:
            # Imagem única
            result = predictor.predict_image(args.image, args.topk, args.conf)
            results = [result]
            print_predictions(result, args.show_all)
            
        elif args.directory:
            # Diretório
            results = predictor.predict_directory(
                args.directory, 
                args.topk, 
                args.conf, 
                recursive=not args.no_recursive
            )
            
            # Mostra resumo
            successful = len([r for r in results if 'error' not in r])
            print(f"\n📊 Resumo: {successful}/{len(results)} predições bem-sucedidas")
            
            # Mostra algumas predições
            for result in results[:3]:  # Primeiras 3
                print_predictions(result, False)
            
            if len(results) > 3:
                print(f"\n... e mais {len(results) - 3} resultados")
                
        elif args.batch:
            # Lista de imagens
            results = predictor.predict_batch(args.batch, args.topk, args.conf)
            
            for result in results:
                print_predictions(result, args.show_all)
        
        # Salva resultados se solicitado
        if args.output and results:
            save_results(results, args.output)
        
        print(f"\n✅ Inferência concluída!")
        
    except KeyboardInterrupt:
        print(f"\n⏹️  Operação interrompida pelo usuário")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Erro: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
