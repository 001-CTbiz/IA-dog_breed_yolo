"""
Loader para configurações de treinamento YOLOv8
Permite carregar diferentes cenários de treinamento a partir do training_config.json
"""

import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional


class YOLOConfigLoader:
    """Carrega e gerencia configurações de treinamento YOLOv8"""
    
    def __init__(self, config_path: str = "training_config.json"):
        """
        Inicializa o loader de configuração
        
        Args:
            config_path: Caminho para o arquivo de configuração JSON
        """
        self.config_path = Path(config_path)
        self.config_data = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Carrega o arquivo de configuração JSON"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Arquivo de configuração não encontrado: {self.config_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Erro ao decodificar JSON: {e}")
    
    def get_scenario(self, scenario_name: str) -> Dict[str, Any]:
        """
        Retorna a configuração de um cenário específico
        
        Args:
            scenario_name: Nome do cenário (mvp_test, fast_test, balanced, etc.)
            
        Returns:
            Dicionário com a configuração do cenário
        """
        scenarios = self.config_data.get("scenarios", {})
        
        if scenario_name not in scenarios:
            available = list(scenarios.keys())
            raise ValueError(f"Cenário '{scenario_name}' não encontrado. Disponíveis: {available}")
        
        # Combina configuração padrão com específica do cenário
        default_config = self.config_data.get("training_config", {})
        scenario_config = scenarios[scenario_name].copy()
        
        # Merge das configurações (cenário sobrescreve padrão)
        merged_config = {**default_config, **scenario_config}
        
        return merged_config
    
    def list_scenarios(self) -> Dict[str, str]:
        """
        Lista todos os cenários disponíveis com suas descrições
        
        Returns:
            Dicionário {nome_cenário: descrição}
        """
        scenarios = self.config_data.get("scenarios", {})
        return {name: config.get("description", "Sem descrição") 
                for name, config in scenarios.items()}
    
    def get_data_paths(self) -> Dict[str, str]:
        """Retorna os caminhos dos dados"""
        return self.config_data.get("data_paths", {})
    
    def get_hardware_config(self) -> Dict[str, Any]:
        """Retorna configurações de hardware"""
        return self.config_data.get("hardware", {})
    
    def get_export_config(self) -> Dict[str, Any]:
        """Retorna configurações de exportação"""
        return self.config_data.get("export_config", {})
    
    def get_comparison_notes(self) -> Dict[str, Any]:
        """Retorna notas de comparação com Keras"""
        return self.config_data.get("comparison_notes", {})
    
    def print_scenario_summary(self, scenario_name: str) -> None:
        """
        Imprime um resumo da configuração do cenário
        
        Args:
            scenario_name: Nome do cenário
        """
        config = self.get_scenario(scenario_name)
        
        print(f"\n📋 Configuração do Cenário: {scenario_name}")
        print("=" * 50)
        print(f"Descrição: {config.get('description', 'N/A')}")
        print(f"Modelo: {config.get('model', 'N/A')}")
        print(f"Épocas: {config.get('epochs', 'N/A')}")
        print(f"Batch Size: {config.get('batch', 'N/A')}")
        print(f"Tamanho da Imagem: {config.get('imgsz', 'N/A')}")
        print(f"Learning Rate: {config.get('lr0', 'N/A')}")
        print(f"Acurácia Esperada: {config.get('expected_accuracy', 'N/A')}%")
        print(f"Patience: {config.get('patience', 'N/A')}")
        
        if 'export_formats' in config:
            print(f"Formatos de Export: {', '.join(config['export_formats'])}")
        
        if 'notes' in config:
            print(f"Notas: {config['notes']}")
        
        print("=" * 50)


def main():
    """Função principal para testar o config loader via CLI"""
    parser = argparse.ArgumentParser(description="Gerenciador de Configurações YOLOv8")
    parser.add_argument("--list", action="store_true", 
                       help="Lista todos os cenários disponíveis")
    parser.add_argument("--scenario", type=str, 
                       help="Mostra detalhes de um cenário específico")
    parser.add_argument("--config", type=str, default="training_config.json",
                       help="Caminho para o arquivo de configuração")
    
    args = parser.parse_args()
    
    try:
        loader = YOLOConfigLoader(args.config)
        
        if args.list:
            print("\n🎯 Cenários Disponíveis:")
            print("=" * 40)
            scenarios = loader.list_scenarios()
            for name, desc in scenarios.items():
                print(f"• {name}: {desc}")
            print()
            
        elif args.scenario:
            loader.print_scenario_summary(args.scenario)
            
        else:
            print("Use --list para ver cenários ou --scenario <nome> para detalhes")
            
    except Exception as e:
        print(f"❌ Erro: {e}")


if __name__ == "__main__":
    main()
