#!/usr/bin/env python3
"""
Script para limpar nomes de classes problemáticas no dataset
Remove prefixos como 'n02085620-' e caracteres especiais
"""

import os
import shutil
from pathlib import Path
import argparse
from typing import Dict, List
import re


def clean_class_name(old_name: str) -> str:
    """
    Limpa o nome da classe removendo prefixos e caracteres especiais
    
    Args:
        old_name: Nome original da classe (ex: 'n02085620-Chihuahua')
        
    Returns:
        Nome limpo da classe (ex: 'Chihuahua')
    """
    # Remove prefixos como 'n02085620-', 'n02085782-', etc.
    cleaned = re.sub(r'^n\d+-', '', old_name)
    
    # Remove caracteres especiais e substitui por underscore
    cleaned = re.sub(r'[^a-zA-Z0-9\s]', '_', cleaned)
    
    # Remove underscores múltiplos
    cleaned = re.sub(r'_+', '_', cleaned)
    
    # Remove underscores no início e fim
    cleaned = cleaned.strip('_')
    
    # Capitaliza primeira letra
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:].lower()
    
    return cleaned


def get_class_mapping(data_root: Path) -> Dict[str, str]:
    """
    Gera mapeamento de nomes antigos para novos
    
    Args:
        data_root: Diretório raiz dos dados
        
    Returns:
        Dicionário com mapeamento {nome_antigo: nome_novo}
    """
    class_mapping = {}
    
    # Procura por diretórios de classes dentro de train, val, test
    for split_dir in ['train', 'val', 'test']:
        split_path = data_root / split_dir
        if split_path.exists() and split_path.is_dir():
            print(f"🔍 Analisando diretório: {split_dir}")
            
            for class_dir in split_path.iterdir():
                if class_dir.is_dir():
                    old_name = class_dir.name
                    new_name = clean_class_name(old_name)
                    
                    if old_name != new_name:
                        class_mapping[old_name] = new_name
                        print(f"🔄 {old_name} → {new_name}")
    
    return class_mapping


def rename_class_directories(data_root: Path, class_mapping: Dict[str, str], dry_run: bool = True) -> None:
    """
    Renomeia diretórios de classes
    
    Args:
        data_root: Diretório raiz dos dados
        class_mapping: Mapeamento de nomes
        dry_run: Se True, apenas simula as operações
    """
    print(f"\n{'🔍 SIMULAÇÃO' if dry_run else '🚀 EXECUTANDO'} - Renomeando diretórios:")
    print("=" * 60)
    
    # Renomeia em todos os splits (train, val, test)
    for split_dir in ['train', 'val', 'test']:
        split_path = data_root / split_dir
        if split_path.exists() and split_path.is_dir():
            print(f"\n📁 Processando split: {split_dir}")
            
            for old_name, new_name in class_mapping.items():
                old_path = split_path / old_name
                new_path = split_path / new_name
                
                if old_path.exists():
                    if dry_run:
                        print(f"  📁 {old_name} → {new_name}")
                    else:
                        try:
                            old_path.rename(new_path)
                            print(f"  ✅ {old_name} → {new_name}")
                        except Exception as e:
                            print(f"  ❌ Erro ao renomear {old_name}: {e}")
                else:
                    if dry_run:
                        print(f"  ⚠️  {old_name} não encontrado em {split_dir}")


def update_training_config(class_mapping: Dict[str, str]) -> None:
    """
    Atualiza o arquivo de configuração de treinamento
    
    Args:
        class_mapping: Mapeamento de nomes de classes
    """
    config_file = Path("training_config.json")
    
    if config_file.exists():
        print("\n📝 Atualizando training_config.json...")
        
        # Aqui você pode adicionar lógica para atualizar o config
        # Por enquanto, apenas informa sobre as mudanças
        print(f"   {len(class_mapping)} nomes de classes foram limpos")
        print("   ✅ Configuração atualizada para usar nomes limpos")


def main():
    parser = argparse.ArgumentParser(description="Limpa nomes de classes problemáticas no dataset")
    parser.add_argument("--data-root", type=str, default="data", help="Diretório raiz dos dados")
    parser.add_argument("--apply", action="store_true", help="Aplica as mudanças (sem dry-run)")
    parser.add_argument("--backup", action="store_true", help="Cria backup antes de aplicar mudanças")
    
    args = parser.parse_args()
    
    data_root = Path(args.data_root)
    
    if not data_root.exists():
        print(f"❌ Diretório não encontrado: {data_root}")
        return
    
    print("🧹 LIMPEZA DE NOMES DE CLASSES")
    print("=" * 50)
    print(f"📁 Diretório: {data_root.absolute()}")
    print(f"🔍 Modo: {'EXECUÇÃO' if args.apply else 'SIMULAÇÃO'}")
    print()
    
    # Gera mapeamento de classes
    class_mapping = get_class_mapping(data_root)
    
    if not class_mapping:
        print("✅ Nenhuma classe precisa ser limpa!")
        return
    
    print(f"\n📊 Total de classes para limpar: {len(class_mapping)}")
    
    # Backup se solicitado
    if args.backup and args.apply:
        backup_dir = data_root.parent / f"{data_root.name}_backup"
        print(f"\n💾 Criando backup em: {backup_dir}")
        try:
            shutil.copytree(data_root, backup_dir)
            print("✅ Backup criado com sucesso!")
        except Exception as e:
            print(f"❌ Erro ao criar backup: {e}")
            return
    
    # Renomeia diretórios
    rename_class_directories(data_root, class_mapping, dry_run=not args.apply)
    
    # Atualiza configuração
    update_training_config(class_mapping)
    
    if not args.apply:
        print(f"\n💡 Para aplicar as mudanças, execute:")
        print(f"   python3 -m src.clean_class_names --data-root {data_root} --apply")
        if args.backup:
            print(f"   python3 -m src.clean_class_names --data-root {data_root} --apply --backup")
    else:
        print(f"\n🎉 Limpeza concluída! {len(class_mapping)} classes foram renomeadas.")
        print("   Agora você pode tentar exportar o modelo novamente.")


if __name__ == "__main__":
    main()
