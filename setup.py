#!/usr/bin/env python3
"""
Script para instalar as dependências necessárias
"""

import subprocess
import sys
from pathlib import Path

def install_requirements():
    """Instala as dependências necessárias"""
    
    print("\n" + "=" * 60)
    print("📦 Instalando dependências...")
    print("=" * 60 + "\n")
    
    requirements = Path(__file__).with_name("requirements.txt")

    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(requirements)])
    except subprocess.CalledProcessError:
        print("\n❌ Erro ao instalar as dependências")
        print(f"   Tente executar manualmente: {sys.executable} -m pip install -r {requirements}\n")
        return False
    
    print("=" * 60)
    print("✅ Todas as dependências instaladas!")
    print("=" * 60 + "\n")
    return True

if __name__ == "__main__":
    success = install_requirements()
    
    if success:
        print(f"🎉 Agora você pode executar: {sys.executable} train_model.py\n")
    else:
        print("⚠️  Verifique os erros acima e tente novamente.\n")
        sys.exit(1)
