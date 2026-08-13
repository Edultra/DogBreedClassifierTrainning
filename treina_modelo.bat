@echo off
REM Script para facilitar treinamento do modelo no Windows
REM Executa: treina_modelo.bat

setlocal enabledelayedexpansion

echo.
echo ================================================
echo    Treinador de Modelo de Ragas de Caes
echo ================================================
echo.

set "PYTHON_CMD=.venv\Scripts\python.exe"
if not exist "%PYTHON_CMD%" set "PYTHON_CMD=py"

REM Verificar se Python esta instalado
%PYTHON_CMD% --version >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Python nao esta instalado ou nao esta no PATH
    echo.
    echo Instale Python de: https://www.python.org/downloads/
    pause
    exit /b 1
)

REM Pergunta se deseja instalar dependências
set /p INSTALL="Deseja instalar as dependencias? (s/n): "
if /i "%INSTALL%"=="s" (
    echo.
    echo [INFO] Instalando dependencias...
    %PYTHON_CMD% setup.py
    if errorlevel 1 (
        echo.
        echo [ERRO] Falha na instalacao de dependencias
        pause
        exit /b 1
    )
)

REM Executar treinamento
echo.
echo [INFO] Iniciando treinamento do modelo...
echo.
%PYTHON_CMD% train_model.py

if errorlevel 1 (
    echo.
    echo [ERRO] Falha no treinamento
    pause
    exit /b 1
)

echo.
echo ================================================
echo [SUCESSO] Modelo treinado com sucesso!
echo ================================================
echo.
echo Proximos passos:
echo 1. Abra http://localhost:8000 no navegador
echo 2. Clique no botao "Start"
echo 3. Teste o modelo com a sua webcam!
echo.
pause
