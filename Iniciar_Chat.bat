@echo off
cd /d "%~dp0"
chcp 65001 >nul
if exist "c:\Users\Desktop\Documents\Faculdade\Projeto_Final_IA\.venv\Scripts\pythonw.exe" (
    start "" "c:\Users\Desktop\Documents\Faculdade\Projeto_Final_IA\.venv\Scripts\pythonw.exe" "app_chat_sentimentos.py"
) else (
    python "app_chat_sentimentos.py"
)
