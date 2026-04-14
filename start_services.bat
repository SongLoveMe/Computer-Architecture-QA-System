@echo off
chcp 65001 >nul
echo ============================================================
echo   计算机组成原理智能问答系统 - 启动脚本
echo ============================================================
echo.

REM 检查Ollama是否运行
curl -s http://localhost:11434/api/tags >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] Ollama服务未运行，请先启动Ollama！
    echo 启动方式: 打开Ollama应用程序
    pause
    exit /b 1
)
echo [OK] Ollama服务已运行

REM 检查VLM模型
curl -s http://localhost:11434/api/tags | findstr "minicpm-v" >nul 2>&1
if %errorlevel% neq 0 (
    echo [警告] minicpm-v模型未安装，正在拉取...
    ollama pull minicpm-v
)

echo.
echo [1/3] 启动FastAPI服务 (端口 %API_PORT%)...
start "FastAPI Server" cmd /k "cd /d %~dp0 && D:\Anaconda\envs\course_nlp\python.exe -m api.server"

echo [2/3] 等待服务就绪...
timeout /t 5 /nobreak >nul

echo [3/3] 启动Gradio界面 (端口 7860)...
cd /d %~dp0
D:\Anaconda\envs\course_nlp\python.exe -m ui.app

pause
