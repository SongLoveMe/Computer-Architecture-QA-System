@echo off
chcp 65001 >nul
echo ============================================================
echo   智能问答系统 - Streamlit界面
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

REM 检查LLM模型（双模型模式需要）
curl -s http://localhost:11434/api/tags | findstr "qwen3:4b" >nul 2>&1
if %errorlevel% neq 0 (
    echo [提示] qwen3:4b模型未安装（双模型模式需要）
    echo 如需双模型模式，请运行: ollama pull qwen3:4b
)

echo.
echo 正在启动Streamlit界面...
echo 请在浏览器中访问 http://localhost:8501
echo.
echo 按 Ctrl+C 停止服务
echo.

cd /d %~dp0

REM 使用系统Python或conda环境
if exist "D:\Anaconda\envs\course_nlp\python.exe" (
    D:\Anaconda\envs\course_nlp\python.exe -m streamlit run ui/streamlit_app.py
) else (
    python -m streamlit run ui/streamlit_app.py
)

pause
