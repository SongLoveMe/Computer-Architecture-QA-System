#!/bin/bash
# 智能问答系统启动脚本 (Linux/Mac)

echo "============================================================"
echo "  智能问答系统 - Streamlit界面"
echo "============================================================"
echo ""

# 检查Ollama是否运行
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "[错误] Ollama服务未运行，请先启动Ollama！"
    echo "启动方式: 在终端运行 ollama serve"
    exit 1
fi
echo "[OK] Ollama服务已运行"

# 检查VLM模型
if ! curl -s http://localhost:11434/api/tags | grep -q "minicpm-v"; then
    echo "[警告] minicpm-v模型未安装，正在拉取..."
    ollama pull minicpm-v
fi

# 检查LLM模型
if ! curl -s http://localhost:11434/api/tags | grep -q "qwen3:4b"; then
    echo "[提示] qwen3:4b模型未安装（双模型模式需要）"
    echo "如需双模型模式，请运行: ollama pull qwen3:4b"
fi

echo ""
echo "正在启动Streamlit界面..."
echo "请在浏览器中访问 http://localhost:8501"
echo ""
echo "按 Ctrl+C 停止服务"
echo ""

cd "$(dirname "$0")/.."

# 检测Python环境
if command -v python3 &> /dev/null; then
    python3 -m streamlit run ui/streamlit_app.py
elif command -v python &> /dev/null; then
    python -m streamlit run ui/streamlit_app.py
else
    echo "[错误] 未找到Python，请确保Python已安装并在PATH中"
    exit 1
fi
