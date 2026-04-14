# 计算机组成原理智能问答系统

基于多模态视觉语言模型(VLM) + 高级RAG（混合检索+重排序）的计算机组成原理知识库问答系统。

## 功能特点

- **多模态对话**：支持文本+图片混合输入，可上传电路图、数据通路图等进行提问
- **高级RAG检索**：BM25关键词检索 + 向量语义检索混合，Reciprocal Rank Fusion融合
- **Rerank重排序**：使用交叉编码器对检索结果重排序，提升准确率
- **多模态文档解析**：PDF文字提取 + 表格提取 + 图片OCR识别
- **跨会话记忆**：SQLite存储对话历史，支持跨会话长期记忆
- **对比测试**：支持开关RAG和Rerank，方便对比测试不同检索模式

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| VLM | MiniCPM-V 2.6 (Ollama) | 视觉语言模型，支持图片理解 |
| Embedding | bge-small-zh-v1.5 | 中文文本向量化 |
| Rerank | bge-reranker-base | 交叉编码器重排序 |
| 向量库 | ChromaDB | 持久化向量存储 |
| BM25 | rank-bm25 + jieba | 中文关键词检索 |
| OCR | RapidOCR | 图片/表格文字识别 |
| PDF解析 | PyMuPDF | 文字+表格+图片提取 |
| 前端 | Gradio | 交互式Web界面 |
| API | FastAPI | 后端API服务 |
| 记忆 | SQLite | 跨会话对话存储 |

## 项目结构

```
lab5/
├── config/          # 全局配置
├── models/          # Ollama API客户端
├── rag/             # RAG核心模块（检索、重排、流水线）
├── memory/          # 跨会话记忆
├── api/             # FastAPI服务
├── ui/              # Gradio界面
├── data/            # 知识库文档和数据库
├── scripts/         # 入库脚本和评估脚本
└── tests/           # 测试
```

## 快速开始

### 1. 环境准备

```bash
# 创建并激活conda环境（如果还没有）
conda create -n course_nlp python=3.10
conda activate course_nlp

# 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple/
```

### 2. 启动Ollama并拉取模型

```bash
# 启动Ollama应用（D:\Ollama\app）

# 拉取视觉语言模型
ollama pull minicpm-v
```

### 3. 准备知识库文档

将计算机组成原理相关的PDF教材放入 `data/knowledge_base/` 目录。

### 4. 文档入库

```bash
# 进入项目目录
cd lab5

# 运行文档入库脚本
python scripts/ingest_documents.py

# 如需强制重建
python scripts/ingest_documents.py --force
```

### 5. 启动系统

**方式一：一键启动**

双击 `start_services.bat`

**方式二：分别启动**

```bash
# 终端1：启动FastAPI服务
python -m api.server

# 终端2：启动Gradio界面
python -m ui.app
```

### 6. 访问界面

打开浏览器访问 http://localhost:7860

### 7. Rerank对比评估（用于实验报告）

```bash
python scripts/eval_rerank.py
```

## 使用说明

1. **文本问答**：在输入框输入问题，点击"发送"
2. **图片问答**：上传图片 + 输入问题，点击"📷 图文对话"
3. **控制面板**：可开关RAG知识库检索和Rerank重排序
4. **会话管理**：新建会话或加载历史会话

## 环境依赖

- Python 3.10+
- CUDA 11.8+（GPU推理）
- Ollama（模型服务）
- 8GB+ 显存（推荐）
