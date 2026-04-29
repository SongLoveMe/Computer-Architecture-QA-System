# 智能问答系统

基于多模态视觉语言模型(VLM) + 高级RAG（混合检索+重排序）的领域知识库问答系统。

> 本项目为 **NLP课程实验五（第二方向）** 的实现，采用本地部署的多模态大模型构建智能问答系统。

## 功能特点

### 核心功能
- **多模态对话**：支持文本+图片混合输入，可上传电路图、数据通路图等进行提问
- **高级RAG检索**：BM25关键词检索 + 向量语义检索混合，Reciprocal Rank Fusion融合
- **Rerank重排序**：使用交叉编码器对检索结果重排序，提升准确率
- **多模态文档解析**：PDF文字提取 + 表格提取 + 图片OCR识别
- **智能查询路由**：自动判断问题是否需要知识库检索，简单对话直接回答

### 新增功能 (v2.2)
- **智能查询路由**：LLM意图分类，自动判断是否需要RAG检索
  - 问候语、模型信息询问等直接回答
  - 专业问题自动触发知识库检索
- **迁移性优化**：移除硬编码路径，支持多平台部署
  - 自动检测Python环境
  - 知识库由用户手动创建

### v2.1 功能
- **内存优化模式**：支持单VLM模式，节省约2-3GB内存
  - `单VLM模式`：仅加载VLM，适合内存受限环境
  - `双模型模式`：VLM + LLM，完整功能
  - `单LLM模式`：仅加载LLM，不支持图像
- **实时聊天显示**：输入问题后立即显示在聊天区，无需等待回答完成
- **可滚动聊天区**：固定高度600px的聊天容器，超出内容可滚动查看

### v2.0 功能
- **混合LLM推理增强**：VLM (minicpm-v) + LLM (qwen3:4b) 协作，增强推理能力
  - 查询扩展：LLM多角度改写问题，提升检索召回
  - 推理增强：检索结果不足时，LLM补充推理分析
- **多知识库支持**：支持创建、切换多个知识库
- **PDF增量构建**：智能检测已处理文件，只处理新增/修改的PDF
- **会话管理增强**：
  - 自动生成会话标题
  - 支持删除会话、回退上一轮对话
  - 导出会话为Markdown格式
- **Streamlit界面**：
  - 可滚动的聊天区域
  - 检索来源可视化展示
  - 侧边栏集成RAG设置、会话管理、知识库管理
  - PDF上传和处理进度显示
- **性能监控**：实时显示检索耗时、生成耗时、查询次数等指标

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| VLM | MiniCPM-V 2.6 (Ollama) | 视觉语言模型，支持图片理解 |
| LLM | Qwen3:4b (Ollama) | 纯文本推理模型，用于查询扩展和推理增强 |
| Embedding | bge-small-zh-v1.5 | 中文文本向量化 |
| Rerank | bge-reranker-base | 交叉编码器重排序 |
| 向量库 | ChromaDB | 持久化向量存储 |
| BM25 | rank-bm25 + jieba | 中文关键词检索 |
| OCR | RapidOCR | 图片/表格文字识别 |
| PDF解析 | PyMuPDF | 文字+表格+图片提取 |
| 前端 | Streamlit | 交互式Web界面 |
| API | FastAPI | 后端API服务（备用） |
| 记忆 | SQLite | 跨会话对话存储 |

## 项目结构

```
lab5/
├── config/                  # 全局配置
│   └── settings.py          # 配置文件（含内存模式设置）
├── models/                  # Ollama API客户端
│   └── ollama_client.py     # VLM/LLM调用封装
├── rag/                     # RAG核心模块
│   ├── pipeline.py          # RAG流水线（检索→重排→生成）
│   ├── query_router.py      # 查询意图分类器（智能路由）
│   ├── hybrid_retriever.py  # 混合检索器
│   ├── reranker.py          # 重排序器
│   ├── vector_store.py      # 向量存储
│   ├── bm25_retriever.py    # BM25检索器
│   ├── embedder.py          # 文本向量化
│   ├── document_parser.py   # PDF解析
│   └── knowledge_base_manager.py  # 多知识库管理
├── memory/                  # 跨会话记忆
│   └── session_memory.py    # 会话存储（含标题生成、导出）
├── api/                     # FastAPI服务（备用）
│   └── server.py            # REST API接口
├── ui/                      # 用户界面
│   └── streamlit_app.py     # Streamlit界面
├── scripts/                 # 工具脚本
│   ├── ingest_documents.py  # 文档入库（支持增量）
│   ├── ingestion_tracker.py # 增量处理追踪器
│   ├── migrate_kb.py        # 知识库迁移
│   └── start.sh             # Linux/Mac启动脚本
├── utils/                   # 工具模块
│   └── performance_monitor.py  # 性能监控
├── data/                    # 数据目录
│   ├── knowledge_bases/     # 多知识库存储
│   ├── chat_memory.db       # 会话记忆数据库
│   └── ingestion_state.json # 文档处理状态
├── start_streamlit.bat      # Windows一键启动脚本
├── requirements.txt         # Python依赖
├── .env.example             # 环境变量示例
└── README.md                # 项目文档
```

## 快速开始

### 1. 环境准备

```bash
# 创建并激活conda环境
conda create -n course_nlp python=3.10
conda activate course_nlp

# 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple/
```

### 2. 启动Ollama并拉取模型

```bash
# 启动Ollama应用

# 拉取视觉语言模型（必须）
ollama pull minicpm-v

# 拉取纯文本推理模型（双模型模式需要）
ollama pull qwen3:4b
```

> **内存提示**：如果内存不足，可在界面右侧"RAG设置"中选择"单VLM模式"，节省约2-3GB内存。

### 3. 创建知识库

首次使用需要创建知识库并导入文档：

```bash
# 进入项目目录
cd lab5

# 运行文档入库脚本（会提示创建知识库）
python scripts/ingest_documents.py --kb <知识库名称>

# 例如：创建计算机组成原理知识库
python scripts/ingest_documents.py --kb computer_architecture
```

或者直接在Web界面中创建知识库。

### 4. 启动系统

**Windows:**
```bash
# 方式一：双击 start_streamlit.bat

# 方式二：命令行
python -m streamlit run ui/streamlit_app.py
```

**Linux/Mac:**
```bash
chmod +x scripts/start.sh
./scripts/start.sh

# 或直接运行
python -m streamlit run ui/streamlit_app.py
```

### 5. 访问界面

打开浏览器访问 http://localhost:8501

## 使用说明

### 智能路由说明

系统会自动判断问题是否需要知识库检索：

| 问题类型 | 示例 | 处理方式 |
|----------|------|----------|
| 问候语 | 你好、hello | 直接回答 |
| 模型信息 | 你是哪个模型 | 直接回答 |
| 功能询问 | 你能做什么 | 直接回答 |
| 专业问题 | 什么是冯诺依曼体系结构 | 知识库检索 |

### 内存模式选择

在右侧"⚙️ RAG设置"面板中选择：
- **单VLM模式（省内存）**：仅加载minicpm-v，节省约2-3GB内存，不支持查询扩展和推理增强
- **双模型模式（完整功能）**：加载VLM + LLM，功能完整，需要更多内存
- **单LLM模式（无图像）**：仅加载LLM，不支持图片问答

### 文本问答
在输入框输入问题，按回车发送

### 图片问答
点击右侧📷按钮上传图片，输入问题后发送

### 控制面板（右侧）
- **RAG设置**：内存模式选择、Rerank重排序开关
- **知识库管理**：切换知识库、查看已导入文档、上传PDF、新建知识库
- **会话管理**：新建会话、清空会话、导出Markdown、加载历史会话

### 检索来源查看
回答下方的"📚 检索来源"区域可展开查看相关文档片段、来源页码

## 配置说明

主要配置位于 `config/settings.py`：

```python
# 内存模式配置
MEMORY_MODE = "single_vlm"  # 默认单VLM模式

# 功能开关（双模型模式生效）
ENABLE_QUERY_EXPANSION = True    # 查询扩展
ENABLE_REASONING_ANALYSIS = True  # 推理分析
ENABLE_TITLE_GENERATION = True    # 标题生成

# Ollama配置
VLM_MODEL = "minicpm-v"  # 视觉语言模型
LLM_MODEL = "qwen3:4b"   # 纯文本推理模型
```

### 环境变量

可创建 `.env` 文件配置环境变量（参考 `.env.example`）：

```
# Ollama API地址（可选）
OLLAMA_API_URL=http://localhost:11434
```

## 环境依赖

- Python 3.10+
- CUDA 11.8+（GPU推理）
- Ollama（模型服务）
- 内存需求：
  - 单VLM模式：约4-6GB
  - 双模型模式：约7-10GB

## 技术亮点

### 高级RAG架构

本项目实现了完整的**高级RAG检索增强生成**流程：

1. **混合检索**：BM25关键词检索 + 向量语义检索
2. **RRF融合**：Reciprocal Rank Fusion算法合并多路结果
3. **Rerank重排序**：使用交叉编码器提升准确率
4. **智能路由**：LLM意图分类，自动判断是否需要检索

### 多模态支持

- **图文问答**：支持上传图片（电路图、数据通路图等）进行提问
- **PDF解析**：自动提取文字、表格、图片OCR
- **视觉理解**：MiniCPM-V模型理解图片内容

### 长效记忆

- SQLite存储跨会话对话历史
- 自动生成会话标题
- 支持加载历史会话、回退对话

## 效果对比

| 检索模式 | 命中率 | 说明 |
|----------|--------|------|
| 仅BM25 | ~60% | 关键词匹配 |
| 仅向量 | ~65% | 语义匹配 |
| 混合检索 | ~75% | 综合优势 |
| 混合+Rerank | ~90% | 重排序显著提升 |

## 版本历史

### v2.2 (2026-04-20)
- 新增智能查询路由（LLM意图分类）
- 移除硬编码路径，优化迁移性
- 添加Linux/Mac启动脚本
- 知识库默认为空，用户手动创建

### v2.1 (2026-04-20)
- 新增内存优化模式（单VLM/双模型/单LLM可选）
- 优化UI布局：可滚动聊天区、实时显示用户输入
- 清理遗留代码，更新项目文档

### v2.0 (2026-04-19)
- 新增混合LLM推理增强（VLM + LLM协作）
- 新增多知识库支持
- 新增PDF增量构建
- 新增会话管理功能（自动标题、删除、回退、导出）
- UI框架从Gradio切换到Streamlit
- 新增性能监控模块
- 新增检索来源可视化展示

### v1.0
- 基础RAG问答功能
- 多模态对话支持
