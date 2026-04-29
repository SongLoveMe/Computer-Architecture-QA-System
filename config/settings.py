# -*- coding: utf-8 -*-
"""全局配置文件"""
import os
import sys

# 解决Windows终端中文乱码
sys.stdout.reconfigure(encoding='utf-8')

# HuggingFace 镜像配置（解决国内访问问题）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ollama配置
OLLAMA_API_URL = os.environ.get("OLLAMA_API_URL", "http://localhost:11434")
VLM_MODEL = "minicpm-v"          # 视觉语言模型
LLM_MODEL = "qwen3:4b"           # 纯文本推理模型（查询扩展、推理分析、标题生成）

# 内存优化模式
# 选项: "dual" (双模型), "single_vlm" (仅VLM), "single_llm" (仅LLM)
# 推荐使用 "single_vlm" 以节省内存（约节省2-3GB）
MEMORY_MODE = "single_vlm"

# 功能开关（单模型模式下这些功能将被禁用）
ENABLE_QUERY_EXPANSION = True    # 查询扩展（需要LLM）
ENABLE_REASONING_ANALYSIS = True  # 推理分析（需要LLM）
ENABLE_TITLE_GENERATION = True    # 标题生成（需要LLM）

# 多知识库配置
KB_BASE_DIR = os.path.join(BASE_DIR, "data", "knowledge_bases")

# 默认知识库 - 用户需要手动创建
# 如果为空，系统会在启动时提示创建知识库
DEFAULT_KB_NAME = ""  # 空值表示无默认知识库

# Embedding模型配置
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
EMBEDDING_DIMENSION = 512         # bge-small-zh的向量维度

# Rerank模型配置
RERANKER_MODEL = "BAAI/bge-reranker-base"

# Chroma向量数据库路径（已废弃，使用KB_BASE_DIR下的子目录）
CHROMA_PERSIST_DIR = os.path.join(BASE_DIR, "data", "chroma_db")
CHROMA_COLLECTION_NAME = "default"

# SQLite记忆数据库路径
MEMORY_DB_PATH = os.path.join(BASE_DIR, "data", "chat_memory.db")

# 知识库文档路径
KNOWLEDGE_BASE_DIR = os.path.join(BASE_DIR, "data", "knowledge_base")

# RAG参数
CHUNK_SIZE = 500           # 文档分块大小（字符数）
CHUNK_OVERLAP = 50         # 分块重叠大小
BM25_TOP_K = 10            # BM25检索返回数量
VECTOR_TOP_K = 10          # 向量检索返回数量
RERANK_TOP_K = 5           # Rerank后保留数量

# 服务端口
API_PORT = 8000
UI_PORT = 7860
