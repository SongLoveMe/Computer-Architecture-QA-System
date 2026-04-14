# -*- coding: utf-8 -*-
"""全局配置文件"""
import os
import sys

# 解决Windows终端中文乱码
sys.stdout.reconfigure(encoding='utf-8')

# 项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ollama配置
OLLAMA_API_URL = "http://localhost:11434"
VLM_MODEL = "minicpm-v"          # 视觉语言模型
LLM_MODEL = "qwen3:4b"           # 文本对话模型（备用）

# Embedding模型配置
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
EMBEDDING_DIMENSION = 512         # bge-small-zh的向量维度

# Rerank模型配置
RERANKER_MODEL = "BAAI/bge-reranker-base"

# Chroma向量数据库路径
CHROMA_PERSIST_DIR = os.path.join(BASE_DIR, "data", "chroma_db")
CHROMA_COLLECTION_NAME = "computer_architecture"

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
