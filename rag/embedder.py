# -*- coding: utf-8 -*-
"""文本向量化模块 - 使用bge-small-zh-v1.5进行中文文本向量化"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

from sentence_transformers import SentenceTransformer
from config.settings import EMBEDDING_MODEL, EMBEDDING_DIMENSION


class TextEmbedder:
    """文本向量化器，将文本转换为向量表示"""

    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        """延迟加载模型"""
        if self._model is None:
            # 离线模式：模型已缓存到本地，跳过在线检查避免超时
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            self._model = SentenceTransformer(
                self.model_name,
                trust_remote_code=True,
            )
        return self._model

    def encode(self, texts, batch_size=32, show_progress=False):
        """
        将文本编码为向量

        Args:
            texts: 单个文本字符串或文本列表
            batch_size: 批处理大小
            show_progress: 是否显示进度条

        Returns:
            numpy数组，形状为 (n, dim)
        """
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # L2归一化，便于余弦相似度计算
        )
        return embeddings

    def encode_query(self, query):
        """编码查询文本（添加指令前缀以提升检索效果）"""
        # bge模型推荐在查询前加指令
        instructed_query = f"为这个句子生成表示以用于检索相关文章：{query}"
        return self.encode(instructed_query)

    @property
    def dimension(self):
        """返回向量维度"""
        return EMBEDDING_DIMENSION
