# -*- coding: utf-8 -*-
"""重排序模块 - 使用bge-reranker-base交叉编码器对检索结果重排序"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

from config.settings import RERANKER_MODEL


class Reranker:
    """基于交叉编码器的重排序器"""

    def __init__(self, model_name=RERANKER_MODEL):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        """延迟加载重排序模型"""
        if self._model is None:
            # 离线模式：模型已缓存到本地，跳过在线检查避免超时
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(
                self.model_name,
                max_length=512,
            )
        return self._model

    def rerank(self, query, documents, top_k=5):
        """
        对检索结果进行重排序

        Args:
            query: 查询文本
            documents: 检索结果列表，每项包含 text, metadata, score
            top_k: 重排序后保留的数量

        Returns:
            list[dict]: 重排序后的结果列表
        """
        if not documents:
            return []

        # 构建查询-文档对
        pairs = [(query, doc["text"]) for doc in documents]

        # 计算相关性分数
        scores = self.model.predict(pairs)

        # 按分数排序
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # 取top_k
        results = []
        for doc, score in scored_docs[:top_k]:
            result = {
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": float(score),
                "original_score": doc.get("score", 0),
            }
            results.append(result)

        return results
