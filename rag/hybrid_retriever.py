# -*- coding: utf-8 -*-
"""混合检索模块 - BM25关键词检索 + 向量语义检索，RRF融合"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

from rag.vector_store import VectorStore
from rag.bm25_retriever import BM25Retriever
from config.settings import BM25_TOP_K, VECTOR_TOP_K


class HybridRetriever:
    """混合检索器，融合BM25和向量检索结果"""

    def __init__(self, vector_store=None, bm25_retriever=None):
        self.vector_store = vector_store or VectorStore()
        self.bm25_retriever = bm25_retriever or BM25Retriever()

    def search(self, query, top_k_bm25=BM25_TOP_K, top_k_vector=VECTOR_TOP_K,
               rrf_k=60, vector_weight=0.5, bm25_weight=0.5):
        """
        混合检索：并行调用BM25和向量检索，使用RRF融合结果

        Args:
            query: 查询文本
            top_k_bm25: BM25返回数量
            top_k_vector: 向量检索返回数量
            rrf_k: RRF常数（默认60，值越大排序差异越小）
            vector_weight: 向量检索权重
            bm25_weight: BM25检索权重

        Returns:
            list[dict]: 融合后的检索结果
        """
        # 并行检索
        bm25_results = self.bm25_retriever.search(query, top_k=top_k_bm25)
        vector_results = self.vector_store.search(query, top_k=top_k_vector)

        # RRF (Reciprocal Rank Fusion) 融合
        rrf_scores = {}
        text_meta = {}

        # BM25结果的RRF分数
        for rank, item in enumerate(bm25_results):
            text = item["text"]
            rrf_scores[text] = rrf_scores.get(text, 0) + bm25_weight / (rrf_k + rank + 1)
            if text not in text_meta:
                text_meta[text] = item["metadata"]

        # 向量检索结果的RRF分数
        for rank, item in enumerate(vector_results):
            text = item["text"]
            rrf_scores[text] = rrf_scores.get(text, 0) + vector_weight / (rrf_k + rank + 1)
            if text not in text_meta:
                text_meta[text] = item["metadata"]

        # 按RRF分数排序
        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for text, score in sorted_results:
            results.append({
                "text": text,
                "metadata": text_meta.get(text, {}),
                "score": score,
            })

        return results

    def search_vector_only(self, query, top_k=VECTOR_TOP_K):
        """仅使用向量检索（用于对比测试）"""
        return self.vector_store.search(query, top_k=top_k)

    def search_bm25_only(self, query, top_k=BM25_TOP_K):
        """仅使用BM25检索（用于对比测试）"""
        return self.bm25_retriever.search(query, top_k=top_k)
