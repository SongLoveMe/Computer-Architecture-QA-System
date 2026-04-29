# -*- coding: utf-8 -*-
"""混合检索模块 - BM25关键词检索 + 向量语义检索，RRF融合"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

from typing import Optional
from rag.vector_store import VectorStore
from rag.bm25_retriever import BM25Retriever
from rag.knowledge_base_manager import get_knowledge_base_manager
from config.settings import BM25_TOP_K, VECTOR_TOP_K


class HybridRetriever:
    """混合检索器，融合BM25和向量检索结果"""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        knowledge_base: Optional[str] = None,
    ):
        """
        初始化混合检索器

        Args:
            vector_store: 向量存储实例
            bm25_retriever: BM25检索器实例
            knowledge_base: 知识库名称（用于加载对应的索引）
        """
        if vector_store is not None and bm25_retriever is not None:
            self.vector_store = vector_store
            self.bm25_retriever = bm25_retriever
        elif knowledge_base:
            # 根据知识库名称加载
            kb_manager = get_knowledge_base_manager()
            chroma_dir = kb_manager.get_chroma_dir(knowledge_base)
            bm25_path = kb_manager.get_bm25_index_path(knowledge_base)

            self.vector_store = VectorStore(
                persist_directory=chroma_dir,
                collection_name=knowledge_base,
            )
            self.bm25_retriever = BM25Retriever()

            # 加载BM25索引
            if bm25_path and os.path.exists(bm25_path):
                self.bm25_retriever.load(bm25_path)
        else:
            # 使用默认配置
            self.vector_store = VectorStore()
            self.bm25_retriever = BM25Retriever()

    def search(
        self,
        query: str,
        top_k_bm25: int = BM25_TOP_K,
        top_k_vector: int = VECTOR_TOP_K,
        rrf_k: int = 60,
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5,
    ) -> list:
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

    def search_vector_only(self, query: str, top_k: int = VECTOR_TOP_K) -> list:
        """仅使用向量检索（用于对比测试）"""
        return self.vector_store.search(query, top_k=top_k)

    def search_bm25_only(self, query: str, top_k: int = BM25_TOP_K) -> list:
        """仅使用BM25检索（用于对比测试）"""
        return self.bm25_retriever.search(query, top_k=top_k)
