# -*- coding: utf-8 -*-
"""BM25关键词检索模块"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import jieba
import pickle
from rank_bm25 import BM25Okapi

from config.settings import BM25_TOP_K


class BM25Retriever:
    """基于BM25的关键词检索器"""

    def __init__(self):
        self.bm25 = None
        self.documents = []       # 原始文档文本列表
        self.metadatas = []       # 对应元数据列表
        self.tokenized_corpus = []  # 分词后的语料

    def index(self, chunks):
        """
        构建BM25索引

        Args:
            chunks: 文档块列表，每块包含 text 和 metadata
        """
        self.documents = [chunk["text"] for chunk in chunks]
        self.metadatas = [chunk["metadata"] for chunk in chunks]

        # 中文分词
        self.tokenized_corpus = [list(jieba.cut(doc)) for doc in self.documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print(f"BM25索引构建完成，共 {len(self.documents)} 个文档块")

    def search(self, query, top_k=BM25_TOP_K):
        """
        BM25关键词检索

        Args:
            query: 查询文本
            top_k: 返回最相关的K个结果

        Returns:
            list[dict]: 检索结果列表，每项包含 text, metadata, score
        """
        if self.bm25 is None:
            return []

        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)

        # 按分数排序取top_k
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 过滤零分结果
                results.append({
                    "text": self.documents[idx],
                    "metadata": self.metadatas[idx],
                    "score": float(scores[idx]),
                })

        return results

    def save(self, path):
        """保存BM25索引到文件"""
        data = {
            "documents": self.documents,
            "metadatas": self.metadatas,
            "tokenized_corpus": self.tokenized_corpus,
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"BM25索引已保存到 {path}")

    def load(self, path):
        """从文件加载BM25索引"""
        with open(path, "rb") as f:
            data = pickle.load(f)

        self.documents = data["documents"]
        self.metadatas = data["metadatas"]
        self.tokenized_corpus = data["tokenized_corpus"]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print(f"BM25索引已从 {path} 加载，共 {len(self.documents)} 个文档块")
