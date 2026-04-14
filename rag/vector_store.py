# -*- coding: utf-8 -*-
"""Chroma向量数据库管理模块"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import chromadb
from chromadb.config import Settings as ChromaSettings

from config.settings import (
    CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME, EMBEDDING_DIMENSION
)
from rag.embedder import TextEmbedder


class VectorStore:
    """基于Chroma的向量存储与检索"""

    def __init__(self, embedder=None):
        self.embedder = embedder or TextEmbedder()

        # 确保持久化目录存在
        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)

        # 初始化Chroma客户端（文件持久化模式）
        self.client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, chunks):
        """
        将文档块添加到向量库

        Args:
            chunks: 文档块列表，每块包含 text 和 metadata
        """
        if not chunks:
            return

        texts = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        # 生成向量
        embeddings = self.embedder.encode(texts, show_progress=True)

        # 生成唯一ID
        ids = [
            f"{m['source']}_p{m['page']}_{m['type']}_{m['chunk_index']}_{i}"
            for i, m in enumerate(metadatas)
        ]

        # 添加到Chroma
        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )
        print(f"已添加 {len(chunks)} 个文档块到向量库")

    def search(self, query, top_k=10):
        """
        向量语义检索

        Args:
            query: 查询文本
            top_k: 返回最相关的K个结果

        Returns:
            list[dict]: 检索结果列表，每项包含 text, metadata, score
        """
        query_embedding = self.embedder.encode_query(query)

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=min(top_k, self.collection.count() or 1),
            include=["documents", "metadatas", "distances"]
        )

        if not results["documents"][0]:
            return []

        search_results = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            search_results.append({
                "text": doc,
                "metadata": meta,
                "score": 1 - dist,  # 距离转相似度
            })

        return search_results

    def get_document_count(self):
        """获取向量库中的文档数量"""
        return self.collection.count()

    def clear(self):
        """清空向量库"""
        self.client.delete_collection(CHROMA_COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        print("向量库已清空")
