# -*- coding: utf-8 -*-
"""多知识库管理器 - 支持创建、切换、管理多个知识库"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import shutil
import time
from datetime import datetime
from typing import Optional, List, Dict
from config.settings import KB_BASE_DIR, DEFAULT_KB_NAME


class KnowledgeBaseManager:
    """多知识库管理器"""

    def __init__(self, kb_base_dir: str = KB_BASE_DIR):
        self.kb_base_dir = kb_base_dir
        self.current_kb: Optional[str] = None
        os.makedirs(kb_base_dir, exist_ok=True)

    def list_knowledge_bases(self) -> List[Dict]:
        """
        列出所有知识库

        Returns:
            list[dict]: 知识库列表，每项包含名称、路径、文档数等信息
        """
        kbs = []
        if not os.path.exists(self.kb_base_dir):
            return kbs

        for name in os.listdir(self.kb_base_dir):
            kb_path = os.path.join(self.kb_base_dir, name)
            if not os.path.isdir(kb_path):
                continue

            docs_dir = os.path.join(kb_path, "documents")
            chroma_dir = os.path.join(kb_path, "chroma_db")
            bm25_path = os.path.join(kb_path, "bm25_index.pkl")

            # 统计PDF文档数量
            doc_count = 0
            if os.path.exists(docs_dir):
                doc_count = len([f for f in os.listdir(docs_dir) if f.lower().endswith(".pdf")])

            # 获取创建时间
            try:
                created_time = datetime.fromtimestamp(os.path.getctime(kb_path)).isoformat()
            except:
                created_time = None

            kbs.append({
                "name": name,
                "path": kb_path,
                "documents_dir": docs_dir,
                "chroma_dir": chroma_dir if os.path.exists(chroma_dir) else None,
                "bm25_index": bm25_path if os.path.exists(bm25_path) else None,
                "document_count": doc_count,
                "has_vector_store": os.path.exists(chroma_dir),
                "has_bm25": os.path.exists(bm25_path),
                "is_ready": os.path.exists(chroma_dir) or os.path.exists(bm25_path),
                "created_at": created_time,
            })

        # 按创建时间倒序排列
        kbs.sort(key=lambda x: x.get("created_at") or "", reverse=True)
        return kbs

    def create_knowledge_base(self, name: str) -> Dict:
        """
        创建新知识库

        Args:
            name: 知识库名称（只包含字母、数字、下划线）

        Returns:
            dict: 创建结果
        """
        # 验证名称
        if not name or not name.replace("_", "").replace("-", "").isalnum():
            return {
                "success": False,
                "error": "知识库名称只能包含字母、数字、下划线和连字符",
            }

        kb_path = os.path.join(self.kb_base_dir, name)
        docs_dir = os.path.join(kb_path, "documents")

        if os.path.exists(kb_path):
            return {
                "success": False,
                "error": f"知识库 '{name}' 已存在",
            }

        try:
            os.makedirs(docs_dir, exist_ok=True)
            return {
                "success": True,
                "name": name,
                "path": kb_path,
                "documents_dir": docs_dir,
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def delete_knowledge_base(self, name: str) -> Dict:
        """
        删除知识库

        Args:
            name: 知识库名称

        Returns:
            dict: 删除结果
        """
        kb_path = os.path.join(self.kb_base_dir, name)

        if not os.path.exists(kb_path):
            return {
                "success": False,
                "error": f"知识库 '{name}' 不存在",
            }

        try:
            shutil.rmtree(kb_path)
            return {
                "success": True,
                "name": name,
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def switch_knowledge_base(self, name: str) -> Dict:
        """
        切换当前知识库

        Args:
            name: 知识库名称

        Returns:
            dict: 切换结果
        """
        kb_path = os.path.join(self.kb_base_dir, name)

        if not os.path.exists(kb_path):
            return {
                "success": False,
                "error": f"知识库 '{name}' 不存在",
            }

        self.current_kb = name
        return {
            "success": True,
            "name": name,
            "path": kb_path,
        }

    def get_current_knowledge_base(self) -> Optional[str]:
        """获取当前知识库名称"""
        return self.current_kb

    def get_knowledge_base_path(self, name: Optional[str] = None) -> Optional[str]:
        """
        获取知识库路径

        Args:
            name: 知识库名称，如果为None则使用当前知识库

        Returns:
            str: 知识库路径
        """
        kb_name = name or self.current_kb
        if not kb_name:
            return None
        return os.path.join(self.kb_base_dir, kb_name)

    def get_documents_dir(self, name: Optional[str] = None) -> Optional[str]:
        """获取文档目录路径"""
        kb_path = self.get_knowledge_base_path(name)
        if not kb_path:
            return None
        return os.path.join(kb_path, "documents")

    def get_chroma_dir(self, name: Optional[str] = None) -> Optional[str]:
        """获取向量库目录路径"""
        kb_path = self.get_knowledge_base_path(name)
        if not kb_path:
            return None
        return os.path.join(kb_path, "chroma_db")

    def get_bm25_index_path(self, name: Optional[str] = None) -> Optional[str]:
        """获取BM25索引文件路径"""
        kb_path = self.get_knowledge_base_path(name)
        if not kb_path:
            return None
        return os.path.join(kb_path, "bm25_index.pkl")

    def get_knowledge_base_info(self, name: str) -> Optional[Dict]:
        """
        获取知识库详细信息

        Args:
            name: 知识库名称

        Returns:
            dict: 知识库信息
        """
        kbs = self.list_knowledge_bases()
        for kb in kbs:
            if kb["name"] == name:
                return kb
        return None

    def is_knowledge_base_ready(self, name: str) -> bool:
        """检查知识库是否已构建（有向量库或BM25索引）"""
        info = self.get_knowledge_base_info(name)
        return info.get("is_ready", False) if info else False

    def delete_document(self, kb_name: str, filename: str, collection_name: str = None) -> Dict:
        """
        从知识库删除文档（删除文件 + 清理向量库 + 重建BM25索引）

        Args:
            kb_name: 知识库名称
            filename: 文档文件名
            collection_name: 向量库集合名称（默认使用知识库名称）

        Returns:
            dict: 删除结果
        """
        import gc
        from rag.vector_store import VectorStore
        from rag.bm25_retriever import BM25Retriever
        from scripts.ingestion_tracker import IngestionTracker

        # 默认使用知识库名称作为 collection 名称
        if collection_name is None:
            collection_name = kb_name

        kb_path = self.get_knowledge_base_path(kb_name)
        if not kb_path:
            return {"success": False, "error": f"知识库 '{kb_name}' 不存在"}

        file_path = os.path.join(kb_path, "documents", filename)
        deleted_count = 0

        try:
            # 1. 先从向量库删除相关数据（释放资源）
            chroma_dir = self.get_chroma_dir(kb_name)
            if chroma_dir and os.path.exists(chroma_dir):
                vs = VectorStore(persist_directory=chroma_dir, collection_name=collection_name)
                deleted_count = vs.delete_by_source(filename)
                del vs  # 显式释放资源

            # 2. 重建BM25索引（释放资源）
            bm25_path = self.get_bm25_index_path(kb_name)
            if bm25_path and os.path.exists(bm25_path):
                bm25 = BM25Retriever()
                bm25.load(bm25_path)

                # 过滤掉被删除文档的数据
                if hasattr(bm25, 'documents') and hasattr(bm25, 'metadatas'):
                    remaining_chunks = []
                    for doc, meta in zip(bm25.documents, bm25.metadatas):
                        if meta.get('source') != filename:
                            remaining_chunks.append({"text": doc, "metadata": meta})

                    del bm25  # 显式释放资源
                    gc.collect()  # 强制垃圾回收

                    if remaining_chunks:
                        bm25_new = BM25Retriever()
                        bm25_new.index(remaining_chunks)
                        bm25_new.save(bm25_path)
                        del bm25_new
                    else:
                        # 没有剩余数据，删除索引文件
                        os.remove(bm25_path)

            # 3. 强制垃圾回收，确保文件句柄释放
            gc.collect()

            # 4. 最后删除物理文件
            if os.path.exists(file_path):
                # 尝试删除，如果失败则重试
                max_retries = 3
                for attempt in range(max_retries):
                    try:
                        os.remove(file_path)
                        break
                    except PermissionError:
                        if attempt < max_retries - 1:
                            time.sleep(0.5)
                            gc.collect()
                        else:
                            raise

            # 5. 更新ingestion_state
            tracker = IngestionTracker()
            tracker.remove_file_record(filename)

            return {
                "success": True,
                "filename": filename,
                "deleted_vectors": deleted_count,
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def list_documents(self, kb_name: str) -> List[Dict]:
        """
        列出知识库中的所有文档

        Args:
            kb_name: 知识库名称

        Returns:
            list[dict]: 文档列表
        """
        from scripts.ingestion_tracker import IngestionTracker

        docs_dir = self.get_documents_dir(kb_name)
        if not docs_dir or not os.path.exists(docs_dir):
            return []

        documents = []
        tracker = IngestionTracker()

        for filename in os.listdir(docs_dir):
            if not filename.lower().endswith(".pdf"):
                continue

            file_path = os.path.join(docs_dir, filename)
            info = tracker.get_file_info(filename)

            documents.append({
                "filename": filename,
                "file_size": os.path.getsize(file_path) if os.path.exists(file_path) else 0,
                "chunk_count": info.get("chunk_count", 0) if info else 0,
                "processed_at": info.get("processed_at", "") if info else "",
            })

        return documents

    def get_default_knowledge_base(self) -> str:
        """获取默认知识库名称"""
        return DEFAULT_KB_NAME

    def ensure_default_knowledge_base(self) -> Dict:
        """确保默认知识库存在"""
        if not os.path.exists(os.path.join(self.kb_base_dir, DEFAULT_KB_NAME)):
            return self.create_knowledge_base(DEFAULT_KB_NAME)
        return {
            "success": True,
            "name": DEFAULT_KB_NAME,
            "existed": True,
        }


# 全局单例
_kb_manager_instance: Optional[KnowledgeBaseManager] = None


def get_knowledge_base_manager() -> KnowledgeBaseManager:
    """获取知识库管理器单例"""
    global _kb_manager_instance
    if _kb_manager_instance is None:
        _kb_manager_instance = KnowledgeBaseManager()
    return _kb_manager_instance
