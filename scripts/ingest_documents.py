# -*- coding: utf-8 -*-
"""文档入库脚本 - 支持增量构建、进度回调、多知识库"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import time
from typing import Optional, Callable, List, Dict

# 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.document_parser import DocumentParser
from rag.embedder import TextEmbedder
from rag.vector_store import VectorStore
from rag.bm25_retriever import BM25Retriever
from rag.knowledge_base_manager import get_knowledge_base_manager
from scripts.ingestion_tracker import IngestionTracker
from scripts.migrate_kb import auto_migrate_if_needed, list_knowledge_bases
from config.settings import (
    KNOWLEDGE_BASE_DIR,
    KB_BASE_DIR,
    DEFAULT_KB_NAME,
)


class IngestionProgress:
    """构建进度追踪器"""

    def __init__(self, total_files: int):
        self.total_files = total_files
        self.processed_files = 0
        self.current_file = ""
        self.start_time = time.time()
        self.chunks_processed = 0
        self.current_stage = "初始化"

    def update(self, filename: str, chunks: int, stage: str = "解析") -> None:
        """更新进度"""
        self.processed_files += 1
        self.current_file = filename
        self.chunks_processed += chunks
        self.current_stage = stage

    def get_progress_info(self) -> Dict:
        """获取进度信息"""
        elapsed = time.time() - self.start_time
        if self.processed_files > 0 and self.total_files > 0:
            avg_time_per_file = elapsed / self.processed_files
            remaining_files = self.total_files - self.processed_files
            estimated_remaining = avg_time_per_file * remaining_files
            progress_percent = (self.processed_files / self.total_files) * 100
        else:
            estimated_remaining = 0
            progress_percent = 0

        return {
            "progress": progress_percent,
            "processed_files": self.processed_files,
            "total_files": self.total_files,
            "current_file": self.current_file,
            "chunks_processed": self.chunks_processed,
            "elapsed_time": self._format_time(elapsed),
            "estimated_remaining": self._format_time(estimated_remaining),
            "current_stage": self.current_stage,
        }

    def _format_time(self, seconds: float) -> str:
        """格式化时间"""
        if seconds < 60:
            return f"{int(seconds)}秒"
        elif seconds < 3600:
            return f"{int(seconds / 60)}分{int(seconds % 60)}秒"
        else:
            return f"{int(seconds / 3600)}小时{int((seconds % 3600) / 60)}分"


def ingest_incremental(
    knowledge_base: str = DEFAULT_KB_NAME,
    force_rebuild: bool = False,
    progress_callback: Optional[Callable[[Dict], None]] = None,
) -> Dict:
    """
    增量入库 - 只处理新增或修改的PDF文件

    Args:
        knowledge_base: 知识库名称
        force_rebuild: 是否强制重建（清空现有数据）
        progress_callback: 进度回调函数

    Returns:
        dict: 处理结果
    """
    # 先尝试自动迁移
    auto_migrate_if_needed()

    kb_manager = get_knowledge_base_manager()
    tracker = IngestionTracker()

    # 获取知识库路径
    docs_dir = kb_manager.get_documents_dir(knowledge_base)
    chroma_dir = kb_manager.get_chroma_dir(knowledge_base)
    bm25_path = kb_manager.get_bm25_index_path(knowledge_base)

    if not docs_dir:
        return {
            "success": False,
            "error": f"知识库 '{knowledge_base}' 不存在",
        }

    # 确保目录存在
    os.makedirs(docs_dir, exist_ok=True)

    # 扫描PDF文件
    pdf_files = [
        os.path.join(docs_dir, f)
        for f in os.listdir(docs_dir)
        if f.lower().endswith(".pdf")
    ]

    if not pdf_files:
        return {
            "success": True,
            "message": "未找到PDF文件",
            "processed": 0,
        }

    # 初始化进度
    progress = IngestionProgress(len(pdf_files))

    if force_rebuild:
        tracker.clear_knowledge_base(knowledge_base)
        new_files = pdf_files
        progress.current_stage = "强制重建"
    else:
        # 筛选需要处理的文件
        new_files = []
        existing_files = set(tracker.get_processed_files(knowledge_base))
        current_files = set(os.path.basename(f) for f in pdf_files)

        # 检测已删除的文件
        deleted_files = existing_files - current_files
        for deleted in deleted_files:
            tracker.remove_file_record(deleted)
            print(f"检测到文件已删除: {deleted}")

        # 检测新增/修改的文件
        for pdf_path in pdf_files:
            if not tracker.is_file_processed(pdf_path):
                new_files.append(pdf_path)

    if not new_files:
        return {
            "success": True,
            "message": "所有文件已处理，无需增量更新",
            "processed": 0,
        }

    print(f"需要处理 {len(new_files)} 个文件")

    # 初始化组件
    parser = DocumentParser(use_ocr=True)
    vector_store = VectorStore(persist_directory=chroma_dir, collection_name=knowledge_base)
    bm25_retriever = BM25Retriever()

    if force_rebuild:
        vector_store.clear()

    # 加载现有BM25索引
    if bm25_path and os.path.exists(bm25_path) and not force_rebuild:
        bm25_retriever.load(bm25_path)

    # 解析新文件
    new_chunks = []
    for pdf_path in new_files:
        filename = os.path.basename(pdf_path)
        progress.current_stage = f"解析 {filename}"

        if progress_callback:
            progress_callback(progress.get_progress_info())

        try:
            chunks = parser.parse_pdf(pdf_path)
            new_chunks.extend(chunks)
            tracker.mark_file_processed(pdf_path, len(chunks), knowledge_base)
            progress.update(filename, len(chunks))
            print(f"  - {filename}: {len(chunks)} 个文档块")
        except Exception as e:
            print(f"  - {filename}: 解析失败 - {e}")
            progress.update(filename, 0, "失败")

    if not new_chunks:
        return {
            "success": True,
            "message": "未提取到任何内容",
            "processed": len(new_files),
        }

    # 向量化
    progress.current_stage = "向量化"
    if progress_callback:
        progress_callback(progress.get_progress_info())

    vector_store.add_documents(new_chunks)

    # 更新BM25索引
    progress.current_stage = "更新索引"
    if progress_callback:
        progress_callback(progress.get_progress_info())

    # 合并BM25数据
    existing_docs = getattr(bm25_retriever, 'documents', [])
    existing_metas = getattr(bm25_retriever, 'metadatas', [])

    all_chunks = [
        {"text": t, "metadata": m}
        for t, m in zip(existing_docs, existing_metas)
    ] + new_chunks

    bm25_retriever.index(all_chunks)
    bm25_retriever.save(bm25_path)

    # 完成
    result = {
        "success": True,
        "message": "处理完成",
        "processed": len(new_files),
        "chunks": len(new_chunks),
        "total_docs": vector_store.get_document_count(),
        "progress": progress.get_progress_info(),
    }

    return result


def process_pdf_file(
    pdf_path: str,
    knowledge_base: str = DEFAULT_KB_NAME,
    progress_callback: Optional[Callable[[Dict], None]] = None,
) -> Dict:
    """
    处理单个PDF文件

    Args:
        pdf_path: PDF文件路径
        knowledge_base: 目标知识库
        progress_callback: 进度回调

    Returns:
        dict: 处理结果
    """
    kb_manager = get_knowledge_base_manager()
    tracker = IngestionTracker()

    chroma_dir = kb_manager.get_chroma_dir(knowledge_base)
    bm25_path = kb_manager.get_bm25_index_path(knowledge_base)

    progress = IngestionProgress(1)
    progress.current_stage = "解析PDF"

    if progress_callback:
        progress_callback(progress.get_progress_info())

    try:
        parser = DocumentParser(use_ocr=True)
        chunks = parser.parse_pdf(pdf_path)

        if not chunks:
            return {
                "success": False,
                "error": "无法提取PDF内容",
                "chunks": 0,
            }

        progress.current_stage = "向量化"
        if progress_callback:
            progress_callback(progress.get_progress_info())

        vector_store = VectorStore(persist_directory=chroma_dir, collection_name=knowledge_base)
        vector_store.add_documents(chunks)

        progress.current_stage = "更新索引"
        if progress_callback:
            progress_callback(progress.get_progress_info())

        # 更新BM25索引
        bm25_retriever = BM25Retriever()
        if bm25_path and os.path.exists(bm25_path):
            bm25_retriever.load(bm25_path)
            existing_docs = getattr(bm25_retriever, 'documents', [])
            existing_metas = getattr(bm25_retriever, 'metadatas', [])
            all_chunks = [
                {"text": t, "metadata": m}
                for t, m in zip(existing_docs, existing_metas)
            ] + chunks
            bm25_retriever.index(all_chunks)
        else:
            bm25_retriever.index(chunks)
        bm25_retriever.save(bm25_path)

        tracker.mark_file_processed(pdf_path, len(chunks), knowledge_base)

        progress.update(os.path.basename(pdf_path), len(chunks), "完成")

        return {
            "success": True,
            "filename": os.path.basename(pdf_path),
            "chunks": len(chunks),
            "total_docs": vector_store.get_document_count(),
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "chunks": 0,
        }


def process_uploaded_pdf(
    file_path: str,
    knowledge_base: str = DEFAULT_KB_NAME,
    save_to_kb: bool = True,
    progress_callback: Optional[Callable[[Dict], None]] = None,
) -> Dict:
    """
    处理UI上传的PDF文件

    Args:
        file_path: 上传的临时文件路径
        knowledge_base: 目标知识库
        save_to_kb: 是否保存到知识库目录
        progress_callback: 进度回调

    Returns:
        dict: 处理结果
    """
    kb_manager = get_knowledge_base_manager()

    if save_to_kb:
        docs_dir = kb_manager.get_documents_dir(knowledge_base)
        if not docs_dir:
            # 确保知识库存在
            kb_manager.create_knowledge_base(knowledge_base)
            docs_dir = kb_manager.get_documents_dir(knowledge_base)

        filename = os.path.basename(file_path)
        target_path = os.path.join(docs_dir, filename)

        # 处理重名文件
        if os.path.exists(target_path):
            base, ext = os.path.splitext(filename)
            counter = 1
            while os.path.exists(target_path):
                target_path = os.path.join(docs_dir, f"{base}_{counter}{ext}")
                counter += 1

        # 复制文件到知识库目录
        import shutil
        shutil.copy(file_path, target_path)
        file_path = target_path

    return process_pdf_file(file_path, knowledge_base, progress_callback)


def ingest_all(force_rebuild: bool = False) -> None:
    """
    扫描并入库所有知识库文档（命令行入口）

    Args:
        force_rebuild: 是否强制重建
    """
    print("=" * 60)
    print("  智能问答系统 - 文档入库工具")
    print("=" * 60)

    # 先尝试自动迁移
    migrated = auto_migrate_if_needed()
    if migrated:
        print("已自动迁移到新的知识库结构")

    # 列出所有知识库
    kbs = list_knowledge_bases()
    if not kbs:
        # 创建默认知识库
        kb_manager = get_knowledge_base_manager()
        kb_manager.create_knowledge_base(DEFAULT_KB_NAME)
        print(f"已创建默认知识库: {DEFAULT_KB_NAME}")
        kbs = list_knowledge_bases()

    print(f"\n找到 {len(kbs)} 个知识库:")
    for kb in kbs:
        status = "✓ 已构建" if kb["is_ready"] else "○ 未构建"
        print(f"  - {kb['name']}: {kb['document_count']}个文档 {status}")

    # 处理每个知识库
    for kb in kbs:
        print(f"\n{'=' * 40}")
        print(f"处理知识库: {kb['name']}")
        print("=" * 40)

        result = ingest_incremental(
            knowledge_base=kb["name"],
            force_rebuild=force_rebuild,
            progress_callback=lambda p: print(
                f"\r  进度: {p['progress']:.1f}% | "
                f"文件: {p['processed_files']}/{p['total_files']} | "
                f"文档块: {p['chunks_processed']} | "
                f"用时: {p['elapsed_time']}",
                end="",
            ),
        )

        print(f"\n\n结果: {result.get('message', '完成')}")
        if result.get("chunks"):
            print(f"  提取文档块: {result['chunks']}")
            print(f"  总文档数: {result.get('total_docs', 0)}")

    print("\n" + "=" * 60)
    print("  文档入库完成！")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="知识库文档入库工具")
    parser.add_argument("--force", action="store_true", help="强制重建（清空现有数据）")
    parser.add_argument("--kb", type=str, default=DEFAULT_KB_NAME, help="指定知识库名称")
    parser.add_argument("--list", action="store_true", help="列出所有知识库")

    args = parser.parse_args()

    if args.list:
        kbs = list_knowledge_bases()
        print("\n知识库列表:")
        for kb in kbs:
            print(f"  - {kb['name']}: {kb['document_count']}个文档, 向量库: {'✓' if kb['has_vector_store'] else '✗'}, BM25: {'✓' if kb['has_bm25'] else '✗'}")
    else:
        ingest_all(force_rebuild=args.force)
