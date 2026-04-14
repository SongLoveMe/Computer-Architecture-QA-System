# -*- coding: utf-8 -*-
"""文档入库脚本 - 扫描knowledge_base目录下的PDF文件，解析并存储到向量库"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

# 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.document_parser import DocumentParser
from rag.embedder import TextEmbedder
from rag.vector_store import VectorStore
from rag.bm25_retriever import BM25Retriever
from config.settings import KNOWLEDGE_BASE_DIR


def ingest_all(force_rebuild=False):
    """
    扫描并入库所有知识库文档

    Args:
        force_rebuild: 是否强制重建（清空现有数据）
    """
    print("=" * 60)
    print("  计算机组成原理知识库 - 文档入库工具")
    print("=" * 60)

    # 检查文档目录
    if not os.path.exists(KNOWLEDGE_BASE_DIR):
        os.makedirs(KNOWLEDGE_BASE_DIR, exist_ok=True)
        print(f"已创建知识库目录: {KNOWLEDGE_BASE_DIR}")
        print("请将PDF文件放入该目录后重新运行此脚本。")
        return

    # 扫描PDF文件
    pdf_files = [
        os.path.join(KNOWLEDGE_BASE_DIR, f)
        for f in os.listdir(KNOWLEDGE_BASE_DIR)
        if f.lower().endswith(".pdf")
    ]

    if not pdf_files:
        print(f"未在 {KNOWLEDGE_BASE_DIR} 中找到PDF文件。")
        print("请将计算机组成原理相关的PDF教材放入该目录。")
        return

    print(f"\n找到 {len(pdf_files)} 个PDF文件:")
    for f in pdf_files:
        print(f"  - {os.path.basename(f)}")

    # 初始化组件
    print("\n正在初始化文档解析器...")
    parser = DocumentParser(use_ocr=True)

    print("正在初始化向量存储...")
    vector_store = VectorStore()
    if force_rebuild:
        vector_store.clear()
        print("已清空现有向量库")

    bm25_retriever = BM25Retriever()

    # 如果不是强制重建，先加载现有BM25索引
    bm25_index_path = os.path.join(KNOWLEDGE_BASE_DIR, "..", "bm25_index.pkl")
    bm25_index_path = os.path.normpath(bm25_index_path)
    existing_chunks = []

    # 解析所有文档
    all_chunks = []
    for pdf_path in pdf_files:
        print(f"\n正在解析: {os.path.basename(pdf_path)}")
        try:
            chunks = parser.parse_pdf(pdf_path)
            all_chunks.extend(chunks)
            print(f"  提取了 {len(chunks)} 个文档块")
        except Exception as e:
            print(f"  解析失败: {e}")
            continue

    if not all_chunks:
        print("\n未提取到任何文档内容，请检查PDF文件。")
        return

    print(f"\n共提取 {len(all_chunks)} 个文档块")

    # 按类型统计
    type_count = {}
    for chunk in all_chunks:
        t = chunk["metadata"]["type"]
        type_count[t] = type_count.get(t, 0) + 1
    print("文档块类型分布:")
    for t, c in type_count.items():
        print(f"  - {t}: {c} 块")

    # 存入向量库
    print("\n正在向量化并存入Chroma...")
    vector_store.add_documents(all_chunks)

    # 构建BM25索引
    print("\n正在构建BM25索引...")
    bm25_retriever.index(all_chunks)
    bm25_retriever.save(bm25_index_path)

    # 完成
    print("\n" + "=" * 60)
    print("  文档入库完成！")
    print(f"  向量库文档数: {vector_store.get_document_count()}")
    print(f"  BM25索引文档数: {len(all_chunks)}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="知识库文档入库工具")
    parser.add_argument("--force", action="store_true", help="强制重建（清空现有数据）")
    args = parser.parse_args()

    ingest_all(force_rebuild=args.force)
