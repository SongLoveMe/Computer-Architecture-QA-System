# -*- coding: utf-8 -*-
"""Rerank对比评估脚本 - 测试不同检索模式的检索质量"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

# 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.hybrid_retriever import HybridRetriever
from rag.reranker import Reranker
from rag.vector_store import VectorStore
from rag.bm25_retriever import BM25Retriever
from config.settings import BM25_TOP_K, VECTOR_TOP_K, RERANK_TOP_K


# 计算机组成原理测试问题集
TEST_QUESTIONS = [
    {
        "question": "什么是流水线冒险？有哪些类型？",
        "expected_keywords": ["冒险", "数据", "控制", "结构"],
    },
    {
        "question": "Cache的映射方式有哪几种？",
        "expected_keywords": ["直接映射", "全相联", "组相联"],
    },
    {
        "question": "什么是虚拟存储器？",
        "expected_keywords": ["虚拟", "物理", "页表", "地址"],
    },
    {
        "question": "CPU由哪几个主要部件组成？",
        "expected_keywords": ["运算器", "控制器", "寄存器", "ALU"],
    },
    {
        "question": "什么是中断？中断处理的过程是什么？",
        "expected_keywords": ["中断", "断点", "现场", "返回"],
    },
    {
        "question": "指令周期包括哪几个阶段？",
        "expected_keywords": ["取指", "译码", "执行", "写回"],
    },
    {
        "question": "总线按功能分为哪几类？",
        "expected_keywords": ["数据总线", "地址总线", "控制总线"],
    },
    {
        "question": "什么是存储器的层次结构？",
        "expected_keywords": ["寄存器", "Cache", "主存", "辅存"],
    },
    {
        "question": "什么是DMA方式？与中断方式有何区别？",
        "expected_keywords": ["DMA", "中断", "数据传输", "CPU"],
    },
    {
        "question": "什么是RISC和CISC？它们的区别是什么？",
        "expected_keywords": ["RISC", "CISC", "指令", "复杂"],
    },
]


def keyword_hit_rate(results, keywords, top_k=5):
    """
    计算关键词命中率：检索结果中包含关键词的比例

    Args:
        results: 检索结果列表
        keywords: 期望关键词列表
        top_k: 只看前K个结果

    Returns:
        float: 命中率 (0-1)
    """
    if not results:
        return 0.0

    top_results = results[:top_k]
    combined_text = " ".join([r["text"] for r in top_results])

    hits = sum(1 for kw in keywords if kw in combined_text)
    return hits / len(keywords)


def evaluate():
    """执行Rerank对比评估"""
    print("=" * 60)
    print("  RAG检索模式对比评估")
    print("=" * 60)

    # 初始化组件
    print("\n正在初始化检索组件...")
    vector_store = VectorStore()
    bm25_retriever = BM25Retriever()
    bm25_index_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "bm25_index.pkl"
    )

    if os.path.exists(bm25_index_path):
        bm25_retriever.load(bm25_index_path)
    else:
        print("BM25索引文件不存在，请先运行 ingest_documents.py")
        return

    retriever = HybridRetriever(vector_store=vector_store, bm25_retriever=bm25_retriever)
    reranker = Reranker()

    # 检查向量库
    doc_count = vector_store.get_document_count()
    if doc_count == 0:
        print("向量库为空，请先运行 ingest_documents.py")
        return

    print(f"向量库文档数: {doc_count}")
    print(f"BM25索引文档数: {len(bm25_retriever.documents)}")
    print(f"测试问题数: {len(TEST_QUESTIONS)}")

    # 三种模式评估
    modes = {
        "仅向量检索": "vector_only",
        "混合检索（无Rerank）": "hybrid_no_rerank",
        "混合检索+Rerank": "hybrid_with_rerank",
    }

    results_all = {mode: [] for mode in modes}

    print("\n" + "-" * 60)
    print("开始评估...")
    print("-" * 60)

    for i, test in enumerate(TEST_QUESTIONS):
        question = test["question"]
        keywords = test["expected_keywords"]
        print(f"\n问题 {i+1}: {question}")

        for mode_name, mode_key in modes.items():
            if mode_key == "vector_only":
                results = retriever.search_vector_only(question, top_k=VECTOR_TOP_K)
            elif mode_key == "hybrid_no_rerank":
                results = retriever.search(question)
            elif mode_key == "hybrid_with_rerank":
                raw_results = retriever.search(question)
                results = reranker.rerank(question, raw_results, top_k=RERANK_TOP_K)

            hit_rate = keyword_hit_rate(results, keywords, top_k=RERANK_TOP_K)
            results_all[mode_name].append(hit_rate)

            # 显示top-1结果摘要
            top1_preview = results[0]["text"][:60] + "..." if results else "(无结果)"
            print(f"  [{mode_name}] 命中率: {hit_rate:.2f} | Top1: {top1_preview}")

    # 汇总结果
    print("\n" + "=" * 60)
    print("  评估结果汇总")
    print("=" * 60)
    print(f"\n{'模式':<20} {'平均命中率':<12} {'详细'}")
    print("-" * 60)

    for mode_name in modes:
        avg = sum(results_all[mode_name]) / len(results_all[mode_name])
        details = [f"{r:.2f}" for r in results_all[mode_name]]
        print(f"{mode_name:<20} {avg:<12.3f} {', '.join(details)}")

    print("\n结论：")
    avg_scores = {
        name: sum(scores) / len(scores)
        for name, scores in results_all.items()
    }
    best = max(avg_scores, key=avg_scores.get)
    print(f"  最佳模式: {best} (平均命中率: {avg_scores[best]:.3f})")

    # 对比分析
    no_rerank = avg_scores.get("混合检索（无Rerank）", 0)
    with_rerank = avg_scores.get("混合检索+Rerank", 0)
    improvement = (with_rerank - no_rerank) / no_rerank * 100 if no_rerank > 0 else 0
    print(f"  Rerank提升: {improvement:+.1f}%")


if __name__ == "__main__":
    evaluate()
