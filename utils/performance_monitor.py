# -*- coding: utf-8 -*-
"""性能监控模块 - 追踪查询响应时间、检索效率等指标"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import time
import json
from dataclasses import dataclass, field, asdict
from typing import Optional, List
from datetime import datetime
from config.settings import BASE_DIR

PERFORMANCE_LOG_FILE = os.path.join(BASE_DIR, "data", "performance_log.json")


@dataclass
class QueryMetrics:
    """单次查询的性能指标"""

    question: str
    retrieval_time: float = 0.0  # 检索耗时(秒)
    rerank_time: Optional[float] = None  # 重排耗时
    generation_time: float = 0.0  # 生成耗时
    total_time: float = 0.0  # 总耗时
    retrieval_count: int = 0  # 检索结果数
    rerank_top_k: int = 0  # 最终使用的结果数
    used_rag: bool = True  # 是否使用RAG
    used_rerank: bool = True  # 是否使用Rerank
    knowledge_base: str = "computer_architecture"  # 使用的知识库
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "question": self.question,
            "retrieval_time": round(self.retrieval_time, 3),
            "rerank_time": round(self.rerank_time, 3) if self.rerank_time else None,
            "generation_time": round(self.generation_time, 3),
            "total_time": round(self.total_time, 3),
            "retrieval_count": self.retrieval_count,
            "rerank_top_k": self.rerank_top_k,
            "used_rag": self.used_rag,
            "used_rerank": self.used_rerank,
            "knowledge_base": self.knowledge_base,
            "timestamp": self.timestamp,
        }


class QueryTimer:
    """查询计时器 - 用于测量查询各阶段耗时"""

    def __init__(self, question: str, monitor: "PerformanceMonitor"):
        self.question = question
        self.monitor = monitor
        self.start_time = time.time()
        self._retrieval_start: Optional[float] = None
        self._rerank_start: Optional[float] = None
        self._generation_start: Optional[float] = None
        self.retrieval_time: float = 0.0
        self.rerank_time: Optional[float] = None
        self.generation_time: float = 0.0
        self.retrieval_count: int = 0
        self.rerank_top_k: int = 0
        self.used_rag: bool = True
        self.used_rerank: bool = True
        self.knowledge_base: str = "computer_architecture"

    def start_retrieval(self) -> "QueryTimer":
        """开始检索计时"""
        self._retrieval_start = time.time()
        return self

    def end_retrieval(self, count: int) -> "QueryTimer":
        """结束检索计时"""
        if self._retrieval_start:
            self.retrieval_time = time.time() - self._retrieval_start
            self.retrieval_count = count
        return self

    def start_rerank(self) -> "QueryTimer":
        """开始重排计时"""
        self._rerank_start = time.time()
        return self

    def end_rerank(self, top_k: int) -> "QueryTimer":
        """结束重排计时"""
        if self._rerank_start:
            self.rerank_time = time.time() - self._rerank_start
            self.rerank_top_k = top_k
        return self

    def start_generation(self) -> "QueryTimer":
        """开始生成计时"""
        self._generation_start = time.time()
        return self

    def end_generation(self) -> "QueryTimer":
        """结束生成计时"""
        if self._generation_start:
            self.generation_time = time.time() - self._generation_start
        return self

    def set_flags(self, used_rag: bool = True, used_rerank: bool = True) -> "QueryTimer":
        """设置RAG和Rerank标志"""
        self.used_rag = used_rag
        self.used_rerank = used_rerank
        return self

    def set_knowledge_base(self, kb_name: str) -> "QueryTimer":
        """设置知识库名称"""
        self.knowledge_base = kb_name
        return self

    def finish(self) -> QueryMetrics:
        """完成计时并记录指标"""
        total_time = time.time() - self.start_time
        metrics = QueryMetrics(
            question=self.question,
            retrieval_time=self.retrieval_time,
            rerank_time=self.rerank_time,
            generation_time=self.generation_time,
            total_time=total_time,
            retrieval_count=self.retrieval_count,
            rerank_top_k=self.rerank_top_k,
            used_rag=self.used_rag,
            used_rerank=self.used_rerank,
            knowledge_base=self.knowledge_base,
        )
        self.monitor.record_query(metrics)
        return metrics


class PerformanceMonitor:
    """性能监控器 - 收集和统计查询性能数据"""

    def __init__(self, log_file: str = PERFORMANCE_LOG_FILE):
        self.log_file = log_file
        self.metrics_history: List[QueryMetrics] = []
        self._load_history()

    def _load_history(self) -> None:
        """从日志文件加载历史记录"""
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            data = json.loads(line)
                            self.metrics_history.append(QueryMetrics(**data))
            except (json.JSONDecodeError, IOError):
                pass

    def start_query(self, question: str) -> QueryTimer:
        """开始一次查询，返回计时器"""
        return QueryTimer(question, self)

    def record_query(self, metrics: QueryMetrics) -> None:
        """记录查询指标"""
        self.metrics_history.append(metrics)
        self._save_to_file(metrics)

    def _save_to_file(self, metrics: QueryMetrics) -> None:
        """追加保存到日志文件"""
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics.to_dict(), ensure_ascii=False) + "\n")

    def get_summary(self, recent_n: int = 50, knowledge_base: Optional[str] = None) -> dict:
        """获取最近N次查询的统计摘要"""
        # 筛选数据
        if knowledge_base:
            filtered = [m for m in self.metrics_history if m.knowledge_base == knowledge_base]
        else:
            filtered = self.metrics_history

        recent = filtered[-recent_n:] if filtered else []

        if not recent:
            return {
                "total_queries": len(self.metrics_history),
                "recent_queries": 0,
                "avg_retrieval_time": 0,
                "avg_rerank_time": 0,
                "avg_generation_time": 0,
                "avg_total_time": 0,
            }

        # 计算统计值
        retrieval_times = [m.retrieval_time for m in recent if m.retrieval_time > 0]
        rerank_times = [m.rerank_time for m in recent if m.rerank_time is not None]
        generation_times = [m.generation_time for m in recent if m.generation_time > 0]

        return {
            "total_queries": len(self.metrics_history),
            "recent_queries": len(recent),
            "avg_retrieval_time": round(sum(retrieval_times) / len(retrieval_times), 3) if retrieval_times else 0,
            "avg_rerank_time": round(sum(rerank_times) / len(rerank_times), 3) if rerank_times else 0,
            "avg_generation_time": round(sum(generation_times) / len(generation_times), 3) if generation_times else 0,
            "avg_total_time": round(sum(m.total_time for m in recent) / len(recent), 3),
        }

    def get_all_metrics(self) -> List[QueryMetrics]:
        """获取所有指标"""
        return self.metrics_history

    def clear_history(self) -> None:
        """清空历史记录"""
        self.metrics_history.clear()
        if os.path.exists(self.log_file):
            os.remove(self.log_file)


# 全局单例
_monitor_instance: Optional[PerformanceMonitor] = None


def get_performance_monitor() -> PerformanceMonitor:
    """获取性能监控器单例"""
    global _monitor_instance
    if _monitor_instance is None:
        _monitor_instance = PerformanceMonitor()
    return _monitor_instance
