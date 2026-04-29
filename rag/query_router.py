# -*- coding: utf-8 -*-
"""查询意图分类器 - 智能判断是否需要知识库检索"""

from enum import Enum
from typing import Optional
import logging

from models.ollama_client import OllamaClient
from config.settings import VLM_MODEL

logger = logging.getLogger(__name__)


class QueryIntent(Enum):
    """查询意图类型"""
    DIRECT = "direct"      # 直接回答（问候、模型信息、功能询问等）
    RAG = "rag"            # 需要知识库检索
    HYBRID = "hybrid"      # 混合模式（可选检索增强）


class QueryRouter:
    """查询意图分类器

    使用LLM判断用户查询是否需要知识库检索
    """

    # 快速规则匹配关键词（优先处理，无需调用模型）
    DIRECT_KEYWORDS = [
        # 问候语
        "你好", "您好", "hi", "hello", "hey", "嗨", "哈喽",
        # 模型身份
        "你是谁", "你是哪个模型", "什么模型", "哪个模型", "你的名字",
        "你是gpt", "你是chatgpt", "你是什么", "介绍一下你自己",
        # 功能询问
        "你能做什么", "你会什么", "有什么功能", "怎么用", "如何使用",
        "帮助", "help", "使用说明", "功能介绍",
        # 元问题
        "如何上传", "怎么上传", "如何创建知识库", "怎么创建",
        "如何切换", "怎么切换", "知识库怎么",
    ]

    # 明确需要检索的关键词
    RAG_KEYWORDS = [
        "是什么", "什么是", "解释", "定义", "原理", "概念",
        "如何实现", "怎么实现", "为什么", "区别", "比较",
        "特点", "作用", "功能", "结构", "组成", "类型",
        "举例", "例子", "应用", "方法", "步骤",
    ]

    CLASSIFICATION_PROMPT = """你是一个查询意图分类器。判断用户的问题是否需要查询知识库。

规则：
- 需要知识库：涉及专业概念、定义、原理、技术细节等问题
- 不需要知识库：问候语、询问模型身份、询问功能用法、一般闲聊

只回答一个词：rag 或 direct
- rag：需要查询知识库
- direct：不需要查询知识库

用户问题：{query}

答案："""

    def __init__(self, model_client: Optional[OllamaClient] = None):
        """初始化分类器

        Args:
            model_client: 模型客户端（用于LLM分类），None则使用规则匹配
        """
        self.model_client = model_client
        self._use_llm = model_client is not None

    def classify(self, query: str) -> QueryIntent:
        """分类查询意图

        Args:
            query: 用户查询文本

        Returns:
            QueryIntent: 意图类型
        """
        query_lower = query.lower().strip()

        # 1. 快速规则匹配
        intent = self._rule_based_classify(query_lower)
        if intent != QueryIntent.HYBRID:
            logger.info(f"[Router] 规则匹配结果: {intent.value}")
            return intent

        # 2. 如果有模型客户端，使用LLM分类
        if self._use_llm and self.model_client:
            intent = self._llm_classify(query)
            logger.info(f"[Router] LLM分类结果: {intent.value}")
            return intent

        # 3. 默认使用RAG
        logger.info("[Router] 默认使用RAG模式")
        return QueryIntent.RAG

    def _rule_based_classify(self, query: str) -> QueryIntent:
        """基于规则的快速分类

        Args:
            query: 已转为小写的查询文本

        Returns:
            QueryIntent: 意图类型，HYBRID表示规则无法确定
        """
        # 检查直接回答关键词
        for keyword in self.DIRECT_KEYWORDS:
            if keyword in query:
                return QueryIntent.DIRECT

        # 检查需要检索的关键词
        for keyword in self.RAG_KEYWORDS:
            if keyword in query:
                return QueryIntent.RAG

        # 无法确定
        return QueryIntent.HYBRID

    def _llm_classify(self, query: str) -> QueryIntent:
        """使用LLM进行意图分类

        Args:
            query: 用户查询文本

        Returns:
            QueryIntent: 意图类型
        """
        try:
            prompt = self.CLASSIFICATION_PROMPT.format(query=query)
            response = self.model_client.chat([
                {"role": "user", "content": prompt}
            ], temperature=0.1)

            result = response.strip().lower()

            if "direct" in result:
                return QueryIntent.DIRECT
            elif "rag" in result:
                return QueryIntent.RAG
            else:
                # 无法解析，默认RAG
                return QueryIntent.RAG

        except Exception as e:
            logger.warning(f"[Router] LLM分类失败: {e}，默认使用RAG")
            return QueryIntent.RAG

    def should_use_rag(self, query: str) -> bool:
        """判断是否应该使用RAG检索

        Args:
            query: 用户查询文本

        Returns:
            bool: True表示需要检索
        """
        intent = self.classify(query)
        return intent != QueryIntent.DIRECT
