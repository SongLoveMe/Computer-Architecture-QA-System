# -*- coding: utf-8 -*-
"""RAG完整流水线 - 检索→重排→生成（增强版：混合LLM + 推理增强 + 智能路由）"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

from typing import Optional, List, Tuple
from rag.hybrid_retriever import HybridRetriever
from rag.reranker import Reranker
from rag.query_router import QueryRouter, QueryIntent
from models.ollama_client import OllamaClient
from config.settings import (
    VLM_MODEL, LLM_MODEL, RERANK_TOP_K,
    MEMORY_MODE, ENABLE_QUERY_EXPANSION, ENABLE_REASONING_ANALYSIS, ENABLE_TITLE_GENERATION
)
from utils.performance_monitor import get_performance_monitor, QueryTimer

# 直接回答系统提示词（不使用知识库）
SYSTEM_PROMPT_DIRECT = """你是一个友好的AI助手。请直接回答用户的问题，简洁明了。"""

# RAG系统提示词
SYSTEM_PROMPT_BASE = """你是一个计算机组成原理领域的专业助教，具备以下能力：
1. 知识解答：准确解释教材中的概念、原理和技术
2. 推理分析：能够基于相关知识进行合理推导和分析
3. 知识综合：能够综合多个知识点，解释它们之间的关联

回答原则：
1. 优先使用参考资料中的信息，标注来源（如[文档1]）
2. 如果参考资料信息不足或不存在，请：
   - 明确说明"参考资料中未直接涉及此问题"
   - 基于相关知识进行合理推导分析
   - 说明推导依据和假设
3. 对于综合性问题，请分析多个相关知识点之间的关联
4. 回答要准确、清晰、有条理"""

# 检索结果充足时的正常Prompt
NORMAL_PROMPT_TEMPLATE = """请基于以下参考资料回答问题。

===参考资料===
{context}
===参考资料结束===

问题：{question}

请给出准确、完整的回答：
1. 核心回答要清晰明了
2. 标注关键信息的来源（如[文档1]）
3. 如有相关概念可以适当展开说明"""

# 检索结果不足时的推理Prompt
REASONING_PROMPT_TEMPLATE = """参考资料有限，系统已进行推理分析。

问题：{question}

参考资料（可能不完全覆盖问题）：
{context}

推理分析：
{llm_reasoning}

请综合以上信息给出完整回答：
1. 首先说明参考资料中已有的内容（标注来源）
2. 补充推理分析得出的结论（说明推理依据）
3. 如果存在不确定性，请明确指出"""

# 查询扩展Prompt
QUERY_EXPAND_PROMPT = """请将以下问题改写为3个不同角度的查询，便于知识库检索。
每个查询一行，只输出查询内容，不要编号和其他内容。

原问题：{question}

改写查询："""

# 推理分析Prompt
REASONING_ANALYSIS_PROMPT = """请分析以下问题，结合参考资料进行推理。

参考资料：
{context}

问题：{question}

请给出：
1. 问题涉及的核心知识点
2. 各知识点之间的关联（如有）
3. 基于参考资料的推理结论

注意：即使参考资料不完全覆盖问题，也请基于相关知识进行合理推理。"""

# 标题生成Prompt
TITLE_GENERATION_PROMPT = """请用10-20个汉字总结以下对话的主题，只输出标题，不要其他内容。

对话内容：
{conversation}

标题："""


class RAGPipeline:
    """RAG完整流水线，串联检索、重排和生成（增强版）"""

    def __init__(self, use_rerank: bool = True, knowledge_base: str = "computer_architecture", memory_mode: str = None):
        self.retriever = HybridRetriever(knowledge_base=knowledge_base)
        self.reranker = Reranker() if use_rerank else None
        self.use_rerank = use_rerank
        self.knowledge_base = knowledge_base
        self.performance_monitor = get_performance_monitor()

        # 内存模式配置
        self.memory_mode = memory_mode or MEMORY_MODE

        # 根据内存模式初始化模型客户端
        self.vlm_client = OllamaClient(model=VLM_MODEL)

        if self.memory_mode == "dual":
            # 双模型模式：VLM + LLM
            self.llm_client = OllamaClient(model=LLM_MODEL)
            self._query_expand_enabled = ENABLE_QUERY_EXPANSION
            self._reasoning_enabled = ENABLE_REASONING_ANALYSIS
            self._title_gen_enabled = ENABLE_TITLE_GENERATION
        elif self.memory_mode == "single_vlm":
            # 单VLM模式：仅使用VLM完成所有任务
            self.llm_client = self.vlm_client  # LLM客户端指向VLM
            self._query_expand_enabled = False
            self._reasoning_enabled = False
            self._title_gen_enabled = False
        elif self.memory_mode == "single_llm":
            # 单LLM模式：仅使用LLM，不支持图像
            self.llm_client = OllamaClient(model=LLM_MODEL)
            self.vlm_client = self.llm_client  # VLM客户端指向LLM
            self._query_expand_enabled = ENABLE_QUERY_EXPANSION
            self._reasoning_enabled = ENABLE_REASONING_ANALYSIS
            self._title_gen_enabled = ENABLE_TITLE_GENERATION
        else:
            # 默认使用单VLM模式
            self.llm_client = self.vlm_client
            self._query_expand_enabled = False
            self._reasoning_enabled = False
            self._title_gen_enabled = False

        # 检索质量阈值
        self.retrieval_score_threshold = 0.3  # 低于此分数视为弱检索

        # 查询路由器（使用已加载的VLM进行意图分类）
        self.query_router = QueryRouter(model_client=self.vlm_client)

    def query(
        self,
        question: str,
        top_k_rerank: int = RERANK_TOP_K,
        stream: bool = False,
        use_query_expand: bool = True,
        force_rag: bool = False,
    ) -> dict:
        """
        执行RAG查询流程（增强版，支持智能路由）

        Args:
            question: 用户问题
            top_k_rerank: 最终保留的文档数量
            stream: 是否流式输出
            use_query_expand: 是否使用查询扩展
            force_rag: 强制使用RAG（跳过意图分类）

        Returns:
            dict: 包含answer、sources、context、metrics的字典
        """
        # 开始性能计时
        timer = self.performance_monitor.start_query(question)
        timer.set_knowledge_base(self.knowledge_base)

        # 智能路由：判断是否需要RAG检索
        if not force_rag:
            intent = self.query_router.classify(question)
            if intent == QueryIntent.DIRECT:
                # 直接回答模式
                return self._direct_answer(question, timer, stream=stream)

        # RAG模式
        timer.set_flags(used_rag=True, used_rerank=self.use_rerank)

        # 1. 查询扩展（可选，仅在启用时执行）
        expanded_queries = [question]
        if use_query_expand and self._query_expand_enabled:
            expanded_queries = self._query_expand(question)

        # 2. 多查询检索
        timer.start_retrieval()
        all_results = []
        for q in expanded_queries:
            results = self.retriever.search(q, top_k_bm25=10, top_k_vector=10)
            all_results.extend(results)

        # 去重合并
        merged_results = self._merge_and_deduplicate(all_results)
        timer.end_retrieval(len(merged_results))

        if not merged_results:
            timer.end_generation()
            timer.finish()
            return {
                "answer": "抱歉，知识库中未找到相关内容，无法回答该问题。建议您换个方式提问或检查知识库是否包含相关文档。",
                "sources": [],
                "context": "",
                "metrics": {"retrieval_count": 0},
            }

        # 3. 重排序
        if self.use_rerank and self.reranker:
            timer.start_rerank()
            reranked = self.reranker.rerank(question, merged_results, top_k=top_k_rerank)
            timer.end_rerank(len(reranked))
        else:
            reranked = merged_results[:top_k_rerank]

        # 4. 构建上下文
        context, sources = self._build_context(reranked)

        # 5. 判断检索质量
        is_weak_retrieval = self._is_retrieval_weak(reranked)

        timer.start_generation()

        if is_weak_retrieval and self._reasoning_enabled:
            # 检索结果不足，启用LLM推理增强模式
            llm_reasoning = self._analyze_with_llm(question, context)
            prompt = REASONING_PROMPT_TEMPLATE.format(
                question=question,
                context=context,
                llm_reasoning=llm_reasoning,
            )
        else:
            prompt = NORMAL_PROMPT_TEMPLATE.format(question=question, context=context)

        # 6. 调用VLM生成最终回答
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_BASE},
            {"role": "user", "content": prompt},
        ]
        answer = self.vlm_client.chat(messages, stream=stream)

        timer.end_generation()
        metrics = timer.finish()

        return {
            "answer": answer,
            "sources": sources,
            "context": context,
            "metrics": {
                "retrieval_count": len(merged_results),
                "reranked_count": len(reranked),
                "is_weak_retrieval": is_weak_retrieval,
                "total_time": round(metrics.total_time, 3),
            },
        }

    def query_with_image(
        self,
        question: str,
        image_path: Optional[str] = None,
        image_base64: Optional[str] = None,
        top_k_rerank: int = RERANK_TOP_K,
        stream: bool = False,
    ) -> dict:
        """
        图文混合RAG查询

        Args:
            question: 用户文本问题
            image_path: 图片文件路径
            image_base64: 图片base64编码
            top_k_rerank: 重排序后保留数量
            stream: 是否流式输出

        Returns:
            dict: 包含answer、sources、context的字典
        """
        timer = self.performance_monitor.start_query(question)
        timer.set_knowledge_base(self.knowledge_base)

        # 1. 如果有图片，先让VLM描述图片内容
        image_description = ""
        if image_path or image_base64:
            image_description = self._describe_image(question, image_path, image_base64)

        # 2. 合并图片描述和用户问题进行检索
        enhanced_query = question
        if image_description:
            enhanced_query = f"{question} {image_description}"

        # 3. 混合检索
        timer.start_retrieval()
        retrieved = self.retriever.search(enhanced_query)
        timer.end_retrieval(len(retrieved) if retrieved else 0)

        if not retrieved:
            timer.end_generation()
            timer.finish()
            return {
                "answer": "抱歉，知识库中未找到相关内容。",
                "sources": [],
                "context": "",
                "image_description": image_description,
            }

        # 4. 重排序
        if self.use_rerank and self.reranker:
            timer.start_rerank()
            reranked = self.reranker.rerank(enhanced_query, retrieved, top_k=top_k_rerank)
            timer.end_rerank(len(reranked))
        else:
            reranked = retrieved[:top_k_rerank]

        # 5. 构建上下文
        context, sources = self._build_context(reranked)

        # 6. 构建图文Prompt并调用VLM
        timer.start_generation()
        prompt = self._build_image_prompt(question, context, has_image=bool(image_path or image_base64))

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_BASE},
            {"role": "user", "content": prompt},
        ]

        # 添加图片到消息
        if image_path:
            with open(image_path, "rb") as f:
                import base64
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            messages[-1]["images"] = [img_b64]
        elif image_base64:
            messages[-1]["images"] = [image_base64]

        answer = self.vlm_client.chat(messages, stream=stream)
        timer.end_generation()
        timer.finish()

        return {
            "answer": answer,
            "sources": sources,
            "context": context,
            "image_description": image_description,
        }

    def _query_expand(self, question: str) -> List[str]:
        """
        使用LLM生成多个查询变体

        Args:
            question: 原始问题

        Returns:
            list: 查询变体列表（包含原始问题）
        """
        try:
            prompt = QUERY_EXPAND_PROMPT.format(question=question)
            response = self.llm_client.chat([{"role": "user", "content": prompt}])

            # 解析输出
            queries = [question]  # 始终包含原始问题
            for line in response.strip().split("\n"):
                line = line.strip()
                if line and len(line) > 3:  # 过滤太短的行
                    # 移除可能的编号前缀
                    if line[0].isdigit() and (line[1] in ".、:："):
                        line = line[2:].strip()
                    queries.append(line)

            return queries[:4]  # 最多4个查询
        except Exception as e:
            print(f"查询扩展失败: {e}")
            return [question]

    def _analyze_with_llm(self, question: str, context: str) -> str:
        """
        使用LLM进行推理分析

        Args:
            question: 用户问题
            context: 检索到的上下文

        Returns:
            str: 推理分析结果
        """
        try:
            prompt = REASONING_ANALYSIS_PROMPT.format(question=question, context=context)
            reasoning = self.llm_client.chat([{"role": "user", "content": prompt}])
            return reasoning
        except Exception as e:
            print(f"推理分析失败: {e}")
            return "无法进行推理分析。"

    def _merge_and_deduplicate(self, results: List[dict]) -> List[dict]:
        """
        合并并去重检索结果

        Args:
            results: 所有检索结果

        Returns:
            list: 去重后的结果
        """
        seen = set()
        merged = []
        for doc in results:
            # 使用文本内容的哈希作为唯一标识
            doc_hash = hash(doc.get("text", "")[:200])
            if doc_hash not in seen:
                seen.add(doc_hash)
                merged.append(doc)
        return merged

    def _is_retrieval_weak(self, results: List[dict]) -> bool:
        """
        判断检索结果是否不足

        Args:
            results: 检索结果

        Returns:
            bool: 是否为弱检索
        """
        if not results:
            return True

        # 检查最高分数
        max_score = max(doc.get("score", 0) for doc in results)
        if max_score < self.retrieval_score_threshold:
            return True

        # 检查有效结果数量
        valid_count = sum(1 for doc in results if doc.get("score", 0) > 0.2)
        return valid_count < 2

    def _build_context(self, docs: List[dict]) -> Tuple[str, List[dict]]:
        """
        构建上下文和来源信息

        Args:
            docs: 文档列表

        Returns:
            tuple: (上下文字符串, 来源列表)
        """
        context_parts = []
        sources = []

        for i, doc in enumerate(docs):
            context_parts.append(
                f"[文档{i+1}] (来源: {doc['metadata'].get('source', '未知')}, "
                f"第{doc['metadata'].get('page', '?')}页)\n{doc['text']}"
            )
            source_info = {
                "source": doc["metadata"].get("source", "未知"),
                "page": doc["metadata"].get("page", "?"),
                "type": doc["metadata"].get("type", "text"),
                "score": doc.get("score", 0),
                "text": doc.get("text", "")[:200] + "...",  # 预览文本
            }
            if source_info not in sources:
                sources.append(source_info)

        context = "\n\n".join(context_parts)
        return context, sources

    def _describe_image(
        self, question: str, image_path: Optional[str] = None, image_base64: Optional[str] = None
    ) -> str:
        """让VLM描述图片内容，用于增强检索"""
        try:
            messages = [
                {"role": "system", "content": "请用简洁的中文描述这张图片的内容，重点关注与计算机组成原理相关的信息。"},
                {"role": "user", "content": f"用户问题: {question}\n\n请描述这张图片中的关键信息。"},
            ]
            if image_path:
                with open(image_path, "rb") as f:
                    import base64
                    img_b64 = base64.b64encode(f.read()).decode("utf-8")
                messages[-1]["images"] = [img_b64]
            elif image_base64:
                messages[-1]["images"] = [image_base64]

            description = self.vlm_client.chat(messages)
            return description
        except Exception as e:
            print(f"图片描述生成失败: {e}")
            return ""

    def _build_image_prompt(self, question: str, context: str, has_image: bool = False) -> str:
        """构建图文混合问答Prompt"""
        img_instruction = "同时请结合图片中的信息，" if has_image else ""
        return (
            f"请基于以下参考资料{img_instruction}回答问题。\n\n"
            f"===参考资料===\n{context}\n"
            f"===参考资料结束===\n\n"
            f"问题：{question}\n\n"
            f"请基于参考资料和图片{img_instruction}给出准确、完整的回答。"
        )

    def generate_title(self, session_id: str, messages: List[dict]) -> str:
        """
        为会话生成标题

        Args:
            session_id: 会话ID（用于日志）
            messages: 对话消息列表

        Returns:
            str: 生成的标题
        """
        if not messages:
            return "新会话"

        # 格式化对话内容
        conversation_lines = []
        for msg in messages[:6]:  # 最多取6条
            role = "用户" if msg.get("role") == "user" else "AI"
            content = msg.get("content", "")[:100]  # 截取前100字符
            conversation_lines.append(f"{role}: {content}")

        conversation = "\n".join(conversation_lines)

        # 如果标题生成功能被禁用，使用回退逻辑
        if not self._title_gen_enabled:
            first_user_msg = next((m for m in messages if m.get("role") == "user"), None)
            if first_user_msg:
                return first_user_msg.get("content", "新会话")[:20] + "..."
            return "新会话"

        try:
            prompt = TITLE_GENERATION_PROMPT.format(conversation=conversation)
            title = self.llm_client.chat([{"role": "user", "content": prompt}])
            return title.strip()[:30]  # 限制标题长度
        except Exception as e:
            print(f"标题生成失败: {e}")
            # 后备：从第一条用户消息截取
            first_user_msg = next((m for m in messages if m.get("role") == "user"), None)
            if first_user_msg:
                return first_user_msg.get("content", "新会话")[:20] + "..."
            return "新会话"

    def _direct_answer(
        self,
        question: str,
        timer: QueryTimer,
        stream: bool = False,
    ) -> dict:
        """
        直接回答模式（不使用知识库检索）

        Args:
            question: 用户问题
            timer: 性能计时器
            stream: 是否流式输出

        Returns:
            dict: 包含answer、sources、context、metrics的字典
        """
        timer.set_flags(used_rag=False, used_rerank=False)
        timer.start_generation()

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_DIRECT},
            {"role": "user", "content": question},
        ]
        answer = self.vlm_client.chat(messages, stream=stream)

        timer.end_generation()
        metrics = timer.finish()

        return {
            "answer": answer,
            "sources": [],
            "context": "",
            "metrics": {
                "retrieval_count": 0,
                "reranked_count": 0,
                "is_weak_retrieval": False,
                "total_time": round(metrics.total_time, 3),
                "mode": "direct",
            },
        }
