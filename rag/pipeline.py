# -*- coding: utf-8 -*-
"""RAG完整流水线 - 检索→重排→生成"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

from rag.hybrid_retriever import HybridRetriever
from rag.reranker import Reranker
from models.ollama_client import OllamaClient
from config.settings import VLM_MODEL, RERANK_TOP_K


class RAGPipeline:
    """RAG完整流水线，串联检索、重排和生成"""

    def __init__(self, use_rerank=True):
        self.retriever = HybridRetriever()
        self.reranker = Reranker() if use_rerank else None
        self.llm_client = OllamaClient(model=VLM_MODEL)
        self.use_rerank = use_rerank

    def query(self, question, top_k_rerank=RERANK_TOP_K, stream=False):
        """
        执行RAG查询流程

        Args:
            question: 用户问题
            top_k_rerank: 最终保留的文档数量
            stream: 是否流式输出

        Returns:
            dict: 包含answer、sources、context的字典
        """
        # 1. 混合检索
        retrieved = self.retriever.search(question)
        if not retrieved:
            return {
                "answer": "抱歉，知识库中未找到相关内容，无法回答该问题。",
                "sources": [],
                "context": "",
            }

        # 2. 重排序（可选）
        if self.use_rerank and self.reranker:
            reranked = self.reranker.rerank(question, retrieved, top_k=top_k_rerank)
        else:
            reranked = retrieved[:top_k_rerank]

        # 3. 构建上下文
        context_parts = []
        sources = []
        for i, doc in enumerate(reranked):
            context_parts.append(f"[文档{i+1}] (来源: {doc['metadata'].get('source', '未知')}, "
                               f"第{doc['metadata'].get('page', '?')}页)\n{doc['text']}")
            source_info = {
                "source": doc["metadata"].get("source", "未知"),
                "page": doc["metadata"].get("page", "?"),
                "type": doc["metadata"].get("type", "text"),
                "score": doc.get("score", 0),
            }
            if source_info not in sources:
                sources.append(source_info)

        context = "\n\n".join(context_parts)

        # 4. 构建Prompt
        prompt = self._build_prompt(question, context)

        # 5. 调用LLM生成回答
        messages = [
            {"role": "system", "content": "你是一个计算机组成原理领域的专业助教，请基于提供的参考资料回答问题。如果参考资料中没有相关信息，请诚实说明。回答要准确、清晰、有条理。"},
            {"role": "user", "content": prompt},
        ]
        answer = self.llm_client.chat(messages, stream=stream)

        return {
            "answer": answer,
            "sources": sources,
            "context": context,
        }

    def query_with_image(self, question, image_path=None, image_base64=None,
                         top_k_rerank=RERANK_TOP_K, stream=False):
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
        # 1. 如果有图片，先让VLM描述图片内容，用于增强检索
        image_description = ""
        if image_path or image_base64:
            image_description = self._describe_image(question, image_path, image_base64)

        # 2. 合并图片描述和用户问题进行检索
        enhanced_query = question
        if image_description:
            enhanced_query = f"{question} {image_description}"

        # 3. 混合检索
        retrieved = self.retriever.search(enhanced_query)
        if not retrieved:
            return {
                "answer": "抱歉，知识库中未找到相关内容。",
                "sources": [],
                "context": "",
            }

        # 4. 重排序
        if self.use_rerank and self.reranker:
            reranked = self.reranker.rerank(enhanced_query, retrieved, top_k=top_k_rerank)
        else:
            reranked = retrieved[:top_k_rerank]

        # 5. 构建上下文
        context_parts = []
        sources = []
        for i, doc in enumerate(reranked):
            context_parts.append(f"[文档{i+1}] (来源: {doc['metadata'].get('source', '未知')}, "
                               f"第{doc['metadata'].get('page', '?')}页)\n{doc['text']}")
            source_info = {
                "source": doc["metadata"].get("source", "未知"),
                "page": doc["metadata"].get("page", "?"),
                "type": doc["metadata"].get("type", "text"),
                "score": doc.get("score", 0),
            }
            if source_info not in sources:
                sources.append(source_info)

        context = "\n\n".join(context_parts)

        # 6. 构建图文Prompt并调用VLM
        prompt = self._build_image_prompt(question, context, has_image=bool(image_path or image_base64))

        messages = [
            {"role": "system", "content": "你是一个计算机组成原理领域的专业助教，能够理解图片和文字。请基于提供的参考资料和图片回答问题。"},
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

        answer = self.llm_client.chat(messages, stream=stream)

        return {
            "answer": answer,
            "sources": sources,
            "context": context,
            "image_description": image_description,
        }

    def _describe_image(self, question, image_path=None, image_base64=None):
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

            description = self.llm_client.chat(messages)
            return description
        except Exception as e:
            print(f"图片描述生成失败: {e}")
            return ""

    def _build_prompt(self, question, context):
        """构建文本问答Prompt"""
        return (
            f"请基于以下参考资料回答问题。\n\n"
            f"===参考资料===\n{context}\n"
            f"===参考资料结束===\n\n"
            f"问题：{question}\n\n"
            f"请基于参考资料给出准确、完整的回答。如果参考资料中没有相关信息，请说明。"
        )

    def _build_image_prompt(self, question, context, has_image=False):
        """构建图文混合问答Prompt"""
        img_instruction = "同时请结合图片中的信息，" if has_image else ""
        return (
            f"请基于以下参考资料{img_instruction}回答问题。\n\n"
            f"===参考资料===\n{context}\n"
            f"===参考资料结束===\n\n"
            f"问题：{question}\n\n"
            f"请基于参考资料和图片{img_instruction}给出准确、完整的回答。"
        )
