# -*- coding: utf-8 -*-
"""Gradio交互界面 - 支持文本对话、图片上传、RAG开关、记忆管理"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import uuid
import base64
import gradio as gr

from rag.pipeline import RAGPipeline
from rag.hybrid_retriever import HybridRetriever
from rag.reranker import Reranker
from rag.vector_store import VectorStore
from rag.bm25_retriever import BM25Retriever
from models.ollama_client import OllamaClient
from memory.session_memory import SessionMemory
from config.settings import VLM_MODEL, UI_PORT, RERANK_TOP_K


# 全局状态
pipeline_with_rerank = None
pipeline_without_rerank = None
memory = None
ollama_client = None
current_session_id = str(uuid.uuid4())


def init_components():
    """初始化所有组件"""
    global pipeline_with_rerank, pipeline_without_rerank, memory, ollama_client

    if pipeline_with_rerank is None:
        print("正在加载模型和知识库，请稍候...")
        pipeline_with_rerank = RAGPipeline(use_rerank=True)
        pipeline_without_rerank = RAGPipeline(use_rerank=False)
        memory = SessionMemory()
        ollama_client = OllamaClient(model=VLM_MODEL)
        print("加载完成！")


def chat_text(message, history, use_rag, use_rerank, session_id_state):
    """
    文本对话处理函数

    Args:
        message: 用户输入文本
        history: Gradio聊天历史
        use_rag: 是否使用RAG
        use_rerank: 是否使用Rerank
        session_id_state: 当前会话ID

    Returns:
        tuple: (空输入框, 更新后的历史, 更新后的会话ID, 来源信息)
    """
    global current_session_id

    if not message.strip():
        return "", history, session_id_state, ""

    session_id = session_id_state or current_session_id

    # 保存用户消息
    memory.save_message(session_id, "user", message)

    if use_rag:
        pipeline = pipeline_with_rerank if use_rerank else pipeline_without_rerank
        result = pipeline.query(message, top_k_rerank=RERANK_TOP_K)
        answer = result["answer"]
        sources = result["sources"]
    else:
        # 不使用RAG，直接调用LLM
        messages = [
            {"role": "system", "content": "你是一个计算机组成原理领域的专业助教。请准确、清晰地回答问题。"},
            {"role": "user", "content": message},
        ]
        answer = ollama_client.chat(messages)
        sources = []

    # 保存AI回复
    memory.save_message(session_id, "assistant", answer)

    # 更新聊天历史
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})

    # 格式化来源信息
    sources_text = _format_sources(sources)

    return "", history, session_id, sources_text


def chat_image(message, image, history, use_rag, use_rerank, session_id_state):
    """
    图文混合对话处理函数

    Args:
        message: 用户输入文本
        image: 上传的图片
        history: Gradio聊天历史
        use_rag: 是否使用RAG
        use_rerank: 是否使用Rerank
        session_id_state: 当前会话ID

    Returns:
        tuple: (空输入框, 更新后的历史, 更新后的会话ID, 来源信息)
    """
    global current_session_id

    if not message.strip() and image is None:
        return "", history, session_id_state, ""

    session_id = session_id_state or current_session_id

    # 图片处理
    image_b64 = None
    if image is not None:
        with open(image, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")

    # 保存用户消息
    display_msg = message if message.strip() else "[上传了图片]"
    memory.save_message(session_id, "user", display_msg, image_path=image)

    if use_rag:
        pipeline = pipeline_with_rerank if use_rerank else pipeline_without_rerank
        result = pipeline.query_with_image(
            question=message or "请描述这张图片",
            image_path=image if image else None,
            image_base64=image_b64,
            top_k_rerank=RERANK_TOP_K,
        )
        answer = result["answer"]
        sources = result["sources"]
    else:
        # 直接调用VLM
        answer = ollama_client.chat_with_image(
            text=message or "请描述这张图片",
            image_path=image,
        )
        sources = []

    # 保存AI回复
    memory.save_message(session_id, "assistant", answer)

    # 更新聊天历史
    history.append({"role": "user", "content": display_msg})
    history.append({"role": "assistant", "content": answer})

    sources_text = _format_sources(sources)

    return "", history, session_id, sources_text


def new_session():
    """创建新会话"""
    global current_session_id
    current_session_id = str(uuid.uuid4())
    return current_session_id, [], ""


def load_session_history(session_id):
    """加载指定会话的历史"""
    if not session_id or not memory:
        return [], ""

    messages = memory.get_history(session_id, limit=50)
    history = []
    sources_text = ""

    for msg in messages:
        history.append({
            "role": msg["role"],
            "content": msg["content"],
        })

    return history, sources_text


def _format_sources(sources):
    """格式化来源信息"""
    if not sources:
        return "未使用RAG检索"

    lines = ["**检索来源：**\n"]
    for i, s in enumerate(sources):
        lines.append(
            f"{i+1}. 📄 {s['source']} | 第{s['page']}页 | "
            f"类型: {s['type']} | 相关度: {s['score']:.4f}"
        )
    return "\n".join(lines)


def create_ui():
    """创建Gradio界面"""
    init_components()

    with gr.Blocks(
        title="计算机组成原理智能问答系统",
    ) as demo:

        # 隐藏状态
        session_id_state = gr.State(value=current_session_id)

        gr.Markdown(
            "# 🖥️ 计算机组成原理智能问答系统\n"
            "基于多模态VLM + 高级RAG（混合检索+重排序）的知识库问答系统\n"
            f"当前模型: `{VLM_MODEL}`"
        )

        with gr.Row():
            # 左侧：对话区域
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    height=500,
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="输入你的问题...（如：什么是流水线冒险？Cache有哪几种映射方式？）",
                        show_label=False,
                        scale=4,
                    )
                    submit_btn = gr.Button("发送", variant="primary", scale=1)

                with gr.Row():
                    img_input = gr.Image(
                        type="filepath",
                        sources=["upload", "clipboard"],
                        label="上传图片（可选）",
                        height=150,
                    )

                with gr.Row():
                    img_submit_btn = gr.Button("📷 图文对话", variant="secondary")

                # 来源信息展示
                sources_output = gr.Markdown(
                    value="",
                    label="检索来源",
                )

            # 右侧：控制面板
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ 控制面板")

                use_rag = gr.Checkbox(
                    value=True,
                    label="启用RAG知识库检索",
                )
                use_rerank = gr.Checkbox(
                    value=True,
                    label="启用Rerank重排序",
                )

                gr.Markdown("---")
                gr.Markdown("### 💾 会话管理")

                new_session_btn = gr.Button("🆕 新建会话", variant="secondary")

                session_list = gr.Dropdown(
                    label="历史会话",
                    choices=[],
                    interactive=True,
                )

                load_session_btn = gr.Button("📂 加载会话")

                gr.Markdown("---")
                gr.Markdown("### ℹ️ 系统信息")

                system_info = gr.Markdown(
                    value=f"- VLM模型: `{VLM_MODEL}`\n"
                          f"- 会话ID: `{current_session_id[:8]}...`\n"
                )

        # 事件绑定 - 文本对话
        submit_btn.click(
            fn=chat_text,
            inputs=[msg_input, chatbot, use_rag, use_rerank, session_id_state],
            outputs=[msg_input, chatbot, session_id_state, sources_output],
        )

        msg_input.submit(
            fn=chat_text,
            inputs=[msg_input, chatbot, use_rag, use_rerank, session_id_state],
            outputs=[msg_input, chatbot, session_id_state, sources_output],
        )

        # 事件绑定 - 图文对话
        img_submit_btn.click(
            fn=chat_image,
            inputs=[msg_input, img_input, chatbot, use_rag, use_rerank, session_id_state],
            outputs=[msg_input, chatbot, session_id_state, sources_output],
        )

        # 事件绑定 - 新建会话
        new_session_btn.click(
            fn=new_session,
            outputs=[session_id_state, chatbot, sources_output],
        )

        # 事件绑定 - 加载历史会话
        def refresh_sessions():
            sessions = memory.list_sessions()
            choices = [
                (f"{s['session_id'][:8]}... ({s['msg_count']}条消息, {s['last_time'][:16]})",
                 s["session_id"])
                for s in sessions
            ]
            return gr.Dropdown(choices=choices)

        def load_selected_session(session_id):
            """加载选中会话的历史到聊天界面"""
            if not session_id or not memory:
                return [], ""
            messages = memory.get_history(session_id, limit=50)
            history = []
            for msg in messages:
                history.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })
            return history, ""

        load_session_btn.click(
            fn=refresh_sessions,
            outputs=[session_list],
        )

        session_list.change(
            fn=load_selected_session,
            inputs=[session_list],
            outputs=[chatbot, sources_output],
        )

    return demo


def main():
    """启动Gradio界面"""
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=UI_PORT,
        share=False,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
