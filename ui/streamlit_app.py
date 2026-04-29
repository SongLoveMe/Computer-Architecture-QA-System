# -*- coding: utf-8 -*-
"""Streamlit交互界面 - 支持多知识库、会话管理、PDF上传等功能"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')

import uuid
import tempfile
import time
from datetime import datetime
from typing import Optional, List, Dict

import streamlit as st

from rag.pipeline import RAGPipeline
from rag.knowledge_base_manager import get_knowledge_base_manager, KnowledgeBaseManager
from rag.vector_store import VectorStore
from models.ollama_client import OllamaClient
from memory.session_memory import SessionMemory
from scripts.ingest_documents import process_uploaded_pdf
from scripts.migrate_kb import auto_migrate_if_needed
from scripts.ingestion_tracker import IngestionTracker
from config.settings import VLM_MODEL, LLM_MODEL, MEMORY_MODE, DEFAULT_KB_NAME


def init_session_state() -> None:
    """初始化Streamlit会话状态"""
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "use_rag" not in st.session_state:
        st.session_state.use_rag = True  # 保留但改为自动路由
    if "use_rerank" not in st.session_state:
        st.session_state.use_rerank = True
    if "current_kb" not in st.session_state:
        st.session_state.current_kb = DEFAULT_KB_NAME if DEFAULT_KB_NAME else ""
    if "sources" not in st.session_state:
        st.session_state.sources = []
    if "message_ids" not in st.session_state:
        st.session_state.message_ids = []
    if "import_start_time" not in st.session_state:
        st.session_state.import_start_time = None
    if "import_status" not in st.session_state:
        st.session_state.import_status = None
    if "import_progress" not in st.session_state:
        st.session_state.import_progress = 0
    if "memory_mode" not in st.session_state:
        st.session_state.memory_mode = MEMORY_MODE


@st.cache_resource
def init_components() -> tuple:
    """初始化所有组件"""
    auto_migrate_if_needed()
    memory = SessionMemory()
    ollama_client = OllamaClient(model=VLM_MODEL)
    kb_manager = get_knowledge_base_manager()

    def title_generator(session_id: str, messages: List[dict]) -> str:
        if not messages:
            return "新会话"
        first_user_msg = next((m for m in messages if m.get("role") == "user"), None)
        if first_user_msg:
            return first_user_msg.get("content", "新会话")[:20] + "..."
        return "新会话"

    memory.set_title_generator(title_generator)
    return memory, ollama_client, kb_manager


def get_pipeline(use_rerank: bool, kb_name: str, memory_mode: str = None) -> RAGPipeline:
    """获取或创建RAG Pipeline"""
    mode = memory_mode or st.session_state.memory_mode
    cache_key = f"pipeline_{kb_name}_{use_rerank}_{mode}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = RAGPipeline(
            use_rerank=use_rerank,
            knowledge_base=kb_name,
            memory_mode=mode
        )
    return st.session_state[cache_key]


def get_document_chunk_counts(kb_name: str) -> Dict[str, int]:
    """从向量库获取每个文档的块数"""
    from config.settings import KB_BASE_DIR
    chroma_dir = os.path.join(KB_BASE_DIR, kb_name, "chroma_db")
    if not os.path.exists(chroma_dir):
        return {}
    try:
        # 使用知识库名称作为 collection 名称（与实际入库时一致）
        vs = VectorStore(persist_directory=chroma_dir, collection_name=kb_name)
        results = vs.collection.get(include=["metadatas"])
        chunk_counts = {}
        for meta in results.get("metadatas", []):
            source = meta.get("source", "unknown")
            chunk_counts[source] = chunk_counts.get(source, 0) + 1
        return chunk_counts
    except Exception as e:
        print(f"获取块数失败: {e}")
        return {}


def main():
    """主函数"""
    st.set_page_config(
        page_title="智能问答系统",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # CSS样式
    st.markdown("""
    <style>
        /* 侧边栏移到右侧 */
        [data-testid="stSidebar"] { right: 0; left: auto; }
        [data-testid="stSidebar"] > div:first-child { right: 0; left: auto; }
        section[data-testid="stSidebarContent"] { right: 0; left: auto; }

        /* 聊天消息样式 */
        .stChatMessage { padding: 0.5rem 0; }
    </style>
    """, unsafe_allow_html=True)

    # 初始化
    init_session_state()
    memory, ollama_client, kb_manager = init_components()

    # 顶部标题栏
    st.title("📚 智能问答系统")
    mode_info = "双模型" if st.session_state.memory_mode == "dual" else ("单VLM" if st.session_state.memory_mode == "single_vlm" else "单LLM")
    st.caption(f"基于多模态VLM + 高级RAG | 模式: `{mode_info}` | 模型: `{VLM_MODEL}`")

    # 主布局：左侧聊天区，右侧控制区
    col_chat, col_sidebar = st.columns([3, 1])

    # ========== 左侧聊天区域 ==========
    with col_chat:
        # 聊天消息区域（固定高度，可滚动）- 使用更大的高度
        chat_container = st.container(height=600)

        with chat_container:
            # 显示聊天历史
            for idx, msg in enumerate(st.session_state.messages):
                render_message_with_actions(msg, idx, memory)

            # 显示来源信息
            if st.session_state.sources:
                with st.expander("📚 检索来源", expanded=False):
                    for i, source in enumerate(st.session_state.sources):
                        src_name = source.get("source", "未知文档")
                        # 智能截断：如果太长才显示省略号
                        if len(src_name) > 30:
                            src_display = src_name[:27] + "..."
                        else:
                            src_display = src_name
                        page = source.get("page", "?")
                        score = source.get("score", 0)
                        st.markdown(f"**{i+1}. {src_display}** | 第{page}页 | 相关度: {score:.2f}")

        # 输入区域（固定在底部）
        st.markdown("---")
        col_input, col_img = st.columns([6, 1])
        with col_img:
            uploaded_image = st.file_uploader(
                "📷", type=["png", "jpg", "jpeg"], label_visibility="collapsed", key="image_uploader"
            )
        with col_input:
            user_input = st.chat_input("输入你的问题...", key="main_chat_input")

        # 处理用户输入（实时显示）
        if user_input:
            handle_user_input_realtime(user_input, uploaded_image, memory, ollama_client, kb_manager, chat_container)

    # ========== 右侧控制面板 ==========
    with col_sidebar:
        # RAG设置
        with st.expander("⚙️ RAG设置", expanded=True):
            # 内存模式选择
            memory_mode = st.selectbox(
                "内存模式",
                options=["single_vlm", "dual", "single_llm"],
                index=["single_vlm", "dual", "single_llm"].index(st.session_state.memory_mode),
                format_func=lambda x: {"single_vlm": "单VLM（省内存）", "dual": "双模型（完整）", "single_llm": "单LLM（无图）"}[x],
                key="memory_mode_selector",
            )
            if memory_mode != st.session_state.memory_mode:
                st.session_state.memory_mode = memory_mode
                keys_to_remove = [k for k in st.session_state if k.startswith("pipeline_")]
                for k in keys_to_remove:
                    del st.session_state[k]
                st.rerun()

            # 智能路由说明
            st.info("🧠 已启用智能路由：系统自动判断是否需要知识库检索")

            use_rerank = st.toggle("启用Rerank重排", value=st.session_state.use_rerank)
            st.session_state.use_rerank = use_rerank

        # 知识库管理
        with st.expander("📚 知识库管理", expanded=True):
            render_knowledge_base_manager(kb_manager)

        # 会话管理
        with st.expander("💾 会话管理", expanded=True):
            render_session_manager(memory)


def render_knowledge_base_manager(kb_manager: KnowledgeBaseManager) -> None:
    """渲染知识库管理组件"""
    kbs = kb_manager.list_knowledge_bases()

    if not kbs:
        # 无知识库时显示引导提示
        st.warning("⚠️ 请先创建知识库")
        if st.button("➕ 新建知识库", key="new_kb_btn_empty", use_container_width=True):
            st.session_state.show_new_kb_dialog = True
    else:
        kb_names = [kb["name"] for kb in kbs]
        current_index = 0
        if st.session_state.current_kb in kb_names:
            current_index = kb_names.index(st.session_state.current_kb)
        else:
            # 如果当前知识库不存在，使用第一个可用的
            st.session_state.current_kb = kb_names[0]
            current_index = 0

        selected_kb = st.selectbox(
            "当前知识库",
            options=kb_names,
            index=current_index,
            format_func=lambda x: f"{x} ({next((kb['document_count'] for kb in kbs if kb['name']==x), 0)}个)",
            key="kb_selector",
        )

        if selected_kb != st.session_state.current_kb:
            st.session_state.current_kb = selected_kb
            keys_to_remove = [k for k in st.session_state if k.startswith("pipeline_")]
            for k in keys_to_remove:
                del st.session_state[k]
            st.rerun()

    current_kb = st.session_state.current_kb if st.session_state.current_kb else ""

    # 已导入文档
    with st.expander("📄 已导入文档", expanded=False):
        render_pdf_list(kb_manager, current_kb)

    # 上传PDF
    st.markdown("**上传PDF**")
    uploaded_file = st.file_uploader("选择文件", type="pdf", label_visibility="collapsed", key="pdf_uploader")
    if uploaded_file:
        if st.button("📥 导入", key="import_pdf_btn", use_container_width=True):
            import_pdf_file(uploaded_file, current_kb)

    if st.button("➕ 新建知识库", key="new_kb_btn", use_container_width=True):
        st.session_state.show_new_kb_dialog = True

    if st.session_state.get("show_new_kb_dialog"):
        with st.form("new_kb_form"):
            new_kb_name = st.text_input("知识库名称", placeholder="如: os")
            col1, col2 = st.columns(2)
            with col1:
                if st.form_submit_button("创建"):
                    if new_kb_name:
                        result = kb_manager.create_knowledge_base(new_kb_name)
                        if result["success"]:
                            st.success(f"已创建: {new_kb_name}")
                            st.session_state.show_new_kb_dialog = False
                            st.session_state.current_kb = new_kb_name
                            st.rerun()
                        else:
                            st.error(result["error"])
            with col2:
                if st.form_submit_button("取消"):
                    st.session_state.show_new_kb_dialog = False
                    st.rerun()


def render_pdf_list(kb_manager: KnowledgeBaseManager, kb_name: str) -> None:
    """渲染PDF列表"""
    tracker = IngestionTracker()
    documents = kb_manager.list_documents(kb_name)
    chunk_counts = get_document_chunk_counts(kb_name)

    if not documents:
        st.caption("暂无文档")
        return

    for doc in documents:
        filename = doc["filename"]
        display_name = filename[:15] + "..." if len(filename) > 15 else filename

        actual_chunks = chunk_counts.get(filename, 0)
        if actual_chunks == 0:
            info = tracker.get_file_info(filename)
            actual_chunks = info.get("chunk_count", 0) if info else 0

        col1, col2, col3 = st.columns([4, 2, 1])
        with col1:
            st.caption(f"📄 {display_name}")
        with col2:
            st.caption(f"{actual_chunks}块")
        with col3:
            if st.button("🗑️", key=f"del_{filename[:12]}", help="删除"):
                result = kb_manager.delete_document(kb_name, filename, kb_name)
                if result["success"]:
                    st.success("已删除")
                    st.rerun()
                else:
                    st.error(f"失败")


def import_pdf_file(uploaded_file, kb_name: str) -> None:
    """导入PDF文件"""
    st.session_state.import_start_time = time.time()
    progress_container = st.empty()

    with progress_container.container():
        st.markdown("**📥 导入进度**")
        st.progress(0)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    def progress_callback(info):
        elapsed = time.time() - st.session_state.import_start_time
        with progress_container.container():
            st.markdown("**📥 导入进度**")
            st.progress(info["progress"] / 100)
            st.caption(f"{info['progress']:.0f}% | {int(elapsed)}秒")

    try:
        result = process_uploaded_pdf(tmp_path, knowledge_base=kb_name, progress_callback=progress_callback)
        total_time = time.time() - st.session_state.import_start_time
        os.unlink(tmp_path)

        if result["success"]:
            progress_container.empty()
            st.success(f"✅ {result['chunks']}块，{int(total_time)}秒")
            st.rerun()
        else:
            progress_container.empty()
            st.error(f"❌ 失败")
    except Exception as e:
        progress_container.empty()
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        st.error(f"❌ 异常")


def render_session_manager(memory: SessionMemory) -> None:
    """渲染会话管理组件"""
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🆕 新建", key="new_btn", use_container_width=True):
            # 创建新会话
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.session_state.sources = []
            st.session_state.message_ids = []
            st.rerun()
    with col2:
        if st.session_state.messages:
            if st.button("🧹 清空", key="clear_btn", use_container_width=True):
                memory.clear_session(st.session_state.session_id)
                st.session_state.messages = []
                st.session_state.sources = []
                st.session_state.message_ids = []
                st.rerun()

    if st.session_state.messages:
        md_content = memory.export_session_as_markdown(st.session_state.session_id)
        st.download_button(
            label="📥 导出MD",
            data=md_content,
            file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
            key="export_btn",
            use_container_width=True,
        )

    # 历史会话
    with st.expander("📜 历史会话", expanded=False):
        sessions = memory.list_sessions()
        if sessions:
            for session in sessions[:8]:
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    title = session.get("title", "未命名")[:10]
                    st.caption(f"📄 {title}")
                with col2:
                    if st.button("📂", key=f"load_{session['session_id'][:8]}", help="加载"):
                        # 加载历史会话
                        st.session_state.session_id = session["session_id"]
                        st.session_state.messages = memory.get_history(session["session_id"], limit=100)
                        st.session_state.message_ids = memory.get_message_ids(session["session_id"])
                        st.session_state.sources = []
                        st.rerun()
                with col3:
                    if st.button("🗑️", key=f"del_ses_{session['session_id'][:8]}", help="删除"):
                        memory.delete_session(session["session_id"])
                        st.rerun()
        else:
            st.caption("暂无历史")


def render_message_with_actions(msg: dict, idx: int, memory: SessionMemory) -> None:
    """渲染消息"""
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        with st.popover("⋯"):
            if st.button("删除此条", key=f"del_msg_{idx}"):
                delete_single_message(idx, memory)
            if msg["role"] == "user":
                if st.button("删除后续", key=f"del_after_{idx}"):
                    delete_messages_from(idx, memory)


def delete_single_message(idx: int, memory: SessionMemory) -> None:
    if idx < len(st.session_state.messages):
        st.session_state.messages.pop(idx)
        if idx < len(st.session_state.message_ids):
            msg_id = st.session_state.message_ids[idx]
            memory.delete_message_by_id(msg_id)
            st.session_state.message_ids.pop(idx)
        st.rerun()


def delete_messages_from(from_idx: int, memory: SessionMemory) -> None:
    if from_idx < len(st.session_state.messages):
        memory.delete_messages_from_index(st.session_state.session_id, from_idx)
        st.session_state.messages = st.session_state.messages[:from_idx]
        st.session_state.message_ids = st.session_state.message_ids[:from_idx]
        st.session_state.sources = []
        st.rerun()


def handle_user_input_realtime(
    user_input: str,
    uploaded_image,
    memory: SessionMemory,
    ollama_client: OllamaClient,
    kb_manager: KnowledgeBaseManager,
    chat_container
) -> None:
    """处理用户输入并实时显示"""
    # 先添加用户消息到列表
    st.session_state.messages.append({"role": "user", "content": user_input})
    memory.save_message(st.session_state.session_id, "user", user_input)
    st.session_state.message_ids = memory.get_message_ids(st.session_state.session_id)

    # 在聊天容器中实时显示用户消息和加载状态
    with chat_container:
        # 显示用户消息
        with st.chat_message("user"):
            st.markdown(user_input)

        # 显示加载中的助手消息
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                kb_name = st.session_state.current_kb

                # 检查知识库是否存在
                if not kb_name:
                    # 无知识库时，直接使用模型回答
                    messages = [
                        {"role": "system", "content": "你是一个友好的AI助手。"},
                        {"role": "user", "content": user_input},
                    ]
                    answer = ollama_client.chat(messages)
                    st.session_state.sources = []
                    st.caption("💬 直接回答模式（未选择知识库）")
                else:
                    # 获取回答（自动路由已在pipeline中实现）
                    pipeline = get_pipeline(st.session_state.use_rerank, kb_name)

                    if uploaded_image:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                            tmp.write(uploaded_image.getvalue())
                            tmp_path = tmp.name
                        result = pipeline.query_with_image(question=user_input, image_path=tmp_path)
                        os.unlink(tmp_path)
                    else:
                        result = pipeline.query(user_input)

                    answer = result["answer"]
                    st.session_state.sources = result.get("sources", [])

                    # 显示路由模式
                    if result.get("metrics", {}).get("mode") == "direct":
                        st.caption("💬 直接回答模式")
                    else:
                        st.caption("📚 知识库检索模式")

                # 显示回答
                st.markdown(answer)

    # 保存助手回答到列表
    st.session_state.messages.append({"role": "assistant", "content": answer})
    memory.save_message(st.session_state.session_id, "assistant", answer)
    st.session_state.message_ids = memory.get_message_ids(st.session_state.session_id)


if __name__ == "__main__":
    main()