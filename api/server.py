# -*- coding: utf-8 -*-
"""FastAPI服务层 - 封装RAG流水线为标准API"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag.pipeline import RAGPipeline
from memory.session_memory import SessionMemory
from models.ollama_client import OllamaClient
from config.settings import VLM_MODEL, API_PORT


# 全局实例（在lifespan中初始化）
pipeline_with_rerank = None
pipeline_without_rerank = None
memory = None
ollama_client = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理 - 启动时初始化资源"""
    global pipeline_with_rerank, pipeline_without_rerank, memory, ollama_client

    print("正在初始化RAG流水线...")
    pipeline_with_rerank = RAGPipeline(use_rerank=True)
    pipeline_without_rerank = RAGPipeline(use_rerank=False)
    memory = SessionMemory()
    ollama_client = OllamaClient(model=VLM_MODEL)

    print("服务初始化完成！")
    yield

    print("服务正在关闭...")


app = FastAPI(
    title="计算机组成原理智能问答系统",
    description="基于多模态VLM + RAG的计算机组成原理知识库问答API",
    version="1.0.0",
    lifespan=lifespan,
)

# 允许跨域（Gradio前端调用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# 请求/响应模型
class ChatRequest(BaseModel):
    question: str
    session_id: str = None
    use_rerank: bool = True

class ChatResponse(BaseModel):
    answer: str
    sources: list = []
    session_id: str = ""

class ImageChatRequest(BaseModel):
    question: str
    image_base64: str = None
    session_id: str = None
    use_rerank: bool = True

class ImageChatResponse(BaseModel):
    answer: str
    sources: list = []
    session_id: str = ""
    image_description: str = ""


@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {
        "status": "ok",
        "vlm_model": VLM_MODEL,
        "memory_count": memory.get_message_count() if memory else 0,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """文本对话接口 - 调用RAG流水线"""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    session_id = request.session_id or str(uuid.uuid4())

    # 保存用户消息
    memory.save_message(session_id, "user", request.question)

    # 选择是否使用Rerank
    pipeline = pipeline_with_rerank if request.use_rerank else pipeline_without_rerank

    # 执行RAG查询
    result = pipeline.query(request.question)

    # 保存AI回复
    memory.save_message(session_id, "assistant", result["answer"])

    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        session_id=session_id,
    )


@app.post("/chat/image", response_model=ImageChatResponse)
async def chat_with_image(request: ImageChatRequest):
    """图文混合对话接口 - 支持图片+文字输入"""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    session_id = request.session_id or str(uuid.uuid4())

    # 保存用户消息
    memory.save_message(session_id, "user", request.question)

    # 选择pipeline
    pipeline = pipeline_with_rerank if request.use_rerank else pipeline_without_rerank

    # 执行图文RAG查询
    result = pipeline.query_with_image(
        question=request.question,
        image_base64=request.image_base64,
    )

    # 保存AI回复
    memory.save_message(session_id, "assistant", result["answer"])

    return ImageChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        session_id=session_id,
        image_description=result.get("image_description", ""),
    )


@app.get("/sessions")
async def list_sessions():
    """列出所有会话"""
    if not memory:
        return []
    return memory.list_sessions()


@app.get("/sessions/{session_id}/history")
async def get_session_history(session_id: str, limit: int = 50):
    """获取指定会话的对话历史"""
    if not memory:
        return []
    return memory.get_history(session_id, limit=limit)


@app.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """清空指定会话的历史"""
    memory.clear_session(session_id)
    return {"status": "ok", "message": f"会话 {session_id} 已清空"}


def start_server():
    """启动FastAPI服务"""
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=API_PORT)


if __name__ == "__main__":
    start_server()
