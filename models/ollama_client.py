# -*- coding: utf-8 -*-
"""Ollama API客户端 - 支持文本对话和图文多模态对话"""
import json
import base64
import requests
from config.settings import OLLAMA_API_URL, VLM_MODEL, LLM_MODEL


class OllamaClient:
    """Ollama API客户端，封装chat和generate接口"""

    def __init__(self, base_url=OLLAMA_API_URL, model=VLM_MODEL):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def list_models(self):
        """获取已安装的模型列表"""
        resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
        resp.raise_for_status()
        return resp.json().get("models", [])

    def chat(self, messages, model=None, stream=False):
        """
        Chat接口 - 支持多轮对话和图片输入

        Args:
            messages: 消息列表，格式:
                [
                    {"role": "user", "content": "你好"},
                    {"role": "assistant", "content": "你好！"},
                    {"role": "user", "content": "描述这张图", "images": ["base64编码的图片"]}
                ]
            model: 模型名，默认使用初始化时的模型
            stream: 是否流式输出

        Returns:
            非流式: 返回完整回复文本
            流式: 返回生成器，每次yield一个文本片段
        """
        model = model or self.model
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }

        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=120,
            stream=stream,
        )
        resp.raise_for_status()

        if not stream:
            data = resp.json()
            return data.get("message", {}).get("content", "")

        # 流式输出
        def _stream():
            for line in resp.iter_lines():
                if line:
                    chunk = json.loads(line)
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield content
                    if chunk.get("done"):
                        break

        return _stream()

    def chat_with_image(self, text, image_path=None, image_base64=None,
                        history=None, model=None, stream=False):
        """
        图文混合对话

        Args:
            text: 用户文本输入
            image_path: 图片文件路径（与image_base64二选一）
            image_base64: 图片的base64编码（与image_path二选一）
            history: 历史对话消息列表
            model: 模型名
            stream: 是否流式输出

        Returns:
            模型回复文本或流式生成器
        """
        messages = list(history) if history else []

        user_msg = {"role": "user", "content": text}

        # 添加图片数据
        if image_path:
            with open(image_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            user_msg["images"] = [img_b64]
        elif image_base64:
            user_msg["images"] = [image_base64]

        messages.append(user_msg)
        return self.chat(messages, model=model, stream=stream)

    def generate(self, prompt, model=None, stream=False):
        """
        Generate接口 - 简单文本生成

        Args:
            prompt: 输入文本
            model: 模型名
            stream: 是否流式输出

        Returns:
            生成的文本
        """
        model = model or self.model
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
        }

        resp = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=120,
            stream=stream,
        )
        resp.raise_for_status()

        if not stream:
            data = resp.json()
            return data.get("response", "")

        def _stream():
            for line in resp.iter_lines():
                if line:
                    chunk = json.loads(line)
                    content = chunk.get("response", "")
                    if content:
                        yield content
                    if chunk.get("done"):
                        break

        return _stream()

    def is_model_available(self, model_name=None):
        """检查指定模型是否已安装"""
        model_name = model_name or self.model
        models = self.list_models()
        return any(m.get("name", "").startswith(model_name) for m in models)


def encode_image_to_base64(image_path):
    """将图片文件编码为base64字符串"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")
