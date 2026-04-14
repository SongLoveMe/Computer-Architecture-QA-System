# -*- coding: utf-8 -*-
"""跨会话记忆模块 - 使用SQLite存储对话历史，实现跨会话长期记忆"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import sqlite3
import json
from datetime import datetime

from config.settings import MEMORY_DB_PATH


class SessionMemory:
    """基于SQLite的跨会话记忆管理"""

    def __init__(self, db_path=MEMORY_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        """初始化数据库表"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                image_path TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_session_id
            ON conversations(session_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_timestamp
            ON conversations(timestamp)
        """)

        conn.commit()
        conn.close()

    def save_message(self, session_id, role, content, image_path=None):
        """
        保存一条对话消息

        Args:
            session_id: 会话ID
            role: 角色 (user/assistant)
            content: 消息内容
            image_path: 图片路径（可选）
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO conversations (session_id, role, content, image_path) VALUES (?, ?, ?, ?)",
            (session_id, role, content, image_path),
        )
        conn.commit()
        conn.close()

    def get_history(self, session_id, limit=20):
        """
        获取指定会话的最近N条对话历史

        Args:
            session_id: 会话ID
            limit: 返回的最大消息数

        Returns:
            list[dict]: 消息列表
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT role, content, timestamp FROM conversations "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        )
        rows = cursor.fetchall()
        conn.close()

        # 按时间正序返回
        messages = []
        for role, content, timestamp in reversed(rows):
            messages.append({
                "role": role,
                "content": content,
                "timestamp": timestamp,
            })
        return messages

    def get_recent_context(self, session_id, limit=6):
        """
        获取最近的对话上下文（用于注入到RAG prompt中）

        Args:
            session_id: 会话ID
            limit: 返回的轮数（每轮=1问+1答）

        Returns:
            list[dict]: Ollama chat格式的消息列表
        """
        messages = self.get_history(session_id, limit=limit * 2)
        return [{"role": m["role"], "content": m["content"]} for m in messages]

    def search_history(self, keyword, limit=10):
        """
        按关键词搜索历史对话

        Args:
            keyword: 搜索关键词
            limit: 返回数量

        Returns:
            list[dict]: 匹配的消息列表
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT session_id, role, content, timestamp FROM conversations "
            "WHERE content LIKE ? ORDER BY timestamp DESC LIMIT ?",
            (f"%{keyword}%", limit),
        )
        rows = cursor.fetchall()
        conn.close()

        return [
            {
                "session_id": row[0],
                "role": row[1],
                "content": row[2],
                "timestamp": row[3],
            }
            for row in rows
        ]

    def list_sessions(self):
        """列出所有会话及其最后一条消息"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT session_id, MAX(timestamp) as last_time, COUNT(*) as msg_count "
            "FROM conversations GROUP BY session_id ORDER BY last_time DESC"
        )
        rows = cursor.fetchall()
        conn.close()

        return [
            {
                "session_id": row[0],
                "last_time": row[1],
                "msg_count": row[2],
            }
            for row in rows
        ]

    def clear_session(self, session_id):
        """清空指定会话的历史"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
        conn.commit()
        conn.close()

    def get_message_count(self):
        """获取总消息数"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM conversations")
        count = cursor.fetchone()[0]
        conn.close()
        return count
