# -*- coding: utf-8 -*-
"""跨会话记忆模块 - 使用SQLite存储对话历史，实现跨会话长期记忆"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import sqlite3
from datetime import datetime
from typing import Optional, List, Callable

from config.settings import MEMORY_DB_PATH


class SessionMemory:
    """基于SQLite的跨会话记忆管理"""

    def __init__(self, db_path: str = MEMORY_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()
        self._title_generator: Optional[Callable] = None

    def set_title_generator(self, generator: Callable[[str, List[dict]], str]) -> None:
        """
        设置标题生成器函数

        Args:
            generator: 接受(session_id, messages)参数，返回标题字符串的函数
        """
        self._title_generator = generator

    def _init_db(self) -> None:
        """初始化数据库表"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 对话消息表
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

        # 会话元数据表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS session_metadata (
                session_id TEXT PRIMARY KEY,
                title TEXT,
                title_generated INTEGER DEFAULT 0,
                first_message TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # 索引
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_session_id ON conversations(session_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_timestamp ON conversations(timestamp)
        """)

        conn.commit()
        conn.close()

    def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        image_path: Optional[str] = None
    ) -> None:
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

        # 保存消息
        cursor.execute(
            "INSERT INTO conversations (session_id, role, content, image_path) VALUES (?, ?, ?, ?)",
            (session_id, role, content, image_path),
        )

        # 更新或创建会话元数据
        cursor.execute(
            "SELECT session_id FROM session_metadata WHERE session_id = ?",
            (session_id,),
        )
        exists = cursor.fetchone() is not None

        if not exists:
            # 新会话，创建元数据记录
            first_message = content if role == "user" else None
            cursor.execute(
                "INSERT INTO session_metadata (session_id, first_message) VALUES (?, ?)",
                (session_id, first_message),
            )
        else:
            # 更新时间
            cursor.execute(
                "UPDATE session_metadata SET updated_at = CURRENT_TIMESTAMP WHERE session_id = ?",
                (session_id,),
            )

        conn.commit()
        conn.close()

    def get_history(self, session_id: str, limit: int = 20) -> List[dict]:
        """
        获取指定会话的最近N条对话历史

        Args:
            session_id: 会话ID
            limit: 返回的最大消息数

        Returns:
            list[dict]: 消息列表（按时间正序）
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

        messages = []
        for role, content, timestamp in reversed(rows):
            messages.append({
                "role": role,
                "content": content,
                "timestamp": timestamp,
            })
        return messages

    def get_recent_context(self, session_id: str, limit: int = 6) -> List[dict]:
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

    def search_history(self, keyword: str, limit: int = 10) -> List[dict]:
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

    def list_sessions(self, generate_titles: bool = True) -> List[dict]:
        """
        列出所有会话及其元信息

        Args:
            generate_titles: 是否自动生成未生成标题的会话标题

        Returns:
            list[dict]: 会话列表
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 查询会话信息
        cursor.execute("""
            SELECT
                s.session_id,
                s.title,
                s.title_generated,
                s.first_message,
                s.created_at,
                s.updated_at,
                COUNT(c.id) as msg_count,
                MAX(c.timestamp) as last_time
            FROM session_metadata s
            LEFT JOIN conversations c ON s.session_id = c.session_id
            GROUP BY s.session_id
            ORDER BY s.updated_at DESC
        """)
        rows = cursor.fetchall()
        conn.close()

        sessions = []
        for row in rows:
            session_id, title, title_generated, first_message, created_at, updated_at, msg_count, last_time = row

            # 如果没有标题且需要生成
            if not title and first_message:
                title = self._generate_fallback_title(first_message, created_at)

            sessions.append({
                "session_id": session_id,
                "title": title or f"新会话",
                "title_generated": bool(title_generated),
                "first_message": first_message,
                "created_at": created_at,
                "updated_at": updated_at,
                "msg_count": msg_count or 0,
                "last_time": last_time,
            })

        return sessions

    def _generate_fallback_title(self, first_message: str, created_at: str) -> str:
        """生成后备标题（从首条消息截取）"""
        if first_message:
            # 截取前20个字符
            return first_message[:20] + ("..." if len(first_message) > 20 else "")
        return f"会话_{created_at[:10] if created_at else '未知'}"

    def generate_session_title(self, session_id: str) -> str:
        """
        使用LLM生成会话标题

        Args:
            session_id: 会话ID

        Returns:
            str: 生成的标题
        """
        if self._title_generator is None:
            # 没有设置生成器，使用后备方法
            messages = self.get_history(session_id, limit=6)
            if messages:
                first_user_msg = next((m for m in messages if m["role"] == "user"), None)
                if first_user_msg:
                    return self._generate_fallback_title(first_user_msg["content"], "")
            return "新会话"

        # 使用生成器生成标题
        messages = self.get_history(session_id, limit=6)
        title = self._title_generator(session_id, messages)

        # 更新数据库
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE session_metadata SET title = ?, title_generated = 1 WHERE session_id = ?",
            (title[:50], session_id),  # 限制标题长度
        )
        conn.commit()
        conn.close()

        return title[:50]

    def update_session_title(self, session_id: str, new_title: str) -> bool:
        """
        更新会话标题

        Args:
            session_id: 会话ID
            new_title: 新标题

        Returns:
            bool: 是否更新成功
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE session_metadata SET title = ?, title_generated = 1 WHERE session_id = ?",
            (new_title[:50], session_id),
        )
        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return success

    def delete_session(self, session_id: str) -> bool:
        """
        完全删除指定会话（包括元数据和对话记录）

        Args:
            session_id: 会话ID

        Returns:
            bool: 是否删除成功
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 删除对话记录
        cursor.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))

        # 删除会话元数据
        cursor.execute("DELETE FROM session_metadata WHERE session_id = ?", (session_id,))

        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return success

    def delete_last_exchange(self, session_id: str) -> int:
        """
        删除最后一轮对话（用户消息+AI回复）

        Args:
            session_id: 会话ID

        Returns:
            int: 删除的消息数量
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 获取最后两条消息的ID
        cursor.execute(
            "SELECT id FROM conversations WHERE session_id = ? ORDER BY id DESC LIMIT 2",
            (session_id,),
        )
        ids = [row[0] for row in cursor.fetchall()]

        if ids:
            placeholders = ",".join("?" * len(ids))
            cursor.execute(
                f"DELETE FROM conversations WHERE id IN ({placeholders})",
                ids,
            )
            deleted_count = cursor.rowcount
        else:
            deleted_count = 0

        conn.commit()
        conn.close()
        return deleted_count

    def delete_message_by_id(self, message_id: int) -> bool:
        """
        删除指定ID的单条消息

        Args:
            message_id: 消息ID

        Returns:
            bool: 是否删除成功
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM conversations WHERE id = ?", (message_id,))
        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return success

    def delete_messages_from_index(self, session_id: str, from_index: int) -> int:
        """
        删除从指定索引开始的所有消息（用于回退到某个问题）

        Args:
            session_id: 会话ID
            from_index: 起始索引（从0开始）

        Returns:
            int: 删除的消息数量
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 获取该会话所有消息的ID，按时间排序
        cursor.execute(
            "SELECT id FROM conversations WHERE session_id = ? ORDER BY timestamp ASC",
            (session_id,),
        )
        ids = [row[0] for row in cursor.fetchall()]

        if from_index >= len(ids):
            conn.close()
            return 0

        # 删除从from_index开始的所有消息
        ids_to_delete = ids[from_index:]
        placeholders = ",".join("?" * len(ids_to_delete))
        cursor.execute(
            f"DELETE FROM conversations WHERE id IN ({placeholders})",
            ids_to_delete,
        )
        deleted_count = cursor.rowcount

        conn.commit()
        conn.close()
        return deleted_count

    def get_message_ids(self, session_id: str) -> List[int]:
        """
        获取会话中所有消息的ID列表

        Args:
            session_id: 会话ID

        Returns:
            list[int]: 消息ID列表（按时间排序）
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id FROM conversations WHERE session_id = ? ORDER BY timestamp ASC",
            (session_id,),
        )
        ids = [row[0] for row in cursor.fetchall()]
        conn.close()
        return ids

    def clear_session(self, session_id: str) -> int:
        """
        清空指定会话的历史（保留元数据）

        Args:
            session_id: 会话ID

        Returns:
            int: 删除的消息数量
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
        deleted_count = cursor.rowcount
        conn.commit()
        conn.close()
        return deleted_count

    def get_message_count(self) -> int:
        """获取总消息数"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM conversations")
        count = cursor.fetchone()[0]
        conn.close()
        return count

    def get_session_count(self) -> int:
        """获取总会话数"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM session_metadata")
        count = cursor.fetchone()[0]
        conn.close()
        return count

    def export_session_as_markdown(self, session_id: str) -> str:
        """
        导出会话为Markdown格式

        Args:
            session_id: 会话ID

        Returns:
            str: Markdown格式的对话记录
        """
        # 获取会话信息
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT title, created_at FROM session_metadata WHERE session_id = ?",
            (session_id,),
        )
        meta = cursor.fetchone()
        conn.close()

        title = meta[0] if meta and meta[0] else "未命名会话"
        created_at = meta[1] if meta else ""

        # 获取消息
        messages = self.get_history(session_id, limit=1000)

        # 构建Markdown
        lines = [
            f"# {title}",
            "",
            f"> 导出时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"> 会话ID: {session_id[:8]}...",
            f"> 创建时间: {created_at or '未知'}",
            f"> 消息数量: {len(messages)}",
            "",
            "---",
            "",
        ]

        for msg in messages:
            role = "🧑 用户" if msg["role"] == "user" else "🤖 AI"
            lines.append(f"### {role}")
            lines.append("")
            lines.append(msg["content"])
            lines.append("")
            if msg.get("timestamp"):
                lines.append(f"<!-- 时间: {msg['timestamp']} -->")
                lines.append("")

        return "\n".join(lines)

    def get_session_info(self, session_id: str) -> Optional[dict]:
        """
        获取会话详细信息

        Args:
            session_id: 会话ID

        Returns:
            dict: 会话信息，如果不存在返回None
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT session_id, title, title_generated, first_message, created_at, updated_at "
            "FROM session_metadata WHERE session_id = ?",
            (session_id,),
        )
        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return {
            "session_id": row[0],
            "title": row[1],
            "title_generated": bool(row[2]),
            "first_message": row[3],
            "created_at": row[4],
            "updated_at": row[5],
        }
