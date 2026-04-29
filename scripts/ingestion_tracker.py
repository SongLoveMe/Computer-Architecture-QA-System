# -*- coding: utf-8 -*-
"""文档处理状态跟踪 - 记录已处理文件的哈希和状态"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import json
import hashlib
from datetime import datetime
from typing import Optional

from config.settings import BASE_DIR

INGESTION_STATE_FILE = os.path.join(BASE_DIR, "data", "ingestion_state.json")


class IngestionTracker:
    """跟踪已处理的文档文件"""

    def __init__(self, state_file: str = INGESTION_STATE_FILE):
        self.state_file = state_file
        self.state = self._load_state()

    def _load_state(self) -> dict:
        """加载处理状态"""
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return {"processed_files": {}, "last_run": None}
        return {"processed_files": {}, "last_run": None}

    def _save_state(self) -> None:
        """保存处理状态"""
        os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
        with open(self.state_file, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)

    def compute_file_hash(self, file_path: str) -> str:
        """计算文件MD5哈希（用于检测文件变化）"""
        hasher = hashlib.md5()
        with open(file_path, "rb") as f:
            # 分块读取以处理大文件
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def get_file_mtime(self, file_path: str) -> float:
        """获取文件修改时间"""
        return os.path.getmtime(file_path)

    def is_file_processed(self, file_path: str) -> bool:
        """检查文件是否已处理且未变化"""
        filename = os.path.basename(file_path)
        if filename not in self.state["processed_files"]:
            return False

        record = self.state["processed_files"][filename]

        # 快速检查：修改时间是否变化
        try:
            current_mtime = self.get_file_mtime(file_path)
            if abs(current_mtime - record.get("mtime", 0)) > 1:  # 1秒容差
                return False

            # 精确检查：哈希是否一致
            current_hash = self.compute_file_hash(file_path)
            return record.get("hash") == current_hash
        except (IOError, OSError):
            return False

    def mark_file_processed(
        self, file_path: str, chunk_count: int, knowledge_base: str = "computer_architecture"
    ) -> None:
        """标记文件已处理"""
        filename = os.path.basename(file_path)
        self.state["processed_files"][filename] = {
            "hash": self.compute_file_hash(file_path),
            "mtime": self.get_file_mtime(file_path),
            "chunk_count": chunk_count,
            "processed_at": datetime.now().isoformat(),
            "knowledge_base": knowledge_base,
            "file_size": os.path.getsize(file_path),
        }
        self.state["last_run"] = datetime.now().isoformat()
        self._save_state()

    def get_processed_files(self, knowledge_base: Optional[str] = None) -> list[str]:
        """获取已处理文件列表"""
        if knowledge_base:
            return [
                filename
                for filename, info in self.state["processed_files"].items()
                if info.get("knowledge_base") == knowledge_base
            ]
        return list(self.state["processed_files"].keys())

    def remove_file_record(self, filename: str) -> bool:
        """移除文件记录（当文件被删除时）"""
        if filename in self.state["processed_files"]:
            del self.state["processed_files"][filename]
            self._save_state()
            return True
        return False

    def get_file_info(self, filename: str) -> Optional[dict]:
        """获取指定文件的处理信息"""
        return self.state["processed_files"].get(filename)

    def get_stats(self) -> dict:
        """获取处理统计信息"""
        files = self.state["processed_files"]
        total_chunks = sum(info.get("chunk_count", 0) for info in files.values())
        total_size = sum(info.get("file_size", 0) for info in files.values())

        return {
            "total_files": len(files),
            "total_chunks": total_chunks,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "last_run": self.state.get("last_run"),
        }

    def clear_all(self) -> None:
        """清空所有记录"""
        self.state = {"processed_files": {}, "last_run": None}
        self._save_state()

    def clear_knowledge_base(self, knowledge_base: str) -> int:
        """清空指定知识库的记录，返回删除的文件数"""
        to_remove = [
            filename
            for filename, info in self.state["processed_files"].items()
            if info.get("knowledge_base") == knowledge_base
        ]
        for filename in to_remove:
            del self.state["processed_files"][filename]
        self._save_state()
        return len(to_remove)
