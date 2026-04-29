# -*- coding: utf-8 -*-
"""知识库迁移脚本 - 将现有知识库迁移到新的多知识库结构"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import shutil
from typing import Optional
from config.settings import BASE_DIR

# 旧路径
OLD_KNOWLEDGE_BASE_DIR = os.path.join(BASE_DIR, "data", "knowledge_base")
OLD_CHROMA_DIR = os.path.join(BASE_DIR, "data", "chroma_db")
OLD_BM25_INDEX = os.path.join(BASE_DIR, "data", "bm25_index.pkl")
OLD_INGESTION_STATE = os.path.join(BASE_DIR, "data", "ingestion_state.json")

# 新路径
NEW_KB_BASE_DIR = os.path.join(BASE_DIR, "data", "knowledge_bases")
DEFAULT_KB_NAME = "computer_architecture"


def check_old_structure_exists() -> bool:
    """检查旧的知识库结构是否存在"""
    return os.path.exists(OLD_KNOWLEDGE_BASE_DIR) or os.path.exists(OLD_CHROMA_DIR)


def check_new_structure_exists() -> bool:
    """检查新的知识库结构是否已存在"""
    return os.path.exists(NEW_KB_BASE_DIR)


def migrate_existing_knowledge_base(
    kb_name: str = DEFAULT_KB_NAME, dry_run: bool = False
) -> dict:
    """
    检测并迁移现有知识库到新结构

    Args:
        kb_name: 新知识库的名称
        dry_run: 如果为True，只检查不执行迁移

    Returns:
        dict: 迁移结果信息
    """
    result = {
        "needs_migration": False,
        "migrated": False,
        "old_paths": {},
        "new_paths": {},
        "errors": [],
        "dry_run": dry_run,
    }

    # 检查旧目录是否存在
    old_exists = {
        "knowledge_base": os.path.exists(OLD_KNOWLEDGE_BASE_DIR),
        "chroma_db": os.path.exists(OLD_CHROMA_DIR),
        "bm25_index": os.path.exists(OLD_BM25_INDEX),
        "ingestion_state": os.path.exists(OLD_INGESTION_STATE),
    }
    result["old_paths"] = old_exists

    # 如果没有任何旧数据，不需要迁移
    if not any(old_exists.values()):
        result["needs_migration"] = False
        return result

    result["needs_migration"] = True

    # 新目录路径
    new_kb_dir = os.path.join(NEW_KB_BASE_DIR, kb_name)
    new_docs_dir = os.path.join(new_kb_dir, "documents")
    new_chroma_dir = os.path.join(new_kb_dir, "chroma_db")

    result["new_paths"] = {
        "kb_dir": new_kb_dir,
        "documents_dir": new_docs_dir,
        "chroma_dir": new_chroma_dir,
        "bm25_index": os.path.join(new_kb_dir, "bm25_index.pkl"),
    }

    # 如果是dry_run，只返回检查结果
    if dry_run:
        return result

    # 执行迁移
    try:
        # 创建新目录结构
        os.makedirs(new_kb_dir, exist_ok=True)
        os.makedirs(new_docs_dir, exist_ok=True)

        # 迁移PDF文档
        if old_exists["knowledge_base"]:
            print(f"正在迁移文档目录: {OLD_KNOWLEDGE_BASE_DIR} -> {new_docs_dir}")
            # 移动所有PDF文件
            for item in os.listdir(OLD_KNOWLEDGE_BASE_DIR):
                src = os.path.join(OLD_KNOWLEDGE_BASE_DIR, item)
                dst = os.path.join(new_docs_dir, item)
                if os.path.isfile(src):
                    shutil.move(src, dst)
                elif os.path.isdir(src):
                    shutil.move(src, dst)
            # 删除旧目录
            os.rmdir(OLD_KNOWLEDGE_BASE_DIR)

        # 迁移Chroma向量库
        if old_exists["chroma_db"]:
            print(f"正在迁移向量库: {OLD_CHROMA_DIR} -> {new_chroma_dir}")
            shutil.move(OLD_CHROMA_DIR, new_chroma_dir)

        # 迁移BM25索引
        if old_exists["bm25_index"]:
            new_bm25_path = os.path.join(new_kb_dir, "bm25_index.pkl")
            print(f"正在迁移BM25索引: {OLD_BM25_INDEX} -> {new_bm25_path}")
            shutil.move(OLD_BM25_INDEX, new_bm25_path)

        # 更新ingestion_state.json中的知识库信息
        if old_exists["ingestion_state"]:
            import json
            with open(OLD_INGESTION_STATE, "r", encoding="utf-8") as f:
                state = json.load(f)

            # 更新所有文件记录的知识库字段
            for filename in state.get("processed_files", {}):
                state["processed_files"][filename]["knowledge_base"] = kb_name

            # 保存到新位置
            new_state_path = os.path.join(NEW_KB_BASE_DIR, "ingestion_state.json")
            os.makedirs(NEW_KB_BASE_DIR, exist_ok=True)
            with open(new_state_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)

            # 删除旧文件
            os.remove(OLD_INGESTION_STATE)

        result["migrated"] = True
        print(f"✅ 迁移完成！新知识库位置: {new_kb_dir}")

    except Exception as e:
        result["errors"].append(str(e))
        result["migrated"] = False
        print(f"❌ 迁移失败: {e}")

    return result


def create_knowledge_base(kb_name: str) -> dict:
    """
    创建新的知识库目录结构

    Args:
        kb_name: 知识库名称

    Returns:
        dict: 创建结果
    """
    kb_dir = os.path.join(NEW_KB_BASE_DIR, kb_name)
    docs_dir = os.path.join(kb_dir, "documents")

    result = {
        "created": False,
        "path": kb_dir,
        "error": None,
    }

    try:
        os.makedirs(docs_dir, exist_ok=True)
        result["created"] = True
        print(f"✅ 创建知识库: {kb_name}")
    except Exception as e:
        result["error"] = str(e)
        print(f"❌ 创建失败: {e}")

    return result


def list_knowledge_bases() -> list:
    """列出所有知识库"""
    if not os.path.exists(NEW_KB_BASE_DIR):
        return []

    kbs = []
    for name in os.listdir(NEW_KB_BASE_DIR):
        kb_path = os.path.join(NEW_KB_BASE_DIR, name)
        if os.path.isdir(kb_path):
            docs_dir = os.path.join(kb_path, "documents")
            chroma_dir = os.path.join(kb_path, "chroma_db")
            bm25_path = os.path.join(kb_path, "bm25_index.pkl")

            # 统计文档数量
            doc_count = 0
            if os.path.exists(docs_dir):
                doc_count = len([f for f in os.listdir(docs_dir) if f.lower().endswith(".pdf")])

            kbs.append({
                "name": name,
                "path": kb_path,
                "documents_dir": docs_dir,
                "chroma_dir": chroma_dir if os.path.exists(chroma_dir) else None,
                "bm25_index": bm25_path if os.path.exists(bm25_path) else None,
                "document_count": doc_count,
                "has_vector_store": os.path.exists(chroma_dir),
                "has_bm25": os.path.exists(bm25_path),
            })

    return kbs


def auto_migrate_if_needed() -> bool:
    """
    自动检测并迁移（如果需要）

    Returns:
        bool: 是否执行了迁移
    """
    # 检查是否需要迁移
    result = migrate_existing_knowledge_base(dry_run=True)

    if not result["needs_migration"]:
        return False

    # 检查新结构是否已存在
    if check_new_structure_exists():
        # 新旧结构共存，提示用户
        print("⚠️ 检测到新旧知识库结构共存，请手动处理")
        return False

    # 执行迁移
    print("检测到旧版知识库结构，正在自动迁移...")
    result = migrate_existing_knowledge_base(dry_run=False)

    return result["migrated"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="知识库迁移工具")
    parser.add_argument("--check", action="store_true", help="检查是否需要迁移")
    parser.add_argument("--migrate", action="store_true", help="执行迁移")
    parser.add_argument("--list", action="store_true", help="列出所有知识库")
    parser.add_argument("--create", type=str, help="创建新知识库（指定名称）")
    parser.add_argument("--name", type=str, default=DEFAULT_KB_NAME, help="迁移时指定知识库名称")

    args = parser.parse_args()

    if args.check:
        result = migrate_existing_knowledge_base(dry_run=True)
        print("\n=== 迁移检查结果 ===")
        print(f"需要迁移: {result['needs_migration']}")
        print(f"旧路径存在: {result['old_paths']}")
        if result["new_paths"]:
            print(f"新路径: {result['new_paths']}")

    elif args.migrate:
        result = migrate_existing_knowledge_base(kb_name=args.name, dry_run=False)
        print("\n=== 迁移结果 ===")
        print(f"迁移成功: {result['migrated']}")
        if result["errors"]:
            print(f"错误: {result['errors']}")

    elif args.list:
        kbs = list_knowledge_bases()
        print("\n=== 知识库列表 ===")
        for kb in kbs:
            print(f"- {kb['name']}: {kb['document_count']}个文档, 向量库: {'✓' if kb['has_vector_store'] else '✗'}, BM25: {'✓' if kb['has_bm25'] else '✗'}")

    elif args.create:
        result = create_knowledge_base(args.create)
        print(f"创建结果: {result}")

    else:
        # 默认：自动迁移
        migrated = auto_migrate_if_needed()
        if migrated:
            print("自动迁移完成")
        else:
            print("无需迁移或迁移条件不满足")
