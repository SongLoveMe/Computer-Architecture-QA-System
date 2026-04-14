# -*- coding: utf-8 -*-
"""多模态文档解析模块 - 支持PDF文字提取、图片提取和OCR识别"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import fitz  # PyMuPDF
from PIL import Image
import io

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


class DocumentParser:
    """多模态文档解析器，支持PDF文字+图片+OCR"""

    def __init__(self, use_ocr=True):
        self.use_ocr = use_ocr
        self._ocr_engine = None

    @property
    def ocr_engine(self):
        """延迟加载OCR引擎"""
        if self._ocr_engine is None and self.use_ocr:
            from rapidocr_onnxruntime import RapidOCR
            self._ocr_engine = RapidOCR()
        return self._ocr_engine

    def parse_pdf(self, pdf_path):
        """
        解析PDF文件，提取文字、图片和表格内容

        Args:
            pdf_path: PDF文件路径

        Returns:
            list[dict]: 解析出的文档块列表，每块包含:
                - text: 文本内容
                - metadata: 元数据（来源、页码、类型等）
        """
        doc = fitz.open(pdf_path)
        filename = os.path.basename(pdf_path)
        all_chunks = []

        for page_num in range(len(doc)):
            page = doc[page_num]

            # 1. 提取文字
            text = page.get_text("text").strip()
            if text:
                chunks = self._split_text(text)
                for i, chunk in enumerate(chunks):
                    all_chunks.append({
                        "text": chunk,
                        "metadata": {
                            "source": filename,
                            "page": page_num + 1,
                            "type": "text",
                            "chunk_index": i,
                        }
                    })

            # 2. 提取表格（PyMuPDF直接提取）
            tables = page.find_tables()
            if tables and tables.tables:
                for table in tables.tables:
                    table_text = self._format_table(table)
                    if table_text.strip():
                        all_chunks.append({
                            "text": table_text,
                            "metadata": {
                                "source": filename,
                                "page": page_num + 1,
                                "type": "table",
                                "chunk_index": 0,
                            }
                        })

            # 3. 提取图片并OCR
            images = page.get_images(full=True)
            for img_idx, img_info in enumerate(images):
                img_text = self._extract_image_text(doc, img_info)
                if img_text and img_text.strip():
                    all_chunks.append({
                        "text": f"[图片内容] {img_text}",
                        "metadata": {
                            "source": filename,
                            "page": page_num + 1,
                            "type": "image_ocr",
                            "chunk_index": img_idx,
                        }
                    })

        doc.close()
        return all_chunks

    def parse_image(self, image_path):
        """
        解析单个图片文件（OCR识别）

        Args:
            image_path: 图片文件路径

        Returns:
            dict: 包含OCR识别的文本和元数据
        """
        img_text = ""
        if self.use_ocr and self.ocr_engine:
            result, _ = self.ocr_engine(image_path)
            if result:
                img_text = "\n".join([line[1] for line in result])

        filename = os.path.basename(image_path)
        return {
            "text": f"[图片内容] {img_text}" if img_text else "[图片内容 - 无法识别文字]",
            "metadata": {
                "source": filename,
                "page": 0,
                "type": "image_ocr",
                "chunk_index": 0,
            }
        }

    def _extract_image_text(self, doc, img_info):
        """从PDF中提取图片并进行OCR"""
        if not self.use_ocr or not self.ocr_engine:
            return ""

        try:
            xref = img_info[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image.get("image")
            if not image_bytes:
                return ""

            # OCR识别
            image = Image.open(io.BytesIO(image_bytes))
            # 转为RGB（如果是RGBA或其他模式）
            if image.mode != "RGB":
                image = image.convert("RGB")

            # 保存到临时bytes
            buf = io.BytesIO()
            image.save(buf, format="PNG")

            result, _ = self.ocr_engine(buf.getvalue())
            if result:
                return "\n".join([line[1] for line in result])
        except Exception as e:
            print(f"OCR识别失败: {e}")

        return ""

    def _format_table(self, table):
        """将表格对象格式化为文本"""
        try:
            rows = table.extract()
            if not rows:
                return ""

            lines = []
            for row in rows:
                # 清理单元格内容
                cells = [str(cell).strip() if cell else "" for cell in row]
                lines.append(" | ".join(cells))
            return "\n".join(lines)
        except Exception:
            return ""

    def _split_text(self, text):
        """
        将长文本按固定长度切分（带重叠）

        Args:
            text: 待切分的文本

        Returns:
            list[str]: 切分后的文本块列表
        """
        if len(text) <= CHUNK_SIZE:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - CHUNK_OVERLAP

        return chunks
