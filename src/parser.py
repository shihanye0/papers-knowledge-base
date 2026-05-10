"""
PDF 解析模块
支持 PDF 和 TXT 文件的解析
"""
import re
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None


@dataclass
class PaperInfo:
    """论文信息"""
    title: str
    authors: List[str]
    abstract: str
    content: str
    file_path: str
    file_name: str

    def to_dict(self) -> Dict:
        return {
            "title": self.title,
            "authors": ", ".join(self.authors),
            "abstract": self.abstract,
            "content": self.content[:500] + "..." if len(self.content) > 500 else self.content,
            "file_path": self.file_path,
            "file_name": self.file_name,
        }


class PaperParser:
    """论文解析器"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        if chunk_overlap >= chunk_size:
            chunk_overlap = chunk_size // 5  # 防止死循环
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def parse(self, file_path: str) -> PaperInfo:
        """解析论文文件"""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        suffix = path.suffix.lower()

        if suffix == ".pdf":
            return self._parse_pdf(file_path)
        elif suffix == ".txt":
            return self._parse_txt(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")

    def _parse_pdf(self, file_path: str) -> PaperInfo:
        """解析 PDF 文件"""
        path = Path(file_path)

        # 使用 PyMuPDF 提取文本
        if fitz:
            return self._parse_pdf_pymupdf(file_path, path)
        elif pdfplumber:
            return self._parse_pdf_pdfplumber(file_path, path)
        else:
            raise ImportError("需要安装 PyMuPDF 或 pdfplumber: pip install pymupdf pdfplumber")

    def _parse_pdf_pymupdf(self, file_path: str, path: Path) -> PaperInfo:
        """使用 PyMuPDF 解析 PDF"""
        doc = fitz.open(file_path)

        # 提取所有文本
        try:
            full_text = ""
            for page in doc:
                full_text += page.get_text()
        finally:
            doc.close()

        # 清理文本
        full_text = self._clean_text(full_text)

        # 提取标题 (通常是第一行或第一个大字号文本)
        title = self._extract_title(full_text, path)

        # 提取作者
        authors = self._extract_authors(full_text)

        # 提取摘要
        abstract = self._extract_abstract(full_text)

        # 清理内容
        content = self._clean_content(full_text, abstract)

        return PaperInfo(
            title=title,
            authors=authors,
            abstract=abstract,
            content=content,
            file_path=str(path.absolute()),
            file_name=path.stem,
        )

    def _parse_pdf_pdfplumber(self, file_path: str, path: Path) -> PaperInfo:
        """使用 pdfplumber 解析 PDF"""
        text_parts = []

        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)

        full_text = "\n".join(text_parts)
        full_text = self._clean_text(full_text)

        title = self._extract_title(full_text, path)
        authors = self._extract_authors(full_text)
        abstract = self._extract_abstract(full_text)
        content = self._clean_content(full_text, abstract)

        return PaperInfo(
            title=title,
            authors=authors,
            abstract=abstract,
            content=content,
            file_path=str(path.absolute()),
            file_name=path.stem,
        )

    def _parse_txt(self, file_path: str) -> PaperInfo:
        """解析 TXT 文件"""
        path = Path(file_path)

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        content = self._clean_text(content)

        # TXT 文件：文件名作为标题
        title = path.stem
        authors = []
        abstract = self._extract_abstract(content)
        content = self._clean_content(content, abstract)

        return PaperInfo(
            title=title,
            authors=authors,
            abstract=abstract,
            content=content,
            file_path=str(path.absolute()),
            file_name=path.stem,
        )

    def _clean_text(self, text: str) -> str:
        """清理文本"""
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符
        text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        return text.strip()

    def _extract_title(self, text: str, path: Path) -> str:
        """提取标题"""
        lines = text.split('.')

        # 尝试从文本中提取标题
        for i, line in enumerate(lines[:5]):
            line = line.strip()
            # 标题通常是短的、不包含数字的
            if 5 < len(line) < 200 and not re.search(r'\d{4}', line) and len(line.split()) < 30:
                if not any(kw in line.lower() for kw in ['abstract', 'introduction', 'we propose']):
                    return line

        # 回退：使用文件名
        return path.stem.replace('_', ' ').replace('-', ' ').title()

    def _extract_authors(self, text: str) -> List[str]:
        """提取作者"""
        # 尝试匹配常见作者格式
        patterns = [
            r'([A-Z][a-z]+ [A-Z][a-z]+)',  # "Wei Liu"
            r'([A-Z][a-z]+,\s*[A-Z][a-z]+)',  # "Liu, Wei"
        ]

        authors = []
        for pattern in patterns:
            matches = re.findall(pattern, text[:2000])
            authors.extend(matches)

        # 去重
        return list(set(authors))[:10]  # 最多10个作者

    def _extract_abstract(self, text: str) -> str:
        """提取摘要"""
        text_lower = text.lower()

        # 尝试找 Abstract 关键词
        abstract_markers = ['abstract', '摘要', 'summary']

        for marker in abstract_markers:
            if marker in text_lower:
                # 找到 Abstract 后面的内容
                idx = text_lower.find(marker)
                # 跳过关键词本身
                start = text.find(':', idx) + 1 if ':' in text[idx:idx+50] else idx + len(marker)
                if start <= idx:
                    start = idx + len(marker)

                # 提取到下一个章节或一定长度
                remaining = text[start:start+2000]

                # 找下一个章节标记
                section_markers = ['introduction', '1.', '2.', 'background', 'related work', '参考文献']
                end = len(remaining)
                for sm in section_markers:
                    if sm.lower() in remaining.lower():
                        idx2 = remaining.lower().find(sm.lower())
                        if idx2 < end:
                            end = idx2
                        break

                abstract = remaining[:end].strip()
                if len(abstract) > 50:
                    return abstract

        # 回退：使用前500字符
        return text[:500].strip()

    def _clean_content(self, text: str, abstract: str) -> str:
        """清理内容，移除摘要部分"""
        # 移除摘要部分，避免重复
        if abstract and abstract in text:
            content = text.replace(abstract, "", 1)
        else:
            content = text

        # 移除参考文献之前的部分
        ref_markers = ['references', 'reference', '参考文献', 'bibliography']
        for marker in ref_markers:
            if marker.lower() in content.lower():
                idx = content.lower().find(marker.lower())
                content = content[:idx]
                break

        return content.strip()

    def chunk_text(self, text: str) -> List[Tuple[str, int]]:
        """
        将文本分块
        返回: List[Tuple[文本块, 起始位置]]
        """
        if len(text) <= self.chunk_size:
            return [(text, 0)]

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]

            # 尝试在句号或换行处分割
            if end < len(text):
                split_chars = ['。', '.', '!', '?', '\n', ' ']
                split_pos = -1
                for char in split_chars:
                    pos = chunk.rfind(char)
                    if pos > self.chunk_size // 2:  # 在后半部分找到
                        split_pos = pos
                        break

                if split_pos > 0:
                    chunk = chunk[:split_pos + 1]
                    end = start + split_pos + 1

            chunks.append((chunk, start))
            start = end - self.chunk_overlap

        return chunks


def parse_paper(file_path: str, chunk_size: int = 500, chunk_overlap: int = 50) -> PaperInfo:
    """快捷函数：解析论文"""
    parser = PaperParser(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return parser.parse(file_path)


if __name__ == "__main__":
    # 测试
    import sys
    if len(sys.argv) > 1:
        paper = parse_paper(sys.argv[1])
        print(f"标题: {paper.title}")
        print(f"作者: {paper.authors}")
        print(f"摘要: {paper.abstract[:200]}...")
        print(f"内容长度: {len(paper.content)} 字符")
