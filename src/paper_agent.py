"""
论文知识库 Agent 主模块
整合 PDF 解析、向量存储、问答系统和笔记管理
"""
import os
import sys
from pathlib import Path
from typing import List, Dict, Optional, Any
from dotenv import load_dotenv

# 从 Hermes .env 加载环境变量
# Hermes 目录可能在多个位置，依次尝试
possible_paths = [
    Path("E:/Hermes/.env"),           # E盘根目录
    Path("/mnt/e/Hermes/.env"),       # WSL 兼容
    Path.home() / "Hermes" / ".env",  # 用户目录下的 Hermes
]

hermes_env = None
for p in possible_paths:
    if p.exists():
        hermes_env = p
        break

if hermes_env:
    load_dotenv(hermes_env)
else:
    load_dotenv()

from .config import get_config, Config
from .parser import PaperParser, PaperInfo
from .embedder import Embedder, create_embedder
from .vector_store import VectorStore, create_vector_store
from .qa_system import QASystem, create_qa_system
from .notes import NoteManager, create_note_manager
from .logger import setup_logging, get_logger


class PaperAgent:
    """论文知识库 Agent"""

    def __init__(self, config: Optional[Config] = None):
        """
        初始化 Paper Agent

        Args:
            config: 配置对象，默认使用全局配置
        """
        self.config = config or get_config()

        # 初始化日志
        log_level = os.getenv("LOG_LEVEL", "INFO")
        log_file = os.getenv("LOG_FILE", None)
        self.logger = setup_logging(level=log_level, log_file=log_file)
        self.logger.info("Paper Agent 初始化中...")

        # 初始化各模块
        self._embedder: Optional[Embedder] = None
        self._vector_store: Optional[VectorStore] = None
        self._qa_system: Optional[QASystem] = None
        self._note_manager: Optional[NoteManager] = None
        self._parser: Optional[PaperParser] = None

    @property
    def embedder(self) -> Embedder:
        """获取 Embedder"""
        if self._embedder is None:
            self._embedder = create_embedder()
        return self._embedder

    @property
    def vector_store(self) -> VectorStore:
        """获取向量存储"""
        if self._vector_store is None:
            self._vector_store = create_vector_store(self.embedder)
        return self._vector_store

    @property
    def qa_system(self) -> QASystem:
        """获取问答系统"""
        if self._qa_system is None:
            self._qa_system = create_qa_system(self.vector_store)
        return self._qa_system

    @property
    def note_manager(self) -> NoteManager:
        """获取笔记管理器"""
        if self._note_manager is None:
            self._note_manager = create_note_manager()
        return self._note_manager

    @property
    def parser(self) -> PaperParser:
        """获取解析器"""
        if self._parser is None:
            self._parser = PaperParser(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
            )
        return self._parser

    def add_paper(
        self,
        file_path: str,
        research_field: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        添加论文到知识库

        Args:
            file_path: PDF 文件路径
            research_field: 研究方向标签 (可选)

        Returns:
            添加结果
        """
        self.logger.info(f"正在添加论文: {file_path}")
        try:
            # 解析论文
            paper = self.parser.parse(file_path)
            self.logger.debug(f"论文解析完成: {paper.title}")

            # 添加元数据
            metadata = {}
            if research_field:
                metadata["research_field"] = research_field

            # 添加到向量数据库
            paper_id = self.vector_store.add_paper(paper, metadata)
            self.logger.info(f"论文添加成功: {paper.title} (ID: {paper_id})")

            return {
                "success": True,
                "paper_id": paper_id,
                "title": paper.title,
                "authors": paper.authors,
                "message": f"成功添加论文: {paper.title}",
            }

        except FileNotFoundError as e:
            self.logger.error(f"文件不存在: {file_path}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            self.logger.error(f"处理论文失败: {str(e)}")
            return {"success": False, "error": f"处理失败: {str(e)}"}

    def add_papers_from_folder(self, folder_path: str) -> Dict[str, Any]:
        """
        从文件夹批量添加论文

        Args:
            folder_path: 文件夹路径

        Returns:
            添加结果统计
        """
        self.logger.info(f"开始批量添加论文: {folder_path}")
        folder = Path(folder_path)
        if not folder.exists():
            self.logger.error(f"文件夹不存在: {folder_path}")
            return {"success": False, "error": f"文件夹不存在: {folder_path}"}

        # 获取所有 PDF 文件
        pdf_files = list(folder.glob("**/*.pdf")) + list(folder.glob("**/*.PDF"))

        if not pdf_files:
            return {
                "success": True,
                "added": 0,
                "skipped": 0,
                "failed": 0,
                "results": [],
                "message": "未找到 PDF 文件",
            }

        results = []
        added = 0
        skipped = 0
        failed = 0

        # 添加进度条
        try:
            from tqdm import tqdm
            iterator = tqdm(pdf_files, desc="处理论文")
        except ImportError:
            iterator = pdf_files

        for pdf_file in iterator:
            # 检查是否已存在
            if self.vector_store.exists(str(pdf_file)):
                skipped += 1
                results.append({
                    "file": str(pdf_file),
                    "status": "skipped",
                    "reason": "已存在",
                })
                continue

            # 添加论文
            result = self.add_paper(str(pdf_file))
            if result["success"]:
                added += 1
                results.append({
                    "file": str(pdf_file),
                    "status": "added",
                    "title": result["title"],
                })
            else:
                failed += 1
                results.append({
                    "file": str(pdf_file),
                    "status": "failed",
                    "error": result.get("error"),
                })

        self.logger.info(f"批量添加完成: 新增 {added}, 跳过 {skipped}, 失败 {failed}")

        return {
            "success": True,
            "total": len(pdf_files),
            "added": added,
            "skipped": skipped,
            "failed": failed,
            "results": results,
        }

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        搜索相关论文

        Args:
            query: 搜索查询
            top_k: 返回数量

        Returns:
            搜索结果列表
        """
        self.logger.debug(f"搜索论文: {query}")
        return self.vector_store.search(query, top_k=top_k)

    def ask(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """
        智能问答

        Args:
            question: 问题
            top_k: 检索的文档数量

        Returns:
            问答结果
        """
        self.logger.info(f"智能问答: {question}")
        return self.qa_system.ask(question, top_k=top_k)

    def summarize_paper(self, paper_id: str) -> str:
        """
        总结指定论文

        Args:
            paper_id: 论文 ID

        Returns:
            论文总结
        """
        return self.qa_system.summarize_paper(paper_id)

    def add_note(
        self,
        file_path: str,
        note_content: str,
        note_type: str = "收获",
    ) -> Dict[str, Any]:
        """
        为论文添加笔记

        Args:
            file_path: PDF 文件路径
            note_content: 笔记内容
            note_type: 笔记类型

        Returns:
            添加结果
        """
        try:
            # 路径兼容
            file_path = self._resolve_file_path(file_path)

            # 解析论文
            paper = self.parser.parse(file_path)

            # 添加笔记
            note_file = self.note_manager.add_note(paper, note_content, note_type)

            return {
                "success": True,
                "note_file": note_file,
                "message": "笔记添加成功",
            }

        except FileNotFoundError as e:
            return {"success": False, "error": str(e)}
        except Exception as e:
            return {"success": False, "error": f"处理失败: {str(e)}"}

    def _resolve_file_path(self, file_path: str) -> str:
        """解析文件路径，支持跨环境路径兼容"""
        if Path(file_path).exists():
            return file_path

        # 尝试按文件名在 papers 目录中查找
        file_name = Path(file_path).stem
        alt_path = self.config.papers_dir / f"{file_name}.pdf"
        if alt_path.exists():
            return str(alt_path)

        return file_path

    def get_note(self, file_path: str) -> Optional[str]:
        """
        获取论文笔记

        Args:
            file_path: PDF 文件路径

        Returns:
            笔记内容
        """
        try:
            file_path = self._resolve_file_path(file_path)
            paper = self.parser.parse(file_path)
            return self.note_manager.get_note(paper)
        except Exception as e:
            self.logger.warning(f"获取笔记失败: {e}")
            return None

    def get_all_papers(self) -> List[Dict]:
        """获取所有论文"""
        return self.vector_store.get_all_papers()

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        vector_stats = self.vector_store.get_stats()
        notes_stats = self.note_manager.get_stats()

        return {
            "papers": {
                "total": vector_stats.get("total_papers", 0),
                "total_chunks": vector_stats.get("total_chunks", 0),
            },
            "notes": {
                "total": notes_stats.get("total_notes", 0),
                "recent": notes_stats.get("recent_notes", []),
            },
            "storage": {
                "papers_dir": str(self.config.papers_dir),
                "vector_db_dir": str(self.config.vector_db_dir),
                "notes_dir": str(self.config.notes_dir),
            },
        }

    def delete_paper(self, paper_id: str):
        """删除论文"""
        try:
            self.vector_store.delete_paper(paper_id)
        except Exception as e:
            self.logger.error(f"删除向量数据失败: {e}")
        try:
            self.note_manager.delete_note(paper_id)
        except Exception as e:
            self.logger.error(f"删除笔记失败: {e}")

    def get_paper_by_path(self, file_path: str) -> Optional[Dict]:
        """根据路径获取论文信息"""
        papers = self.get_all_papers()
        for paper in papers:
            if paper.get("file_path") == file_path:
                return paper
        return None


def create_agent(config: Optional[Config] = None) -> PaperAgent:
    """工厂函数：创建 Paper Agent"""
    return PaperAgent(config)


if __name__ == "__main__":
    # 简单测试
    agent = PaperAgent()
    print("Paper Agent 初始化成功")
    print(f"配置: {agent.config}")