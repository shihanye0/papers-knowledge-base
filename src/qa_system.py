"""
问答系统模块
使用 RAG (Retrieval Augmented Generation) 进行智能问答
支持文件系统元数据查询（论文数量、列表等）
"""
import os
import re
import time
from typing import List, Dict, Optional, Any
from pathlib import Path

from .config import get_config
from .vector_store import VectorStore
from .embedder import Embedder
from .logger import get_logger


class QASystem:
    """智能问答系统"""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        llm_provider: str = "openai",
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        """
        初始化问答系统

        Args:
            vector_store: 向量数据库实例
            llm_provider: LLM 提供商 ('openai', 'anthropic', 'xiaomi')
            max_retries: 最大重试次数
            retry_delay: 重试延迟（秒）
        """
        self.vector_store = vector_store or VectorStore()
        self.config = get_config()
        # 优先级: 参数 > 环境变量 > 配置文件 > 默认值
        self.llm_provider = (
            llm_provider
            or os.getenv("LLM_PROVIDER")
            or self.config.llm_config.get("provider", "xiaomi")
        )
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.logger = get_logger("qa_system")

        self._llm = None

    @property
    def llm(self):
        """延迟加载 LLM"""
        if self._llm is None:
            self._load_llm()
        return self._llm

    def _load_llm(self):
        """加载 LLM"""
        if self.llm_provider == "openai":
            self._load_openai()
        elif self.llm_provider == "anthropic":
            self._load_anthropic()
        elif self.llm_provider == "xiaomi":
            self._load_xiaomi()
        else:
            raise ValueError(f"不支持的 LLM 提供商: {self.llm_provider}")

    def _load_openai(self):
        """加载 OpenAI LLM"""
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            from langchain.chat_models import ChatOpenAI

        llm_config = self.config.llm_config
        api_key = os.getenv("OPENAI_API_KEY", "dummy")

        self._llm = ChatOpenAI(
            model=llm_config.get("model", "gpt-4o-mini"),
            temperature=llm_config.get("temperature", 0.7),
            max_tokens=llm_config.get("max_tokens", 2000),
            api_key=api_key,
            base_url=os.getenv("OPENAI_API_BASE", "http://localhost:8080/v1"),
        )

    def _load_anthropic(self):
        """加载 Anthropic LLM (Claude)"""
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            raise ImportError("需要安装 langchain-anthropic: pip install langchain-anthropic")

        llm_config = self.config.llm_config
        api_key = os.getenv("ANTHROPIC_API_KEY", "")

        self._llm = ChatAnthropic(
            model=llm_config.get("model", "claude-sonnet-4-20250514"),
            anthropic_api_key=api_key,
            temperature=llm_config.get("temperature", 0.7),
            max_tokens=llm_config.get("max_tokens", 2000),
        )

    def _load_xiaomi(self):
        """加载 Xiaomi Token Plan LLM"""
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            from langchain.chat_models import ChatOpenAI

        llm_config = self.config.llm_config

        self._llm = ChatOpenAI(
            model=llm_config.get("model", "mimo-v2.5-pro"),
            temperature=llm_config.get("temperature", 0.7),
            max_tokens=llm_config.get("max_tokens", 2000),
            api_key=os.getenv("XIAOMI_API_KEY", ""),
            base_url=os.getenv("XIAOMI_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1"),
        )

    def ask(
        self,
        question: str,
        top_k: int = 5,
        similarity_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        智能问答

        Args:
            question: 问题
            top_k: 检索的文档数量
            similarity_threshold: 相似度阈值

        Returns:
            包含答案和相关文档的字典
        """
        self.logger.info(f"处理问答: {question}")

        # 0. 检测是否为文件系统元数据问题
        meta_answer = self._try_meta_query(question)
        if meta_answer:
            return meta_answer

        # 使用配置中的阈值
        if similarity_threshold is None:
            similarity_threshold = self.config.similarity_threshold

        # 1. 检索相关文档
        search_results = self.vector_store.search(
            query=question,
            top_k=top_k,
        )

        # 过滤低相似度结果
        relevant_docs = [
            doc for doc in search_results
            if doc["similarity"] >= similarity_threshold
        ]

        if not relevant_docs:
            self.logger.warning("未找到相关文档")
            return {
                "question": question,
                "answer": "抱歉，知识库中没有找到与您问题相关的内容。请尝试添加更多相关论文或调整问题。",
                "sources": [],
                "retrieved_docs": [],
            }

        self.logger.info(f"检索到 {len(relevant_docs)} 个相关文档")

        # 2. 构建提示词
        prompt = self._build_prompt(question, relevant_docs)

        # 3. 调用 LLM 生成答案（带重试）
        answer = self._call_llm_with_retry(prompt)

        # 4. 提取来源
        sources = self._extract_sources(relevant_docs)
        self.logger.info(f"问答完成，引用 {len(sources)} 篇论文")

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "retrieved_docs": relevant_docs,
        }

    def _try_meta_query(self, question: str) -> Optional[Dict[str, Any]]:
        """
        尝试用文件系统直接回答元数据问题（论文数量、列表、目录等）
        返回 None 表示不是元数据问题，走正常 RAG 流程
        """
        q = question.lower()

        # 检测关键词
        meta_keywords = [
            "几个论文", "多少篇", "有多少", "论文数量", "共几", "总共有",
            "how many", "papers are there", "total papers", "paper count",
            "哪些论文", "什么论文", "论文列表", "list", "所有论文", "全部论文",
            "文件夹", "目录", "folder", "directory",
        ]

        is_meta = any(kw in q for kw in meta_keywords)
        if not is_meta:
            return None

        self.logger.info("检测到元数据问题，使用文件系统查询")

        # 扫描文件系统
        fs_info = self._scan_papers_directory()
        db_info = self._scan_vector_db()

        # 构建回答
        answer_parts = []
        answer_parts.append(f"## 文件系统中的论文")
        answer_parts.append(f"论文目录: `{fs_info['papers_dir']}`")
        answer_parts.append(f"PDF 文件总数: **{fs_info['total_files']}** 个")
        answer_parts.append(f"其中原始论文: {fs_info['original_count']} 篇")
        answer_parts.append(f"翻译版本: {fs_info['translated_count']} 篇\n")

        answer_parts.append(f"## 向量数据库中的论文")
        answer_parts.append(f"已导入数据库: **{db_info['total_papers']}** 篇")

        if fs_info['total_files'] != db_info['total_papers']:
            missing = fs_info['total_files'] - db_info['total_papers']
            answer_parts.append(f"\n⚠️ 有 {missing} 个文件未导入数据库，建议使用主菜单 [2] 批量添加。")

        answer_parts.append(f"\n### 文件列表")
        for i, f in enumerate(fs_info['files'], 1):
            tag = " [翻译版]" if f['is_translated'] else ""
            in_db = " ✓" if f['name'] in db_info['db_file_names'] else " ✗(未导入)"
            answer_parts.append(f"  {i}. {f['name']}{tag}{in_db}")

        answer = "\n".join(answer_parts)

        return {
            "question": question,
            "answer": answer,
            "sources": [],
            "retrieved_docs": [],
        }

    def _scan_papers_directory(self) -> Dict[str, Any]:
        """扫描论文目录，返回文件信息"""
        papers_dir = self.config.papers_dir
        files = []

        if papers_dir.exists():
            for pdf in sorted(papers_dir.glob("*.pdf")) + sorted(papers_dir.glob("*.PDF")):
                name = pdf.stem
                is_translated = any(kw in name.lower() for kw in ["翻译", "dual", "translated"])
                files.append({
                    "name": name,
                    "path": str(pdf),
                    "is_translated": is_translated,
                })

        original_count = sum(1 for f in files if not f['is_translated'])
        translated_count = sum(1 for f in files if f['is_translated'])

        return {
            "papers_dir": str(papers_dir),
            "total_files": len(files),
            "original_count": original_count,
            "translated_count": translated_count,
            "files": files,
        }

    def _scan_vector_db(self) -> Dict[str, Any]:
        """扫描向量数据库中的论文"""
        papers = self.vector_store.get_all_papers()
        db_file_names = set()
        for p in papers:
            name = p.get("file_name", "")
            if name:
                db_file_names.add(name)

        return {
            "total_papers": len(papers),
            "papers": papers,
            "db_file_names": db_file_names,
        }

    def _call_llm_with_retry(self, prompt: str) -> str:
        """带重试的 LLM 调用"""
        last_error = None

        for attempt in range(self.max_retries):
            try:
                response = self.llm.invoke(prompt)
                return response.content if hasattr(response, 'content') else str(response)
            except Exception as e:
                last_error = e
                self.logger.warning(f"LLM 调用失败 (尝试 {attempt + 1}/{self.max_retries}): {str(e)}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))  # 指数退避

        self.logger.error(f"LLM 调用最终失败: {str(last_error)}")
        return f"生成答案时出错，已重试 {self.max_retries} 次均失败: {str(last_error)}"

    def _build_prompt(self, question: str, docs: List[Dict]) -> str:
        """构建提示词"""
        # 按论文分组
        papers = {}
        for doc in docs:
            paper_id = doc.get("paper_id", "unknown")
            if paper_id not in papers:
                papers[paper_id] = {
                    "title": doc.get("title", "Unknown"),
                    "authors": doc.get("authors", []),
                    "chunks": [],
                }
            papers[paper_id]["chunks"].append(doc.get("text", ""))

        # 构建上下文
        context_parts = []
        for paper_id, paper in papers.items():
            title = paper["title"]
            authors = ", ".join(paper["authors"]) if paper["authors"] else "Unknown"
            chunks_text = "\n\n".join(paper["chunks"][:2])  # 每篇论文最多2个块

            context_parts.append(f"""【论文】{title}
【作者】{authors}
【相关内容】
{chunks_text}
""")

        context = "\n---\n".join(context_parts)

        prompt = f"""你是一个学术论文阅读助手。请根据以下论文内容回答问题。

【论文内容】
{context}

【问题】
{question}

【回答要求】
1. 基于提供的论文内容回答
2. 如果涉及具体论文，请引用论文标题
3. 回答要准确、简洁、有条理
4. 如果知识库中的内容无法回答问题，请明确说明

【回答】"""

        return prompt

    def _extract_sources(self, docs: List[Dict]) -> List[Dict]:
        """提取信息来源"""
        sources = []
        seen_papers = set()

        for doc in docs:
            paper_id = doc.get("paper_id")
            if paper_id and paper_id not in seen_papers:
                seen_papers.add(paper_id)
                sources.append({
                    "paper_id": paper_id,
                    "title": doc.get("title", "Unknown"),
                    "authors": doc.get("authors", []),
                    "similarity": doc.get("similarity", 0),
                })

        return sources

    def summarize_paper(self, paper_id: str) -> str:
        """总结指定论文"""
        # 获取论文所有块
        chunks = self.vector_store.search_by_paper(paper_id)

        if not chunks:
            return "未找到该论文的内容"

        # 拼接文本
        full_text = "\n\n".join([chunk["text"] for chunk in chunks])

        # 构建提示词
        prompt = f"""请总结以下论文的主要内容：

{full_text[:3000]}

【总结要求】
1. 简述论文的研究主题
2. 列出主要贡献或发现
3. 说明采用的方法
4. 指出可能的创新点

【总结】"""

        try:
            response = self.llm.invoke(prompt)
            return response.content if hasattr(response, 'content') else str(response)
        except Exception as e:
            return f"生成总结时出错: {str(e)}"


def create_qa_system(
    vector_store: Optional[VectorStore] = None,
    llm_provider: str = None,
) -> QASystem:
    """工厂函数：创建问答系统"""
    return QASystem(
        vector_store=vector_store,
        llm_provider=llm_provider,
    )


if __name__ == "__main__":
    # 测试
    qa = QASystem()
    result = qa.ask("什么是注意力机制？")
    print(f"问题: {result['question']}")
    print(f"答案: {result['answer']}")
    print(f"来源: {result['sources']}")