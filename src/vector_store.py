"""
向量数据库模块
使用 ChromaDB 存储和检索文档向量
"""
from pathlib import Path
from typing import List, Dict, Optional, Any
import json
import uuid

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    chromadb = None
    Settings = None

from .config import get_config
from .embedder import Embedder, create_embedder
from .parser import PaperInfo


class VectorStore:
    """向量数据库管理器"""

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: str = "papers",
        embedder: Optional[Embedder] = None,
    ):
        """
        初始化向量数据库

        Args:
            persist_directory: 持久化目录，默认使用 config 中的设置
            collection_name: 集合名称
            embedder: Embedder 实例，默认创建新的
        """
        if chromadb is None:
            raise ImportError("需要安装 chromadb: pip install chromadb")

        config = get_config()

        self.persist_directory = persist_directory or str(config.vector_db_dir)
        self.collection_name = collection_name
        self.embedder = embedder or create_embedder()

        # 确保目录存在
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        # 初始化 ChromaDB
        self._client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

        # 获取或创建集合
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
        )

        # 内存存储：论文元数据
        self._metadata: Dict[str, Dict] = {}

    def add_paper(
        self,
        paper: PaperInfo,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        添加论文到向量数据库

        Args:
            paper: 论文信息
            metadata: 额外元数据

        Returns:
            论文 ID
        """
        # 生成唯一 ID (基于文件名，跨平台兼容)
        paper_id = self._get_stable_paper_id(paper.file_path)

        # 如果已存在，先删除
        existing = self._collection.get(where={"paper_id": paper_id})
        if len(existing["ids"]) > 0:
            self.delete_paper(paper_id)

        # 合并元数据
        meta = {
            "paper_id": paper_id,
            "title": paper.title,
            "authors": json.dumps(paper.authors),
            "file_path": paper.file_path,
            "file_name": paper.file_name,
        }

        if metadata:
            meta.update(metadata)

        # 分块文本
        chunks = self._chunk_paper(paper)

        # 生成向量并添加
        texts = [chunk["text"] for chunk in chunks]
        ids = [f"{paper_id}_{i}" for i in range(len(chunks))]

        # 添加元数据
        metadatas = []
        for i, chunk in enumerate(chunks):
            chunk_meta = {
                **meta,
                "chunk_index": i,
                "chunk_text": chunk["text"][:500],  # 保存500字符用于预览
            }
            metadatas.append(chunk_meta)

        # 添加到集合
        self._collection.add(
            embeddings=self.embedder.encode(texts).tolist(),
            documents=texts,
            ids=ids,
            metadatas=metadatas,
        )

        # 保存完整元数据
        self._metadata[paper_id] = {
            **meta,
            "chunks": chunks,
        }

        return paper_id

    def _chunk_paper(self, paper: PaperInfo) -> List[Dict]:
        """将论文分块"""
        from .parser import PaperParser

        config = get_config()
        parser = PaperParser(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        chunks = parser.chunk_text(paper.content)

        result = []
        for i, (text, start) in enumerate(chunks):
            result.append({
                "text": text,
                "start": start,
                "end": start + len(text),
                "index": i,
            })

        return result

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        搜索相关文档

        Args:
            query: 查询文本
            top_k: 返回数量
            filter_metadata: 元数据过滤条件

        Returns:
            搜索结果列表
        """
        # 生成查询向量 (shape: (1, embedding_dim))
        query_embedding = self.embedder.encode(query)

        # 执行搜索 - query_embeddings 期望 List[List[float]]
        # embedder.encode() 返回 np.ndarray，shape (1, embedding_dim)
        # ChromaDB 会自动处理 numpy 数组
        results = self._collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k,
            where=filter_metadata,
            include=["documents", "metadatas", "distances"],
        )

        # 格式化结果
        formatted_results = []
        if results["ids"] and len(results["ids"]) > 0:
            for i in range(len(results["ids"][0])):
                doc_id = results["ids"][0][i]
                distance = results["distances"][0][i]
                metadata = results["metadatas"][0][i]
                document = results["documents"][0][i]

                # 计算相似度 (cosine distance -> similarity)
                similarity = 1 - distance

                formatted_results.append({
                    "id": doc_id,
                    "paper_id": metadata.get("paper_id"),
                    "title": metadata.get("title"),
                    "authors": self._safe_json_load(metadata.get("authors", "[]")),
                    "file_path": metadata.get("file_path"),
                    "chunk_index": metadata.get("chunk_index"),
                    "text": document,
                    "similarity": similarity,
                    "score": distance,
                })

        return formatted_results

    def search_by_paper(self, paper_id: str) -> List[Dict]:
        """获取指定论文的所有块"""
        results = self._collection.get(
            where={"paper_id": paper_id},
            include=["documents", "metadatas"],
        )

        formatted_results = []
        if results["ids"]:
            for i in range(len(results["ids"])):
                formatted_results.append({
                    "id": results["ids"][i],
                    "text": results["documents"][i],
                    "metadata": results["metadatas"][i],
                })

        return formatted_results

    def delete_paper(self, paper_id: str):
        """删除论文"""
        # 获取所有相关块
        results = self._collection.get(where={"paper_id": paper_id})

        if results["ids"]:
            self._collection.delete(ids=results["ids"])

        # 删除元数据
        if paper_id in self._metadata:
            del self._metadata[paper_id]

    def get_all_papers(self) -> List[Dict]:
        """获取所有论文列表"""
        # 获取所有唯一的 paper_id
        all_metadata = self._collection.get(include=["metadatas"])

        papers = {}
        if all_metadata["metadatas"]:
            for meta in all_metadata["metadatas"]:
                paper_id = meta.get("paper_id")
                if paper_id and paper_id not in papers:
                    papers[paper_id] = {
                        "paper_id": paper_id,
                        "title": meta.get("title"),
                        "authors": self._safe_json_load(meta.get("authors", "[]")),
                        "file_path": meta.get("file_path"),
                        "file_name": meta.get("file_name"),
                        "chunk_count": 0,
                    }

                if paper_id:
                    papers[paper_id]["chunk_count"] = (
                        papers[paper_id].get("chunk_count", 0) + 1
                    )

        return list(papers.values())

    def get_stats(self) -> Dict:
        """获取统计信息"""
        total_chunks = self._collection.count()
        papers = self.get_all_papers()

        return {
            "total_chunks": total_chunks,
            "total_papers": len(papers),
            "papers": papers,
        }

    def exists(self, file_path: str) -> bool:
        """检查论文是否已存在"""
        paper_id = self._get_stable_paper_id(file_path)
        existing = self._collection.get(where={"paper_id": paper_id})
        return len(existing["ids"]) > 0

    def _get_stable_paper_id(self, file_path: str) -> str:
        """生成跨平台稳定的论文 ID (基于文件名而非完整路径)"""
        name = Path(file_path).stem
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, name))

    @staticmethod
    def _safe_json_load(s: str) -> list:
        """安全解析 JSON，失败返回空列表"""
        try:
            return json.loads(s) if s else []
        except (json.JSONDecodeError, TypeError):
            return []

    def clear(self):
        """清空数据库"""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._metadata = {}


def create_vector_store(embedder: Optional[Embedder] = None) -> VectorStore:
    """工厂函数：创建 VectorStore 实例"""
    return VectorStore(embedder=embedder)


if __name__ == "__main__":
    # 测试
    store = VectorStore()

    stats = store.get_stats()
    print(f"当前统计: {stats}")