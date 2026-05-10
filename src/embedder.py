"""
Embedding 模块
使用 sentence-transformers 生成文本向量
"""
import os
from typing import List, Optional
import numpy as np

# 设置 Hugging Face 镜像（解决国内网络问题）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

from .config import get_config


class Embedder:
    """文本 Embedding 生成器"""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 32,
    ):
        """
        初始化 Embedding 模型

        Args:
            model_name: 模型名称，默认使用 config 中的设置
            device: 设备类型 'cpu' 或 'cuda'，默认使用 config 中的设置
            batch_size: 批处理大小
        """
        config = get_config()

        self.model_name = model_name or config.embedder_model
        self.device = device or config.embedder_device
        self.batch_size = batch_size

        self._model = None

    @property
    def model(self):
        """延迟加载模型"""
        if self._model is None:
            self._load_model()
        return self._model

    def _load_model(self):
        """加载模型"""
        if SentenceTransformer is None:
            raise ImportError(
                "需要安装 sentence-transformers: pip install sentence-transformers"
            )

        print(f"正在加载 Embedding 模型: {self.model_name}")
        print(f"设备: {self.device}")

        self._model = SentenceTransformer(self.model_name, device=self.device)

        print("模型加载完成!")

    def encode(self, texts: str | List[str]) -> np.ndarray:
        """
        将文本转换为向量

        Args:
            texts: 单个文本或文本列表

        Returns:
            numpy.ndarray: 文本向量，shape = (n, embedding_dim)
        """
        if isinstance(texts, str):
            texts = [texts]

        # 清理空白文本，过滤纯空字符串
        texts = [t.strip() if t else "" for t in texts]
        # 空字符串替换为空格，避免模型报错
        texts = [t if t else " " for t in texts]

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 10,
            normalize_embeddings=True,  # 归一化，便于计算余弦相似度
        )

        return embeddings

    def encode_query(self, query: str) -> np.ndarray:
        """
        编码查询文本（与普通 encode 相同，但可以添加特殊处理）

        Args:
            query: 查询文本

        Returns:
            numpy.ndarray: 查询向量
        """
        return self.encode(query)

    def get_dimension(self) -> int:
        """获取向量维度"""
        if self._model is None:
            self._load_model()

        return self._model.get_sentence_embedding_dimension()


class BGEEmbedder(Embedder):
    """BGE 系列 Embedding 模型的便捷类"""

    def __init__(self, model_size: str = "small", device: Optional[str] = None):
        """
        初始化 BGE Embedder

        Args:
            model_size: 模型大小 'small' 或 'base'
            device: 设备类型
        """
        model_map = {
            "small": "BAAI/bge-small-zh-v1.5",
            "base": "BAAI/bge-base-zh-v1.5",
            "large": "BAAI/bge-large-zh-v1.5",
        }
        model_name = model_map.get(model_size, model_map["small"])

        super().__init__(model_name=model_name, device=device)


def create_embedder(device: Optional[str] = None) -> Embedder:
    """工厂函数：创建 Embedder 实例"""
    config = get_config()
    return Embedder(
        model_name=config.embedder_model,
        device=device or config.embedder_device,
        batch_size=config.embedder_batch_size,
    )


if __name__ == "__main__":
    # 测试
    embedder = Embedder()

    # 测试单个文本
    text = "这是一个测试文本"
    embedding = embedder.encode(text)
    print(f"单文本向量维度: {embedding.shape}")

    # 测试多个文本
    texts = ["文本1", "文本2", "文本3"]
    embeddings = embedder.encode(texts)
    print(f"多文本向量维度: {embeddings.shape}")

    # 计算相似度
    vec1 = embedder.encode("深度学习")
    vec2 = embedder.encode("机器学习")
    similarity = np.dot(vec1, vec2)
    print(f"相似度: {similarity:.4f}")