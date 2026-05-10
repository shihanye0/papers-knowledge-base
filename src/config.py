"""
配置管理模块
"""
import os
from pathlib import Path
from typing import Optional
import yaml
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


class Config:
    """系统配置类"""

    def __init__(self, config_path: Optional[str] = None):
        # 获取项目根目录
        self.root_dir = Path(__file__).parent.parent
        self.data_dir = self.root_dir / "data"

        # 确保目录存在
        self._ensure_dirs()

        # 加载配置文件
        if config_path is None:
            config_path = self.root_dir / "config" / "settings.yaml"

        self.config = self._load_config(config_path)

        # API Keys
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        self.openai_api_base = os.getenv("OPENAI_API_BASE", "http://localhost:8080/v1")
        self.xiaomi_api_key = os.getenv("XIAOMI_API_KEY", "")
        self.xiaomi_base_url = os.getenv("XIAOMI_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1")

    def _ensure_dirs(self):
        """确保必要目录存在"""
        dirs = [
            self.data_dir,
            self.data_dir / "papers",
            self.data_dir / "vector_db",
            self.data_dir / "notes",
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def _load_config(self, config_path: Path) -> dict:
        """加载 YAML 配置文件"""
        if not config_path.exists():
            return self._default_config()

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            print(f"[警告] 配置文件解析失败，使用默认配置: {e}")
            return self._default_config()

    def _default_config(self) -> dict:
        """默认配置"""
        # 自动检测 CUDA
        device = "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
                print(f"检测到 CUDA: {torch.cuda.get_device_name(0)}")
        except ImportError:
            pass

        return {
            "data": {
                "papers_dir": "data/papers",
                "vector_db_dir": "data/vector_db",
                "notes_dir": "data/notes",
            },
            "embedder": {
                "model_name": "BAAI/bge-small-zh-v1.5",
                "device": device,
                "batch_size": 32,
            },
            "parser": {
                "chunk_size": 500,
                "chunk_overlap": 50,
            },
            "llm": {
                "provider": "xiaomi",
                "model": "mimo-v2.5-pro",
                "temperature": 0.7,
                "max_tokens": 2000,
            },
            "search": {
                "top_k": 5,
                "similarity_threshold": 0.35,  # 降低阈值提高召回率
            },
        }

    @property
    def papers_dir(self) -> Path:
        return self.root_dir / self.config.get("data", {}).get("papers_dir", "data/papers")

    @property
    def vector_db_dir(self) -> Path:
        return self.root_dir / self.config.get("data", {}).get("vector_db_dir", "data/vector_db")

    @property
    def notes_dir(self) -> Path:
        return self.root_dir / self.config.get("data", {}).get("notes_dir", "data/notes")

    @property
    def embedder_model(self) -> str:
        return self.config.get("embedder", {}).get("model_name", "BAAI/bge-small-zh-v1.5")

    @property
    def embedder_device(self) -> str:
        return self.config.get("embedder", {}).get("device", "cpu")

    @property
    def chunk_size(self) -> int:
        return self.config.get("parser", {}).get("chunk_size", 500)

    @property
    def chunk_overlap(self) -> int:
        return self.config.get("parser", {}).get("chunk_overlap", 50)

    @property
    def llm_config(self) -> dict:
        return self.config.get("llm", {})

    @property
    def embedder_batch_size(self) -> int:
        return self.config.get("embedder", {}).get("batch_size", 32)

    @property
    def search_top_k(self) -> int:
        return self.config.get("search", {}).get("top_k", 5)

    @property
    def similarity_threshold(self) -> float:
        return self.config.get("search", {}).get("similarity_threshold", 0.35)


# 全局配置实例
_config: Optional[Config] = None


def get_config() -> Config:
    """获取全局配置实例"""
    global _config
    if _config is None:
        _config = Config()
    return _config


def reload_config(config_path: Optional[str] = None):
    """重新加载配置"""
    global _config
    _config = Config(config_path)
    return _config
