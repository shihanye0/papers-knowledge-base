"""
论文知识库 Agent 系统
"""
__version__ = "0.2.0"

from .paper_agent import PaperAgent
from .logger import setup_logging, get_logger
from .translator import PDFTranslator, TranslationConfig, quick_translate

__all__ = [
    "PaperAgent",
    "setup_logging",
    "get_logger",
    "PDFTranslator",
    "TranslationConfig",
    "quick_translate",
]
