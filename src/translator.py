"""
PDF 翻译模块 - 基于 PDFMathTranslate (pdf2zh)
支持保留公式、图表、目录的 PDF 文档翻译
"""

import os
import shutil
import logging
from pathlib import Path
from typing import Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from .logger import get_logger

logger = get_logger(__name__)


class PDFTranslator:
    """PDF 翻译器 - 调用 pdf2zh 进行文档翻译"""

    def __init__(
        self,
        source_lang: str = "en",
        target_lang: str = "zh",
        service: str = "google",
        thread: int = 4,
        output_dir: Optional[str] = None
    ):
        """
        初始化翻译器

        Args:
            source_lang: 源语言 (en/zh/ja/de/fr/es/ko/ru)
            target_lang: 目标语言 (en/zh/ja/de/fr/es/ko/ru)
            service: 翻译服务 (google/deepl/openai/ollama)
            thread: 并行线程数
            output_dir: 输出目录，默认与源文件同目录
        """
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.service = service
        self.thread = thread
        self.output_dir = output_dir

        # 翻译服务说明
        self._service_info = {
            "google": "Google 翻译（免费，无需配置）",
            "deepl": "DeepL（需要 API key）",
            "openai": "OpenAI GPT（需要 API key）",
            "ollama": "Ollama 本地模型（需要本地部署）",
            "zhipu": "智谱 GLM（需要 API key）",
            "minimax": "MiniMax（需要 API key）",
        }

    @property
    def service_info(self) -> dict:
        """获取支持的翻译服务信息"""
        return self._service_info

    def translate(
        self,
        input_path: str,
        output_dir: Optional[str] = None,
        bilingual: bool = True,
        progress_callback=None
    ) -> Tuple[str, Optional[str]]:
        """
        翻译单个 PDF 文件

        Args:
            input_path: 输入 PDF 路径
            output_dir: 输出目录（None则与源文件同目录）
            bilingual: 是否生成双语版本
            progress_callback: 进度回调函数

        Returns:
            Tuple[mono_path, dual_path] - 单语版路径，双语版路径（可能为None）
        """
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"文件不存在: {input_path}")

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            output_dir = input_path.parent

        logger.info(f"开始翻译: {input_path.name}")
        logger.info(f"翻译方向: {self.source_lang} → {self.target_lang}, 服务: {self.service}")

        try:
            # 尝试导入 pdf2zh
            from pdf2zh import translate

            # 执行翻译
            results = translate(
                files=[str(input_path)],
                lang_in=self.source_lang,
                lang_out=self.target_lang,
                service=self.service,
                thread=self.thread,
            )

            # 解析结果
            result = results[0] if results else None
            if result:
                mono_path, dual_path = result
                logger.info(f"翻译完成: {mono_path}")
                if dual_path:
                    logger.info(f"双语版本: {dual_path}")

                return mono_path, dual_path
            else:
                raise RuntimeError("翻译返回结果为空")

        except ImportError:
            logger.error("pdf2zh 未安装，请运行: pip install pdf2zh")
            raise
        except Exception as e:
            logger.error(f"翻译失败: {e}")
            raise

    def translate_batch(
        self,
        input_paths: list,
        output_dir: Optional[str] = None,
        bilingual: bool = True,
        max_workers: int = 2
    ) -> list:
        """
        批量翻译 PDF 文件

        Args:
            input_paths: 输入 PDF 路径列表
            output_dir: 输出目录
            bilingual: 是否生成双语版本
            max_workers: 最大并行数

        Returns:
            List[Tuple[mono_path, dual_path]] - 翻译结果列表
        """
        results = []

        logger.info(f"开始批量翻译，共 {len(input_paths)} 个文件")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    self.translate, path, output_dir, bilingual
                ): path
                for path in input_paths
            }

            for future in as_completed(futures):
                path = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    logger.info(f"✓ {Path(path).name}")
                except Exception as e:
                    logger.error(f"✗ {Path(path).name}: {e}")
                    results.append(None)

        success_count = sum(1 for r in results if r is not None)
        logger.info(f"批量翻译完成: {success_count}/{len(input_paths)} 成功")

        return results

    def translate_stream(
        self,
        pdf_bytes: bytes,
        bilingual: bool = True
    ) -> Tuple[bytes, Optional[bytes]]:
        """
        直接翻译 PDF 字节流（用于 API 调用）

        Args:
            pdf_bytes: PDF 文件字节内容
            bilingual: 是否生成双语版本

        Returns:
            Tuple[mono_bytes, dual_bytes] - 单语版字节，双语版字节
        """
        from pdf2zh import translate_stream

        params = {
            "lang_in": self.source_lang,
            "lang_out": self.target_lang,
            "service": self.service,
            "thread": self.thread,
        }

        mono_stream, dual_stream = translate_stream(
            stream=pdf_bytes,
            **params
        )

        return mono_stream, dual_stream

    @staticmethod
    def detect_language(pdf_path: str) -> str:
        """
        检测 PDF 主要语言

        Args:
            pdf_path: PDF 文件路径

        Returns:
            语言代码 (en/zh/ja/other)
        """
        # 简单实现：基于 PyMuPDF 提取文本分析
        try:
            import pymupdf
            doc = pymupdf.open(pdf_path)

            # 采样前几页
            sample_text = ""
            for page in doc[:3]:
                sample_text += page.get_text()

            doc.close()

            # 简单语言检测
            if any('\u4e00' <= c <= '\u9fff' for c in sample_text[:500]):
                return "zh"
            elif any('\u3040' <= c <= '\u309f' or '\u30a0' <= c <= '\u30ff' for c in sample_text[:500]):
                return "ja"
            else:
                return "en"

        except Exception as e:
            logger.warning(f"语言检测失败: {e}")
            return "en"


class TranslationConfig:
    """翻译配置管理"""

    DEFAULT_LANGUAGES = {
        "en": "English",
        "zh": "Chinese",
        "ja": "Japanese",
        "de": "German",
        "fr": "French",
        "es": "Spanish",
        "ko": "Korean",
        "ru": "Russian",
    }

    # 常用翻译方向预设
    PRESETS = {
        "en2zh": {"source": "en", "target": "zh", "name": "英译中"},
        "zh2en": {"source": "zh", "target": "en", "name": "中译英"},
        "ja2zh": {"source": "ja", "target": "zh", "name": "日译中"},
        "ja2en": {"source": "ja", "target": "en", "name": "日译英"},
        "en2ja": {"source": "en", "target": "ja", "name": "英译日"},
    }

    @classmethod
    def get_available_services(cls) -> list:
        """获取可用的翻译服务列表"""
        return list(PDFTranslator().service_info.keys())

    @classmethod
    def get_preset(cls, preset_name: str) -> dict:
        """获取预设翻译配置"""
        return cls.PRESETS.get(preset_name, {})

    @classmethod
    def list_presets(cls) -> dict:
        """列出所有预设"""
        return cls.PRESETS


def quick_translate(
    input_path: str,
    direction: str = "en2zh",
    service: str = "google",
    output_dir: Optional[str] = None
) -> Tuple[str, Optional[str]]:
    """
    快速翻译函数

    Args:
        input_path: PDF 文件路径
        direction: 翻译方向 (en2zh/zh2en/ja2zh/ja2en/en2ja)
        service: 翻译服务
        output_dir: 输出目录

    Returns:
        (单语版路径, 双语版路径)
    """
    preset = TranslationConfig.get_preset(direction)
    translator = PDFTranslator(
        source_lang=preset.get("source", "en"),
        target_lang=preset.get("target", "zh"),
        service=service,
        output_dir=output_dir
    )
    return translator.translate(input_path)