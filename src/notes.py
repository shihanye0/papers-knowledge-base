"""
笔记管理模块
管理每篇论文的个人笔记，使用 Markdown 格式
"""
import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

from .config import get_config
from .parser import PaperInfo


class NoteManager:
    """论文笔记管理器"""

    def __init__(self, notes_dir: Optional[str] = None):
        """
        初始化笔记管理器

        Args:
            notes_dir: 笔记目录，默认使用 config 中的设置
        """
        config = get_config()
        self.notes_dir = Path(notes_dir or config.notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)

        # 索引文件
        self.index_file = self.notes_dir / "index.json"
        self._load_index()

    def _load_index(self):
        """加载索引"""
        if self.index_file.exists():
            with open(self.index_file, "r", encoding="utf-8") as f:
                self._index = json.load(f)
        else:
            self._index = {}

    def _save_index(self):
        """保存索引"""
        with open(self.index_file, "w", encoding="utf-8") as f:
            json.dump(self._index, f, ensure_ascii=False, indent=2)

    def _get_note_filename(self, paper_id: str) -> Path:
        """获取笔记文件名"""
        safe_id = paper_id.replace(":", "_").replace("/", "_")
        return self.notes_dir / f"{safe_id}.md"

    def get_paper_id(self, paper: PaperInfo) -> str:
        """获取论文 ID (基于文件名+标题，跨平台兼容)"""
        import hashlib
        name = Path(paper.file_path).stem
        content = f"{name}_{paper.title}"
        return hashlib.md5(content.encode()).hexdigest()

    def add_note(
        self,
        paper: PaperInfo,
        note_content: str,
        note_type: str = "收获",
    ) -> str:
        """
        添加笔记

        Args:
            paper: 论文信息
            note_content: 笔记内容
            note_type: 笔记类型 ('收获', '方法', '待验证', '问题', '思考')

        Returns:
            笔记文件路径
        """
        paper_id = self.get_paper_id(paper)
        note_file = self._get_note_filename(paper_id)

        # 获取或创建笔记
        existing = self.get_note(paper)

        # 构建笔记内容
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

        if existing:
            content = existing
            # 追加新内容
            content += f"\n\n---\n\n### {timestamp} - {note_type}\n\n{note_content}"
        else:
            # 新建笔记
            content = f"""# {paper.title}

## 基本信息

- **作者**: {", ".join(paper.authors) if paper.authors else "未知"}
- **文件**: {paper.file_name}
- **添加时间**: {timestamp}

## 摘要

- **摘要**: {paper.abstract[:500] if paper.abstract else "无摘要"}...

---

## 笔记

### {timestamp} - {note_type}

{note_content}
"""

        # 保存
        with open(note_file, "w", encoding="utf-8") as f:
            f.write(content)

        # 更新索引
        if paper_id not in self._index:
            self._index[paper_id] = {
                "paper_id": paper_id,
                "title": paper.title,
                "file_path": paper.file_path,
                "note_file": str(note_file),
                "created_at": timestamp,
                "tags": [],
            }

        self._index[paper_id]["updated_at"] = timestamp
        self._index[paper_id]["note_file"] = str(note_file)

        self._save_index()

        return str(note_file)

    def get_note(self, paper: PaperInfo) -> Optional[str]:
        """获取指定论文的笔记"""
        paper_id = self.get_paper_id(paper)

        if paper_id not in self._index:
            # 尝试通过标题查找
            for pid, info in self._index.items():
                if info.get("title") == paper.title:
                    paper_id = pid
                    break

        if paper_id in self._index:
            note_file = Path(self._index[paper_id]["note_file"])
            if note_file.exists():
                with open(note_file, "r", encoding="utf-8") as f:
                    return f.read()

        return None

    def delete_note(self, paper_id: str):
        """删除笔记"""
        if paper_id in self._index:
            note_file = Path(self._index[paper_id]["note_file"])
            if note_file.exists():
                os.remove(note_file)
            del self._index[paper_id]
            self._save_index()

    def add_tag(self, paper_id: str, tag: str):
        """为论文添加标签"""
        if paper_id in self._index:
            if "tags" not in self._index[paper_id]:
                self._index[paper_id]["tags"] = []

            if tag not in self._index[paper_id]["tags"]:
                self._index[paper_id]["tags"].append(tag)
                self._save_index()

    def search_notes(self, keyword: str) -> List[Dict]:
        """搜索笔记"""
        results = []

        for paper_id, info in self._index.items():
            note_file = Path(info["note_file"])
            if not note_file.exists():
                continue

            with open(note_file, "r", encoding="utf-8") as f:
                content = f.read()

            if keyword.lower() in content.lower():
                results.append({
                    "paper_id": paper_id,
                    "title": info["title"],
                    "file_path": info.get("file_path"),
                    "tags": info.get("tags", []),
                    "updated_at": info.get("updated_at"),
                })

        return results

    def get_all_notes(self) -> List[Dict]:
        """获取所有笔记索引"""
        return list(self._index.values())

    def get_stats(self) -> Dict:
        """获取统计信息"""
        total = len(self._index)

        # 按标签统计
        tag_counts = {}
        for info in self._index.values():
            for tag in info.get("tags", []):
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

        # 最近更新的笔记
        recent = sorted(
            self._index.items(),
            key=lambda x: x[1].get("updated_at", ""),
            reverse=True,
        )[:5]

        return {
            "total_notes": total,
            "tag_counts": tag_counts,
            "recent_notes": [
                {
                    "paper_id": pid,
                    "title": info["title"],
                    "updated_at": info.get("updated_at"),
                }
                for pid, info in recent
            ],
        }


def create_note_manager() -> NoteManager:
    """工厂函数：创建笔记管理器"""
    return NoteManager()


if __name__ == "__main__":
    # 测试
    manager = NoteManager()

    stats = manager.get_stats()
    print(f"笔记统计: {stats}")

    # 测试添加笔记
    from src.parser import PaperInfo
    paper = PaperInfo(
        title="测试论文",
        authors=["张三"],
        abstract="这是一篇测试论文",
        content="论文内容...",
        file_path="test.pdf",
        file_name="test",
    )

    manager.add_note(paper, "这是一个测试笔记", note_type="收获")
    print("笔记添加成功")