# 论文知识库 Agent 系统

> 本地论文管理系统，支持 PDF 解析、自动归档、智能问答、笔记管理

## 项目概述

这是一个面向研究生的本地论文知识库系统，帮助你：

- **系统化管理论文**：按研究方向自动分类
- **智能检索**：基于语义相似度搜索相关论文
- **自动提取信息**：从 PDF 中提取标题、作者、摘要
- **个人笔记**：记录每篇论文的核心收获和创新点
- **智能问答**：对知识库提问，如"有哪些 Transformer 相关的工作"

## 目录结构

```
papers-knowledge-base/
├── docs/               # 文档目录
│   ├── README.md       # 本文件
│   ├── 配置指南.md      # 环境配置说明
│   └── 使用指南.md      # 使用手册
├── src/                # 源代码
│   ├── __init__.py
│   ├── config.py       # 配置管理
│   ├── parser.py       # PDF 解析模块
│   ├── embedder.py      # Embedding 模型
│   ├── vector_store.py  # 向量数据库
│   ├── qa_system.py     # 问答系统
│   └── notes.py         # 笔记管理
├── data/               # 数据目录
│   ├── papers/          # 原始 PDF 文件
│   ├── vector_db/       # ChromaDB 向量存储
│   └── notes/           # 个人笔记 (Markdown)
├── config/             # 配置文件
│   └── settings.yaml    # 系统配置
├── .env                # 环境变量 (API keys)
├── requirements.txt    # Python 依赖
└── run.py              # 主入口
```

## 快速开始

1. **配置环境** → 参考 [配置指南.md](docs/配置指南.md)
2. **安装依赖** → `pip install -r requirements.txt`
3. **运行系统** → `python run.py`

## 技术栈

| 组件 | 技术 |
|------|------|
| 向量数据库 | ChromaDB |
| Embedding | bge-small-zh-v1.5 (本地) |
| LLM | Hermes Agent + Xiaomi Token Plan |
| PDF 解析 | PyMuPDF, pdfplumber |
| Agent 框架 | LangChain |

## 功能列表

- [x] PDF 上传与解析
- [x] 自动提取标题、作者、摘要
- [x] 向量存储与检索
- [x] 智能问答
- [x] 笔记管理
- [ ] 研究方向自动分类
- [ ] 知识图谱可视化

## 版本

v0.1.0 - 基础功能版
