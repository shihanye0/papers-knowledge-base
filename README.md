# Papers Knowledge Base - 论文知识库 Agent

基于 RAG（检索增强生成）的学术论文智能问答系统。支持 PDF 论文解析、向量化存储、语义检索和 LLM 驱动的智能问答。

## 功能特性

- **PDF 论文解析** - 支持中英文学术论文的文本提取和分块
- **向量检索** - 使用 ChromaDB + BGE 中文嵌入模型进行语义相似度检索
- **智能问答** - 基于 RAG 的问答系统，支持多轮对话和上下文理解
- **PDF 翻译** - 支持学术论文的中英文双语翻译
- **笔记管理** - 支持论文阅读笔记的创建和管理
- **多 LLM 支持** - 支持 OpenAI、Anthropic、小米 Mimo 等多种 LLM 提供商

## 系统架构

```
论文 PDF --> 解析器(Parser) --> 嵌入模型(Embedder) --> 向量数据库(ChromaDB)
                                                            |
用户提问 --> 语义检索 --> 相关文档片段 --> LLM 生成答案 <-- 上下文注入
```

## 技术栈

| 组件 | 技术 |
|------|------|
| 向量数据库 | ChromaDB |
| 嵌入模型 | BAAI/bge-small-zh-v1.5 |
| PDF 解析 | PyMuPDF + pdfplumber |
| LLM 接口 | OpenAI API (兼容) |
| 界面 | Rich CLI |

## 快速开始

### 环境要求

- Python 3.10+
- CUDA 可选（GPU 加速嵌入计算）

### 安装

```bash
# 克隆仓库
git clone https://github.com/shihanye0/papers-knowledge-base.git
cd papers-knowledge-base

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt
```

### 配置

```bash
# 复制配置模板
cp .env.example .env

# 编辑 .env 文件，填入你的 API 配置
# 支持的 LLM 提供商:
#   - OpenAI API 兼容服务（如 Hermes Agent）
#   - 小米 Token Plan
#   - OpenRouter
```

### 使用

```bash
# 启动交互式 Agent
python run.py

# 可用命令:
#   添加论文: 将 PDF 文件放入 data/papers/ 目录
#   提问: 直接输入问题即可
#   翻译: 输入 translate <论文名>
#   笔记: 输入 note <论文名>
```

## 项目结构

```
papers-knowledge-base/
├── run.py                  # 主入口，交互式 Agent
├── requirements.txt        # Python 依赖
├── .env.example            # 环境变量模板
├── config/
│   └── settings.yaml       # 系统配置
├── src/
│   ├── __init__.py
│   ├── config.py           # 配置管理
│   ├── embedder.py         # 文本嵌入 (BGE 模型)
│   ├── parser.py           # PDF 解析与分块
│   ├── vector_store.py     # ChromaDB 向量存储
│   ├── qa_system.py        # RAG 问答系统
│   ├── paper_agent.py      # 论文 Agent 核心
│   ├── translator.py       # PDF 翻译
│   ├── notes.py            # 笔记管理
│   └── logger.py           # 日志配置
└── data/
    ├── papers/             # 论文 PDF（需自行添加）
    ├── vector_db/          # ChromaDB 数据（自动生成）
    └── notes/              # 阅读笔记
```

## 配置说明

`config/settings.yaml` 主要配置项:

- `embedder.model_name` - 嵌入模型选择
- `embedder.device` - 计算设备 (cpu/cuda)
- `parser.chunk_size` - 文本分块大小
- `llm.provider` - LLM 提供商
- `search.top_k` - 检索返回结果数
- `search.similarity_threshold` - 相似度阈值

## License

MIT License
