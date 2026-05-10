"""
 Agent - 

"""
import os
import sys
from pathlib import Path

#  src 
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from src.paper_agent import PaperAgent
from src.config import get_config
from src.translator import PDFTranslator, TranslationConfig


console = Console()


def input_multiline(prompt: str) -> str:
    """
    智能输入函数：粘贴多行文本时自动合并为一行。
    Windows 终端粘贴含换行的文本时，每行会触发一次 input()。
    此函数在第一行输入后，检查缓冲区是否有残留行并自动合并。
    """
    console.print(f"[cyan]{prompt}[/cyan]")

    first_line = input()

    # 短输入或命令直接返回
    if len(first_line) < 50:
        return first_line

    # 长输入：尝试读取缓冲区中残留的行（粘贴多行文本时产生）
    lines = [first_line]

    try:
        import msvcrt
        # 检查是否有数据在缓冲区中等待（粘贴的后续行）
        while msvcrt.kbhit():
            next_char = msvcrt.getwche()
            rest = input()
            lines.append(next_char + rest if rest else next_char)
    except (EOFError, OSError, ImportError):
        pass

    if len(lines) > 1:
        console.print(f"[dim]已合并 {len(lines)} 行文本[/dim]")

    text = ' '.join(line.strip() for line in lines if line.strip())
    return text


def print_banner():
    """打印横幅"""
    banner = """
+==============================================================+
|           论文知识库智能助手                                    |
|           本地论文管理 · 智能问答 · 笔记                       |
+==============================================================+
    """
    console.print(banner, style="bold cyan")


def print_menu():
    """打印菜单"""
    menu = """
[bold]主菜单[/bold]

  [1] 添加论文 (PDF)
  [2] 批量添加论文 (文件夹)
  [3] 搜索论文
  [4] 智能问答 (RAG)
  [5] 管理笔记
  [6] 查看统计
  [7] 删除论文
  [8] PDF 翻译
  [9] 检查 GPU 状态
  [S] 论文总结
  [0] 退出
    """
    console.print(menu)


def add_paper(agent: PaperAgent):
    """添加论文"""
    console.print("\n[bold]【添加论文】单个 PDF 文件[/bold]")
    file_path = Prompt.ask("[cyan]请输入 PDF 文件路径[/cyan]")

    if not Path(file_path).exists():
        console.print(f"[red][错误] 文件不存在: {file_path}[/red]")
        return

    # 是否添加研究领域
    add_field = Confirm.ask("是否添加研究领域?", default=False)
    research_field = None
    if add_field:
        research_field = Prompt.ask("[cyan]请输入领域 (如: CV, NLP, RL)[/cyan]")

    # 开始处理
    console.print("\n[yellow]⏳ 正在处理...[/yellow]")
    result = agent.add_paper(file_path, research_field)

    if result["success"]:
        console.print(f"[green][成功] {result['message']}[/green]")
        console.print(f"    ID: {result['paper_id']}")
        console.print(f"   标题: {result['title']}")
        if result.get("authors"):
            console.print(f"   作者: {', '.join(result.get('authors', [])[:3])}")
    else:
        console.print(f"[red][错误] 添加失败: {result.get('error')}[/red]")


def add_papers_batch(agent: PaperAgent):
    """批量添加论文"""
    console.print("\n[bold]【批量添加】从文件夹导入[/bold]")
    folder_path = Prompt.ask("[cyan]请输入文件夹路径[/cyan]")

    if not Path(folder_path).exists():
        console.print(f"[red][错误] 文件夹不存在: {folder_path}[/red]")
        return

    console.print("\n[yellow]⏳ 正在批量处理...[/yellow]")
    result = agent.add_papers_from_folder(folder_path)

    console.print(f"\n[bold]处理结果:[/bold]")
    console.print(f"  总数: {result.get('total', 0)}")
    console.print(f"  [green][成功] 添加: {result.get('added', 0)}[/green]")
    console.print(f"  [yellow][跳过] 已存在: {result.get('skipped', 0)}[/yellow]")
    console.print(f"  [red][失败] 错误: {result.get('failed', 0)}[/red]")

    if result.get("failed", 0) > 0:
        console.print("\n[bold]失败详情:[/bold]")
        for r in result.get("results", []):
            if r["status"] == "failed":
                console.print(f"  - {r['file']}: {r.get('error')}")


def search_papers(agent: PaperAgent):
    """搜索论文"""
    console.print("\n[bold]【搜索论文】语义检索[/bold]")
    query = Prompt.ask("[cyan]请输入搜索关键词[/cyan]")

    if not query.strip():
        return

    console.print("\n[yellow]⏳ 正在搜索...[/yellow]")
    results = agent.search(query, top_k=5)

    if not results:
        console.print("[yellow]未找到相关论文[/yellow]")
        return

    table = Table(title=f"搜索结果 (共 {len(results)} 条)")
    table.add_column("论文标题", style="cyan", no_wrap=False)
    table.add_column("相似度", justify="right")
    table.add_column("内容预览", no_wrap=False)

    for i, r in enumerate(results, 1):
        similarity = r.get("similarity", 0)
        similarity_str = f"{similarity:.2%}"
        text = r.get("text", "")
        preview = text[:50] + ("..." if len(text) > 50 else "")

        title = r.get("title", "Unknown")
        if len(title) > 30:
            title = title[:30] + "..."

        table.add_row(
            f"{i}. {title}",
            similarity_str,
            preview
        )

    console.print(table)


def ask_question(agent: PaperAgent):
    """智能问答"""
    console.print("\n[bold]【智能问答】基于论文的 RAG 问答[/bold]")
    console.print("[dim]输入 'q' 返回主菜单[/dim]\n")

    while True:
        # 支持多行输入：粘贴长文本时不会因换行符提前提交
        question = input_multiline("请输入问题")

        if question.lower() == 'q':
            break

        if not question.strip():
            continue

        console.print("\n[yellow]⏳ 正在思考...[/yellow]")

        result = agent.ask(question)

        # 显示答案
        console.print(Panel(
            result["answer"],
            title="回答",
            border_style="green"
        ))

        # 显示来源
        if result.get("sources"):
            console.print("\n[bold]参考来源:[/bold]")
            for source in result["sources"]:
                authors = ", ".join(source.get("authors", [])[:2])
                if authors:
                    authors = f" - {authors}"
                console.print(
                    f"  • {source.get('title', 'Unknown')}{authors} "
                    f"[dim](相似度: {source.get('similarity', 0):.2%})[/dim]"
                )


def manage_notes(agent: PaperAgent):
    """管理笔记"""
    console.print("\n[bold]【笔记管理】查看和搜索笔记[/bold]")

    # 显示统计
    stats = agent.note_manager.get_stats()
    console.print(f"当前笔记数: {stats.get('total_notes', 0)}")

    if stats.get("recent_notes"):
        console.print("\n[bold]最近笔记:[/bold]")
        for note in stats.get("recent_notes", [])[:5]:
            updated = note.get("updated_at", "")
            console.print(f"  • {note.get('title', '未知')} [dim]({updated})[/dim]")

    # 操作选项
    console.print("\n[1] 添加笔记  [2] 查看笔记  [3] 搜索笔记  [4] 返回")
    choice = Prompt.ask("[cyan]请选择操作[/cyan]", default="4")

    if choice == "1":
        # 添加笔记
        console.print("\n[bold]【添加笔记】为论文创建笔记[/bold]")

        # 选择论文
        papers = agent.get_all_papers()
        if not papers:
            console.print("[yellow]知识库中暂无论文，请先添加论文[/yellow]")
            return

        console.print(f"\n[bold]当前论文 (共 {len(papers)} 篇):[/bold]")
        for i, paper in enumerate(papers, 1):
            console.print(f"  {i}. {paper.get('title', 'Unknown')}")

        console.print("\n[0] 取消")
        paper_choice = Prompt.ask("\n[cyan]请选择论文编号[/cyan]", default="0")

        if paper_choice == "0":
            return

        try:
            idx = int(paper_choice) - 1
            if 0 <= idx < len(papers):
                paper_info = papers[idx]
                file_path = paper_info.get("file_path", "")

                # 路径不存在时，尝试按文件名在 papers 目录中查找
                if not Path(file_path).exists():
                    file_name = paper_info.get("file_name", "")
                    if file_name:
                        config = get_config()
                        alt_path = Path(config.papers_dir) / f"{file_name}.pdf"
                        if alt_path.exists():
                            file_path = str(alt_path)

                if not file_path or not Path(file_path).exists():
                    console.print(f"[red][错误] 论文文件不存在: {file_path}[/red]")
                    return

                # 笔记类型
                console.print("\n[bold]笔记类型:[/bold]")
                console.print("  [1] 收获  [2] 方法  [3] 待验证  [4] 问题  [5] 思考")
                type_choice = Prompt.ask("[cyan]请选择类型[/cyan]", default="1")
                type_map = {"1": "收获", "2": "方法", "3": "待验证", "4": "问题", "5": "思考"}
                note_type = type_map.get(type_choice, "收获")

                # 笔记内容
                console.print("[dim]请输入笔记内容 (输入单独一行 END 结束):[/dim]")
                lines = []
                while True:
                    line = input()
                    if line.strip() == "END":
                        break
                    lines.append(line)
                note_content = "\n".join(lines).strip()

                if not note_content:
                    console.print("[yellow]笔记内容为空，已取消[/yellow]")
                    return

                # 保存笔记
                result = agent.add_note(file_path, note_content, note_type)
                if result["success"]:
                    console.print(f"[green][成功] 笔记已保存[/green]")
                    console.print(f"  文件: {result.get('note_file')}")
                else:
                    console.print(f"[red][错误] 保存失败: {result.get('error')}[/red]")
            else:
                console.print("[red][错误] 无效的选择[/red]")
        except ValueError:
            console.print("[red][错误] 请输入有效的数字[/red]")

    elif choice == "2":
        # 查看笔记 - 从论文列表中选择
        papers = agent.get_all_papers()
        if not papers:
            console.print("[yellow]知识库中暂无论文[/yellow]")
            return

        console.print(f"\n[bold]当前论文 (共 {len(papers)} 篇):[/bold]")
        for i, paper in enumerate(papers, 1):
            console.print(f"  {i}. {paper.get('title', 'Unknown')}")

        console.print("\n[0] 返回")
        paper_choice = Prompt.ask("\n[cyan]请选择论文编号[/cyan]", default="0")

        if paper_choice == "0":
            return

        try:
            idx = int(paper_choice) - 1
            if 0 <= idx < len(papers):
                file_path = papers[idx].get("file_path", "")
                note = agent.get_note(file_path)

                if note:
                    console.print(Panel(note, title="[笔记] 论文笔记", border_style="blue"))
                else:
                    console.print("[yellow]未找到该论文的笔记[/yellow]")
            else:
                console.print("[red][错误] 无效的选择[/red]")
        except ValueError:
            console.print("[red][错误] 请输入有效的数字[/red]")

    elif choice == "3":
        keyword = Prompt.ask("\n[cyan]请输入搜索关键词[/cyan]")
        results = agent.note_manager.search_notes(keyword)

        if results:
            console.print(f"\n[bold]找到 {len(results)} 条笔记:[/bold]")
            for r in results:
                tags = ", ".join(r.get("tags", [])) if r.get("tags") else ""
                console.print(f"  • {r.get('title')}")
                if tags:
                    console.print(f"    标签: {tags}")
        else:
            console.print("[yellow]未找到相关笔记[/yellow]")


def show_stats(agent: PaperAgent):
    """查看统计"""
    stats = agent.get_stats()

    console.print("\n[bold]【统计信息】知识库概览[/bold]\n")

    # 显示统计面板
    console.print(Panel(
        f"""[bold]【论文统计】[/bold]
  论文总数: {stats['papers']['total']}
  文本块数: {stats['papers']['total_chunks']}

[bold]【笔记统计】[/bold]
  笔记总数: {stats['notes']['total']}""",
        title="知识库统计",
        border_style="cyan"
    ))

    # 最近笔记
    if stats.get("notes", {}).get("recent"):
        console.print("\n[bold]最近笔记:[/bold]")
        for note in stats.get("notes", {}).get("recent", [])[:5]:
            console.print(f"  • {note.get('title', 'Unknown')}")

    # 存储路径
    console.print("\n[bold]存储路径:[/bold]")
    storage = stats.get("storage", {})
    console.print(f"  论文目录: {storage.get('papers_dir', 'N/A')}")
    console.print(f"  向量数据库: {storage.get('vector_db_dir', 'N/A')}")
    console.print(f"  笔记目录: {storage.get('notes_dir', 'N/A')}")


def delete_paper(agent: PaperAgent):
    """删除论文"""
    console.print("\n[bold]【删除论文】从知识库移除[/bold]")

    # 获取所有论文
    papers = agent.get_all_papers()
    if not papers:
        console.print("[yellow]知识库中暂无论文[/yellow]")
        return

    console.print(f"\n[bold]当前论文 (共 {len(papers)} 篇):[/bold]")
    for i, paper in enumerate(papers, 1):
        console.print(f"  {i}. {paper.get('title', 'Unknown')}")

    console.print("\n[0] 取消删除")

    choice = Prompt.ask("\n[cyan]请选择要删除的论文编号[/cyan]", default="0")

    if choice == "0":
        return

    try:
        idx = int(choice) - 1
        if 0 <= idx < len(papers):
            paper = papers[idx]
            confirm = Confirm.ask(
                f"[red]确认删除: {paper.get('title', 'Unknown')}?[/red]",
                default=False
            )

            if confirm:
                agent.delete_paper(paper.get("paper_id"))
                console.print("[green][成功] 论文已删除[/green]")
        else:
            console.print("[red][错误] 无效的选择[/red]")
    except ValueError:
        console.print("[red][错误] 请输入有效的数字[/red]")


def translate_paper():
    """PDF 翻译"""
    console.print("\n[bold]【PDF 翻译】翻译论文内容[/bold]")

    # 翻译方向
    console.print("\n[bold]翻译方向:[/bold]")
    for preset, info in TranslationConfig.PRESETS.items():
        console.print(f"  {preset}: {info['name']}")

    # 选择翻译方向
    direction = Prompt.ask(
        "\n[cyan]请选择翻译方向[/cyan]",
        choices=["en2zh", "zh2en", "ja2zh", "ja2en"],
        default="en2zh"
    )

    preset = TranslationConfig.PRESETS[direction]
    source_lang = preset["source"]
    target_lang = preset["target"]

    console.print(f"\n[dim]翻译路径: {source_lang} → {target_lang}[/dim]")

    # 翻译服务
    console.print("\n[bold]翻译服务:[/bold]")
    console.print("  [1] Google (免费)")
    console.print("  [2] DeepL (需 API Key)")
    console.print("  [3] OpenAI (需 API Key)")
    console.print("  [4] 智谱 GLM (需 API Key)")
    console.print("  [5] MiniMax (需 API Key)")

    service_choice = Prompt.ask("[cyan]请选择翻译服务[/cyan]", default="1")
    service_map = {
        "1": "google",
        "2": "deepl",
        "3": "openai",
        "4": "zhipu",
        "5": "minimax"
    }
    service = service_map.get(service_choice, "google")

    # PDF 文件
    file_path = Prompt.ask("\n[cyan]请输入 PDF 文件路径[/cyan]")

    if not Path(file_path).exists():
        console.print(f"[red][错误] 文件不存在: {file_path}[/red]")
        return

    # 双语对照
    bilingual = Confirm.ask("是否生成双语对照版本?", default=True)

    # 开始翻译
    console.print("\n[yellow]⏳ 正在翻译...[/yellow]")
    console.print("[dim]首次使用可能需要下载模型，请耐心等待[/dim]")

    try:
        translator = PDFTranslator(
            source_lang=source_lang,
            target_lang=target_lang,
            service=service
        )

        mono_path, dual_path = translator.translate(
            input_path=file_path,
            bilingual=bilingual
        )

        console.print("\n[green][成功] 翻译完成![/green]")
        console.print(f"  译文: {mono_path}")
        if dual_path:
            console.print(f"  双语: {dual_path}")

        # 是否添加到知识库
        if Confirm.ask("\n是否将译文添加到知识库?", default=True):
            # 创建新 agent 实例
            agent = PaperAgent()
            result = agent.add_paper(mono_path)
            if result["success"]:
                console.print(f"[green][成功] 已添加到知识库 (ID: {result['paper_id']})[/green]")
            else:
                console.print(f"[red][错误] 添加失败: {result.get('error')}[/red]")

    except ImportError:
        console.print("[red][错误] 未安装 pdf2zh 模块[/red]")
        console.print("安装命令: pip install pdf2zh")
        console.print("Docker 部署:")
        console.print("  docker run -d -p 7860:7860 byaidu/pdf2zh")
    except Exception as e:
        console.print(f"[red][错误] 翻译失败: {e}[/red]")


def check_gpu():
    """检查 GPU 状态"""
    console.print("\n[bold]【GPU 状态】检查 PyTorch 和 CUDA[/bold]\n")

    try:
        import torch
        console.print(f"  PyTorch 版本: {torch.__version__}")
        console.print(f"  CUDA 可用: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            console.print(f"  CUDA 版本: {torch.version.cuda}")
            console.print(f"  GPU 数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                console.print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
                mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
                console.print(f"    显存: {mem:.1f} GB")
            console.print(f"\n[green][成功] GPU 可用，将使用 CUDA 加速[/green]")
        else:
            console.print(f"\n[yellow][提示] CUDA 不可用，将使用 CPU（速度较慢）[/yellow]")
    except ImportError:
        console.print("[red][错误] 未安装 PyTorch[/red]")
        console.print("安装命令: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")


def summarize_paper(agent: PaperAgent):
    """论文总结"""
    console.print("\n[bold]【论文总结】AI 自动生成摘要[/bold]")

    papers = agent.get_all_papers()
    if not papers:
        console.print("[yellow]知识库中暂无论文[/yellow]")
        return

    console.print(f"\n[bold]当前论文 (共 {len(papers)} 篇):[/bold]")
    for i, paper in enumerate(papers, 1):
        console.print(f"  {i}. {paper.get('title', 'Unknown')}")

    console.print("\n[0] 取消")
    choice = Prompt.ask("\n[cyan]请选择论文编号[/cyan]", default="0")

    if choice == "0":
        return

    try:
        idx = int(choice) - 1
        if 0 <= idx < len(papers):
            paper = papers[idx]
            paper_id = paper.get("paper_id", "")
            title = paper.get("title", "Unknown")

            console.print(f"\n[yellow]⏳ 正在总结: {title}...[/yellow]")
            summary = agent.summarize_paper(paper_id)

            console.print(Panel(summary, title=f"[总结] {title}", border_style="green"))
        else:
            console.print("[red][错误] 无效的选择[/red]")
    except ValueError:
        console.print("[red][错误] 请输入有效的数字[/red]")


def main():
    """主函数"""
    # 加载 .env 文件（如果存在）
    env_path = Path(__file__).parent / ".env"
    load_dotenv(env_path)

    print_banner()

    try:
        agent = PaperAgent()
    except Exception as e:
        console.print(f"[red][错误] 初始化失败: {e}[/red]")
        console.print("\n请先安装依赖: pip install -r requirements.txt")
        return

    console.print("[dim]输入编号开始使用[/dim]\n")

    while True:
        try:
            print_menu()
            choice = Prompt.ask("\n[cyan]请选择功能[/cyan]", default="0")

            if choice == "1":
                add_paper(agent)
            elif choice == "2":
                add_papers_batch(agent)
            elif choice == "3":
                search_papers(agent)
            elif choice == "4":
                ask_question(agent)
            elif choice == "5":
                manage_notes(agent)
            elif choice == "6":
                show_stats(agent)
            elif choice == "7":
                delete_paper(agent)
            elif choice == "8":
                translate_paper()
            elif choice == "9":
                check_gpu()
            elif choice.upper() == "S":
                summarize_paper(agent)
            elif choice == "0":
                console.print("\n[green]再见，欢迎下次使用！[/green]\n")
                break
            else:
                console.print("[red][错误] 无效的选择[/red]")

            try:
                input("\n按回车键继续...")
            except EOFError:
                break

        except KeyboardInterrupt:
            console.print("\n\n[yellow][警告] 用户中断，正在退出...[/yellow]")
            break
        except Exception as e:
            console.print(f"\n[red][错误] 操作失败: {e}[/red]")
            try:
                input("\n按回车键继续...")
            except EOFError:
                break


if __name__ == "__main__":
    main()
