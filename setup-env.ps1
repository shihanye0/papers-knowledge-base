# Paper Knowledge Base - Conda 环境配置脚本
# 在 Windows PowerShell 中运行此脚本

$ENV_NAME = "paper-agent"
$ENV_PATH = "E:\conda_envs\$ENV_NAME"
$PROJECT_DIR = "E:\papers-knowledge-base"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  论文知识库 - 环境配置脚本" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 检查 conda 是否可用
$condaPath = (Get-Command conda -ErrorAction SilentlyContinue).Source
if (-not $condaPath) {
    # 尝试常见安装路径
    $possiblePaths = @(
        "$env:USERPROFILE\miniconda3\Scripts\conda.exe",
        "$env:USERPROFILE\anaconda3\Scripts\conda.exe",
        "C:\ProgramData\miniconda3\Scripts\conda.exe",
        "C:\ProgramData\anaconda3\Scripts\conda.exe",
        "E:\miniconda3\Scripts\conda.exe",
        "E:\anaconda3\Scripts\conda.exe"
    )
    foreach ($p in $possiblePaths) {
        if (Test-Path $p) {
            $condaPath = $p
            break
        }
    }
}

if (-not $condaPath) {
    Write-Host "[错误] 未找到 conda，请先安装 Miniconda" -ForegroundColor Red
    Write-Host "下载地址: https://docs.conda.io/en/latest/miniconda.html" -ForegroundColor Yellow
    exit 1
}

Write-Host "[信息] conda 路径: $condaPath" -ForegroundColor Green
Write-Host ""

# 初始化 conda（确保 conda 命令可用）
& $condaPath init powershell 2>$null

# 检查环境是否已存在
$envExists = & $condaPath env list 2>&1 | Select-String $ENV_PATH
if ($envExists) {
    Write-Host "[信息] 环境 $ENV_PATH 已存在" -ForegroundColor Yellow
    $recreate = Read-Host "是否删除重建？(y/N)"
    if ($recreate -eq "y" -or $recreate -eq "Y") {
        Write-Host "[信息] 删除旧环境..." -ForegroundColor Yellow
        & $condaPath env remove -p $ENV_PATH -y
    } else {
        Write-Host "[信息] 使用现有环境" -ForegroundColor Green
    }
}

# 创建环境（如果不存在）
if (-not (Test-Path $ENV_PATH)) {
    Write-Host "[信息] 创建 conda 环境: $ENV_PATH (Python 3.11)" -ForegroundColor Cyan
    & $condaPath create -p $ENV_PATH python=3.11 -y
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[错误] 创建环境失败" -ForegroundColor Red
        exit 1
    }
}

# 激活环境
Write-Host "[信息] 激活环境..." -ForegroundColor Cyan
conda activate $ENV_PATH

# 安装 GPU 版 PyTorch (CUDA 12.1)
Write-Host ""
Write-Host "[信息] 安装 GPU 版 PyTorch (CUDA 12.1)..." -ForegroundColor Cyan
Write-Host "[信息] 这一步可能需要 5-10 分钟，请耐心等待" -ForegroundColor Yellow
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
if ($LASTEXITCODE -ne 0) {
    Write-Host "[警告] GPU 版 PyTorch 安装失败，尝试 CPU 版..." -ForegroundColor Yellow
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
}

# 安装项目依赖
Write-Host ""
Write-Host "[信息] 安装项目依赖..." -ForegroundColor Cyan
Set-Location $PROJECT_DIR
pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "[警告] 部分依赖安装失败，尝试逐个安装..." -ForegroundColor Yellow
    pip install chromadb langchain langchain-community sentence-transformers
    pip install huggingface-hub PyMuPDF pdfplumber
    pip install openai anthropic httpx
    pip install pyyaml python-dotenv tqdm click rich pandas tabulate
}

# 验证安装
Write-Host ""
Write-Host "[信息] 验证安装..." -ForegroundColor Cyan
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

# 配置文件已自动设为 cuda，确认一下
Write-Host ""
Write-Host "[信息] 确认 config/settings.yaml 中 device 为 cuda..." -ForegroundColor Cyan
$configPath = Join-Path $PROJECT_DIR "config\settings.yaml"
if (Test-Path $configPath) {
    $content = Get-Content $configPath -Raw
    if ($content -match 'device:\s*"cpu"') {
        $content = $content -replace 'device:\s*"cpu"', 'device: "cuda"'
        Set-Content $configPath $content
        Write-Host "[信息] 已将 device 改为 cuda" -ForegroundColor Green
    } else {
        Write-Host "[信息] device 已设为 cuda" -ForegroundColor Green
    }
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  配置完成！" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "使用方法:" -ForegroundColor Cyan
Write-Host "  1. 激活环境: conda activate $ENV_PATH" -ForegroundColor White
Write-Host "  2. 进入项目: cd $PROJECT_DIR" -ForegroundColor White
Write-Host "  3. 运行程序: python run.py" -ForegroundColor White
Write-Host ""
Write-Host "首次运行会自动下载 Embedding 模型 (~100MB)" -ForegroundColor Yellow
Write-Host "需要确保网络能访问 hf-mirror.com 或 huggingface.co" -ForegroundColor Yellow
