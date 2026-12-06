$ErrorActionPreference = "Stop"
Write-Host "== 听澜拾词 · LexWave v2.0 依赖安装 ==" -ForegroundColor Cyan

$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Host "未找到 python，请先安装 Python 3.10+ 并勾选 Add to PATH。" -ForegroundColor Red
    exit 1
}

Write-Host "使用清华镜像安装 Python 依赖..."
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --disable-pip-version-check

if (-not (Test-Path "data\dict.db")) {
    Write-Host ""
    Write-Host "如需启用离线点词查词与考纲高亮，请运行: python build_dict.py" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "安装完成！启动方式：双击 start.bat 或运行 python app.py" -ForegroundColor Green