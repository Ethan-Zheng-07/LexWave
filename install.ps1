$ErrorActionPreference = "Stop"
Write-Host "== 听澜拾词 · LexWave v2.0 依赖安装 ==" -ForegroundColor Cyan

$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Host "未找到 python，请先安装 Python 3.10+ 并勾选 Add to PATH。" -ForegroundColor Red
    exit 1
}

Write-Host "使用清华镜像安装 Python 依赖..."
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --disable-pip-version-check

if (-not (Test-Path "models\aux_models\campplus_voxceleb.onnx") -or -not (Test-Path "models\aux_models\ced_tiny.int8.onnx")) {
    Write-Host ""
    Write-Host "如需启用纯本地 (BGM) 音乐/伴唱拦截与实时说话人分离 (~34 MiB)，请运行:" -ForegroundColor Yellow
    Write-Host "  python fetch_aux_models.py" -ForegroundColor Cyan
}

if (-not (Test-Path "data\dict.db")) {
    Write-Host ""
    Write-Host "如需启用离线点词查词，请运行:" -ForegroundColor Yellow
    Write-Host "  python build_dict.py" -ForegroundColor Cyan
}

Write-Host ""
Write-Host "安装完成！启动方式：双击 launch.vbs（无黑框）或 start.bat，或运行 python app.py" -ForegroundColor Green