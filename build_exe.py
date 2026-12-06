"""Windows 免安装绿包打包脚本（PyInstaller --onedir）。

产物输出到 release/（已被 .gitignore 忽略，不进入 Git 仓库，直接上传 GitHub Releases）：
  1. release/LexWave-v2.0-win64-lite.zip                  — 轻量开箱版（~382 MiB，含 small-int8 + 词库 + BGM/说话人模型）
  2. release/LexWave-v2.0-model-turbo-int8.zip.001/.002/.003 — large-v3-turbo-int8 高精度模型扩展分卷（每卷 ~260 MiB）

用法：
  python build_exe.py                     # 编译 LexWave.exe 并打包 Lite 绿包 + Turbo 模型分卷
  python build_exe.py --exe-only          # 仅编译 dist/LexWave/LexWave.exe
  python build_exe.py --edition lite      # 仅打轻量绿包
  python build_exe.py --edition turbo     # 仅打 large-v3-turbo-int8 模型扩展分卷
  python build_exe.py --edition full      # 可选：打单个完整包（~1.13 GiB）
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
DIST_APP = os.path.join(ROOT, "dist", "LexWave")
RELEASE_DIR = os.path.join(ROOT, "release")
VERSION = "v2.0"

EXCLUDES = [
    "tkinter", "_tkinter", "matplotlib", "scipy", "pandas", "torch", "torchaudio",
    "PIL", "lxml", "docx", "hf_xet",
    "IPython", "jupyter", "pytest", "unittest", "pydoc", "doctest",
    "PySide6.QtWebEngine", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DInput", "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation", "PySide6.Qt3DExtras",
    "PySide6.QtQuick", "PySide6.QtQuickWidgets", "PySide6.QtQuickControls2", "PySide6.QtQml",
    "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs",
    "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtSql",
    "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets", "PySide6.QtSvg", "PySide6.QtSvgWidgets",
    "PySide6.QtNetwork", "PySide6.QtNetworkAuth", "PySide6.QtWebChannel", "PySide6.QtWebSockets",
    "PySide6.QtBluetooth", "PySide6.QtNfc", "PySide6.QtPositioning", "PySide6.QtLocation",
    "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtSerialBus", "PySide6.QtTest",
    "PySide6.QtXml", "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtPrintSupport",
    "PySide6.QtStateMachine", "PySide6.QtScxml", "PySide6.QtRemoteObjects",
    "PySide6.QtTextToSpeech", "PySide6.QtSpatialAudio", "PySide6.QtHttpServer",
    "PySide6.QtDBus", "PySide6.QtConcurrent",
]

RELEASE_NOTE = """听澜拾词 · LexWave v2.0 (Windows 免安装绿包)
==================================================

1. 直接双击 LexWave.exe 即可启动（无需安装 Python，首次运行若 Windows Defender 弹出
   SmartScreen 提示，点「更多信息 → 仍要运行」即可）。
2. 默认快捷键：
   - Ctrl + Alt + O : 打开 / 激活主控面板
   - Ctrl + Alt + S : 显示 / 隐藏悬浮字幕窗
   - Ctrl + Alt + P : 点击穿透开关
   - Ctrl + Alt + M : 切换系统声 / 麦克风
   - Ctrl + Alt + +/- : 调字号
   - Ctrl + Alt + Q : 彻底退出
3. 悬浮字幕上单击任意英文单词可弹离线词卡；右键字幕窗可切换模型、开关 (BGM) 与
   实时说话人分离、或开启考纲词表高亮。
4. 如需使用「本地视频转 SRT」功能，请确保系统 PATH 中已安装 ffmpeg。
5. 若本机无 NVIDIA 独显或未安装 CUDA 运行库，程序将自动降级至 CPU (int8) 运行，
   可在主控面板或右键菜单切换到 small-int8 获得流畅实时体验。
"""


def build_exe():
    print("==> Step 1: Running PyInstaller (--onedir --noconsole)...")
    ico = os.path.join(ROOT, "assets", "lexwave.ico")
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--noconsole",
        "--name", "LexWave",
        "--icon", ico,
        "--collect-data", "faster_whisper",
        "--collect-binaries", "ctranslate2",
        "--collect-binaries", "onnxruntime",
        "--collect-submodules", "soundcard",
        "--hidden-import", "_cffi_backend",
        "--hidden-import", "audio_worker",
        "--hidden-import", "audio_scene",
        "--hidden-import", "diarization",
        "--hidden-import", "filemode",
        "--hidden-import", "ui.panel",
        "--hidden-import", "ui.dashboard_tab",
        "--hidden-import", "ui.history_tab",
        "--hidden-import", "ui.vocab_tab",
        "--hidden-import", "ui.file_tab",
        "--hidden-import", "ui.settings_tab",
        "--hidden-import", "ui.theme",
    ]
    for ex in EXCLUDES:
        cmd += ["--exclude-module", ex]
    cmd.append(os.path.join(ROOT, "app.py"))

    subprocess.run(cmd, cwd=ROOT, check=True)
    _prune_pyside6(DIST_APP)

    # 复制图标资源、协议与说明到 dist/LexWave/（exe 同级目录即 APP_DIR）
    assets_dst = os.path.join(DIST_APP, "assets")
    os.makedirs(assets_dst, exist_ok=True)
    for fn in ("lexwave.ico", "lexwave.png"):
        src = os.path.join(ROOT, "assets", fn)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(assets_dst, fn))
    shutil.copy2(os.path.join(ROOT, "LICENSE"), os.path.join(DIST_APP, "LICENSE"))
    with open(os.path.join(DIST_APP, "使用说明.txt"), "w", encoding="utf-8") as f:
        f.write(RELEASE_NOTE)

    sz = _dir_size(DIST_APP)
    print(f"==> Built dist/LexWave cleanly: {sz / 1048576:.1f} MiB")


def _prune_pyside6(dist_dir):
    """移除 PyInstaller 顺带带入的无用巨型 Qt 辅助文件（保留 Core/Gui/Widgets 与 platforms/styles/imageformats）。"""
    qt_root = os.path.join(dist_dir, "_internal", "PySide6")
    if not os.path.isdir(qt_root):
        return
    drop_files = (
        "opengl32sw.dll", "d3dcompiler_47.dll", "Qt6Network.dll", "Qt6Qml.dll",
        "Qt6QmlMeta.dll", "Qt6QmlModels.dll", "Qt6QmlWorkerScript.dll",
        "Qt6Quick.dll", "Qt6Pdf.dll", "Qt6OpenGL.dll", "Qt6Svg.dll",
        "Qt6VirtualKeyboard.dll", "Qt6DBus.dll",
    )
    removed = 0
    for fn in drop_files:
        p = os.path.join(qt_root, fn)
        if os.path.isfile(p):
            removed += os.path.getsize(p)
            os.remove(p)
    trans = os.path.join(qt_root, "translations")
    if os.path.isdir(trans):
        for fn in os.listdir(trans):
            if not fn.startswith("qt_zh_CN") and not fn.startswith("qtbase_zh_CN"):
                p = os.path.join(trans, fn)
                if os.path.isfile(p):
                    removed += os.path.getsize(p)
                    os.remove(p)
    # 仅保留必要的 Qt 插件子目录
    plugins = os.path.join(qt_root, "plugins")
    keep_plugs = {"platforms", "styles", "imageformats"}
    if os.path.isdir(plugins):
        for sub in os.listdir(plugins):
            p = os.path.join(plugins, sub)
            if os.path.isdir(p) and sub not in keep_plugs:
                removed += _dir_size(p)
                shutil.rmtree(p, ignore_errors=True)
    print(f"    Pruned unused Qt files: -{removed / 1048576:.1f} MiB")


def _dir_size(path):
    tot = 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            try:
                tot += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return tot


def _add_dir_to_zip(zf, src_dir, arc_prefix, compress_type=zipfile.ZIP_DEFLATED):
    for dp, _, fns in os.walk(src_dir):
        for fn in sorted(fns):
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, src_dir)
            arc = os.path.join(arc_prefix, rel).replace("\\", "/")
            # model.bin 已是高度熵编码权重，DEFLATE 几乎不压缩还极慢；其它文件正常压缩
            ct = zipfile.ZIP_STORED if fn.endswith(".bin") else compress_type
            zf.write(full, arc, compress_type=ct)


def package_edition(edition):
    """打包指定版本 zip 到 release/ 目录。"""
    assert edition in ("lite", "full")
    os.makedirs(RELEASE_DIR, exist_ok=True)
    zip_name = f"LexWave-{VERSION}-win64-{edition}.zip"
    zip_path = os.path.join(RELEASE_DIR, zip_name)
    root_arc = f"LexWave-{VERSION}-{edition}"

    # 读取 config.example.json 生成该版本专属默认 config.json
    with open(os.path.join(ROOT, "config.example.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if edition == "lite":
        cfg["model"] = r"models\small-int8"
        cfg["device"] = "auto"
    else:
        cfg["model"] = r"models\large-v3-turbo-int8"
        cfg["device"] = "cuda"

    print(f"==> Packaging {zip_name} ...")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        _add_dir_to_zip(zf, DIST_APP, root_arc)
        zf.writestr(f"{root_arc}/config.json", json.dumps(cfg, ensure_ascii=False, indent=2))

        # 离线词库（11 MiB）
        dict_db = os.path.join(ROOT, "data", "dict.db")
        if os.path.isfile(dict_db):
            zf.write(dict_db, f"{root_arc}/data/dict.db", compress_type=zipfile.ZIP_DEFLATED)

        # 纯本地 (BGM) + CAM++ 说话人分离辅助 ONNX 模型（34 MiB，目录避开 Windows 保留名 aux）
        aux_dir = os.path.join(ROOT, "models", "aux_models")
        if os.path.isdir(aux_dir):
            _add_dir_to_zip(zf, aux_dir, f"{root_arc}/models/aux_models")

        # 轻量模型 small-int8（Lite 与 Full 均内置，确保无独显轻薄本开箱即用）
        small_dir = os.path.join(ROOT, "models", "small-int8")
        if os.path.isdir(small_dir):
            _add_dir_to_zip(zf, small_dir, f"{root_arc}/models/small-int8")
        else:
            print("  [warn] models/small-int8 不存在，已跳过")

        # 全量版额外内置 large-v3-turbo-int8（780 MiB 主力高精度模型）
        if edition == "full":
            turbo_dir = os.path.join(ROOT, "models", "large-v3-turbo-int8")
            if os.path.isdir(turbo_dir):
                _add_dir_to_zip(zf, turbo_dir, f"{root_arc}/models/large-v3-turbo-int8")
            else:
                print("  [warn] models/large-v3-turbo-int8 不存在，已跳过")

    sz_mb = os.path.getsize(zip_path) / 1048576.0
    print(f"    Saved {zip_path} ({sz_mb:.1f} MiB / {sz_mb / 1024:.2f} GiB)")
    return zip_path


def package_turbo_addon(chunk_mb=260):
    """将 models/large-v3-turbo-int8 单独打包并按标准分卷切为 .zip.001/.002/.003（每卷 <= 260 MiB）。"""
    turbo_dir = os.path.join(ROOT, "models", "large-v3-turbo-int8")
    if not os.path.isdir(turbo_dir):
        raise FileNotFoundError(f"未找到模型目录: {turbo_dir}")
    os.makedirs(RELEASE_DIR, exist_ok=True)
    base_name = f"LexWave-{VERSION}-model-turbo-int8.zip"
    tmp_zip = os.path.join(RELEASE_DIR, base_name + ".tmp")

    print(f"==> Packaging {base_name} (split into ~{chunk_mb} MiB volumes)...")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        _add_dir_to_zip(zf, turbo_dir, "large-v3-turbo-int8")

    # 清理旧分卷（仅删 .001/.002...，避免误删 .tmp）
    for fn in os.listdir(RELEASE_DIR):
        if fn.startswith(base_name + ".") and fn.rsplit(".", 1)[-1].isdigit():
            try:
                os.remove(os.path.join(RELEASE_DIR, fn))
            except OSError:
                pass

    chunk_bytes = int(chunk_mb * 1024 * 1024)
    parts = []
    with open(tmp_zip, "rb") as src:
        idx = 1
        while True:
            data = src.read(chunk_bytes)
            if not data:
                break
            part_path = os.path.join(RELEASE_DIR, f"{base_name}.{idx:03d}")
            with open(part_path, "wb") as out:
                out.write(data)
            parts.append(part_path)
            print(f"    Saved {os.path.basename(part_path)} ({len(data) / 1048576:.1f} MiB)")
            idx += 1
    os.remove(tmp_zip)
    return parts


def main():
    p = argparse.ArgumentParser(description="Build LexWave.exe and package Windows release archives")
    p.add_argument("--exe-only", action="store_true", help="only run PyInstaller to build dist/LexWave/")
    p.add_argument("--zip-only", action="store_true", help="skip PyInstaller and zip existing dist/LexWave/")
    p.add_argument("--edition", choices=("all", "lite", "turbo", "full"), default="all", help="which release asset(s) to build")
    args = p.parse_args()

    if not args.zip_only and args.edition != "turbo":
        build_exe()
    if args.exe_only:
        return
    if args.edition in ("all", "lite"):
        package_edition("lite")
    if args.edition in ("all", "turbo"):
        package_turbo_addon(chunk_mb=260)
    if args.edition == "full":
        package_edition("full")


if __name__ == "__main__":
    main()
