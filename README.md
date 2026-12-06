<p align="center">
  <img src="assets/lexwave.png" width="88" alt="LexWave Logo" />
</p>

<h1 align="center">听澜拾词 · LexWave v2.0</h1>

<p align="center">
  <strong>Windows 纯本地离线实时英文字幕悬浮窗</strong><br/>
  WASAPI 跨进程热切换 · Silero VAD v6 + LocalAgreement-2 · 离线点词查词 · 本地视频转 SRT<br/>
  <sub>支持一条命令一键开启纯本地 <code>(BGM)</code> 音乐/伴唱拦截与实时说话人分离</sub>
</p>

给 Windows 上任意正在播放的英文视频、网课、直播或会议叠加一层**纯本地离线实时英文字幕**——不修改原视频、不依赖平台字幕轨、零云端上传。刻意保持纯英文精听定位（不做整句双语翻译），遇到生词直接单击单词弹出离线词卡。

![悬浮字幕与离线词卡](docs/screenshots/01_overlay_wordcard.png)

---

## 快速上手

### 方式 A：下载免安装绿包（推荐，无需配置 Python）

前往右侧 **[Releases](https://github.com/Ethan-Zheng-07/LexWave/releases)** 下载对应压缩包，解压后双击 **`LexWave.exe`** 即可使用（均已内置离线词库、`(BGM)` 音乐/伴唱拦截与本地 CAM++ 说话人分离）：

| 文件 | 大小 | 说明 |
|---|---:|---|
| **轻量开箱绿包** `LexWave-v2.0-win64-lite.zip` | `~382 MiB` | **必下**：解压双击 `LexWave.exe` 即用（内置 `small-int8`、离线词库、`(BGM)` & CAM++ 说话人分离，轻薄本 CPU 流畅 / 有 N 卡自动 CUDA） |
| **高精度模型扩展包** `LexWave-v2.0-model-turbo-int8.zip.001` / `.002` / `.003` | `3 × ~260 MiB` | **N 卡高精度可选**：将 3 个分卷放在同一目录，用 Bandizip / WinRAR / 7-Zip 右键 `.001` 解压进 `models\` 文件夹，即可在程序内一键切换 `large-v3-turbo-int8` |

> 首次双击未签名个人 `.exe` 时，若 Windows Defender 弹出 SmartScreen 提示，点「更多信息 → 仍要运行」即可；「本地视频转 SRT」功能需系统 PATH 中安装 `ffmpeg`。

### 方式 B：从源码运行 / 自行打包 `.exe`

**环境要求**：Windows 10 / 11，Python 3.10–3.12（可选 NVIDIA 独显 CUDA 加速，无独显自动降级 CPU `int8`）。

#### 1. 安装依赖
```powershell
.\install.ps1
# 或手动安装
pip install -r requirements.txt
```

#### 2. 准备本地模型与词库
- **主语音模型（放进 `models/`）**：有独显推荐 `large-v3-turbo`，轻薄本/纯 CPU 推荐 `small`。可用内置脚本将本地 FP16 模型离线量化砍半体积（冷启动提速 ~3×）：
  ```powershell
  python quantize_model.py models\large-v3-turbo models\large-v3-turbo-int8
  ```
- **一键配齐 `(BGM)` 音乐拦截 + 本地实时说话人分离（~34 MiB，推荐）**：
  ```powershell
  python fetch_aux_models.py     # 自动下载并校验 CAM++ 与 CED-tiny 至 models\aux_models\（支持镜像回退）
  ```
- **离线点词词库（可选，~11 MiB，基于 MIT 协议 ECDICT）**：
  ```powershell
  python build_dict.py           # 生成 data\dict.db（4.3 万词条 + 3.5 万词形还原）
  ```
  > 注：若暂不运行后两步，程序也会自动优雅降级，不影响核心实时字幕功能。

#### 3. 启动或自行打包绿包
```powershell
copy config.example.json config.json
python app.py                              # 系统声实时字幕（或双击 launch.vbs 无黑框启动）
python app.py --mic                        # 麦克风模式
python app.py --list                       # 列出音频设备
python app.py --file "D:\videos\demo.mp4"  # 命令行生成离线 beam=5 高精度 .en.srt
python build_exe.py                        # 可选：使用 PyInstaller 生成 Lite / Full 绿包 zip
```

---

## 核心特性

- **跨进程 WASAPI 捕获 + 1 秒设备热切换**（`audio.py` / `audio_worker.py`）：音频捕获独立子进程运行，彻底隔离 Qt 与 Windows COM 冲突；无缓冲管道按完整帧 `_read_exact` 读取，插拔外置声卡或切换蓝牙耳机 1 秒内无感续接，退出不留孤儿进程。
- **Silero VAD v6 + LocalAgreement-2 流式稳定引擎**（`vad.py` / `streaming.py` / `engine.py`）：词级时间戳前缀锁定（已确认纯白 + 待稳定淡蓝），词边界动态裁剪防 6s 硬劈；内置**句尾 DTW 零时长堆积幻觉切除**（`strip_tail_hallucinations`）与动态 `max_new_tokens` 上限，解决短句停顿处贪婪复读死循环。
- **纯本地 `(BGM)` 音乐/伴唱拦截与实时说话人分离**（`audio_scene.py` / `diarization.py`，纯 CPU ONNX、零显存占用）：
  - **CED-tiny INT8（`5.85 MiB`, `~7 ms`）**：纯音乐与带歌词强伴唱拦截并柔和显示 `(BGM)`，同时保留背景配乐下的正常解说与枪火实况；
  - **3D-Speaker CAM++（`28.2 MiB`, `~25 ms`）**：纯 NumPy Kaldi Fbank + 流式余弦聚类，单人保持无标极简界面，多人自动以柔和配色标出 `[S1]` / `[S2]` / `[S3]`，右键支持一键重置编号或单独屏蔽指定说话人。
- **离线点词词卡与模块化主控中心**（`wordcard.py` / `vocab.py` / `ui/`）：单击字幕词弹离线词卡（>5px 拖动自动切为移动窗防误触），支持生词收藏/导出 CSV & Anki、字幕历史检索、本地视频离线转 SRT，全局热键冲突启动时主动提示。

---

## 界面预览

| 实时监控与性能仪表盘 | 生词本与笔记详情 |
|---|---|
| ![实时监控](docs/screenshots/02_dashboard.png) | ![生词本](docs/screenshots/04_vocab.png) |

| 字幕历史检索与导出 | 本地视频离线转 SRT |
|---|---|
| ![字幕历史](docs/screenshots/03_history.png) | ![视频转SRT](docs/screenshots/05_file_srt.png) |

---

## 系统架构

```mermaid
flowchart LR
    A["Windows WASAPI<br/>系统环回 / 麦克风"] -->|"audio_worker.py<br/>独立子进程 + 1s热切换"| B["audio.py<br/>_read_exact 完整帧管道"]
    B -->|"16kHz float32 PCM"| C["vad.py<br/>Silero VAD v6 (ONNX)"]
    C -->|"音频块 / 候选语段"| D["audio_scene.py + diarization.py<br/>CED-tiny (BGM) · CAM++ (S1/S2)"]
    D -->|"真实对话语段"| E["engine.py + streaming.py<br/>Whisper (INT8) + LocalAgreement-2"]
    E -->|"confirmed / pending / final / bgm"| F["overlay.py + wordcard.py<br/>悬浮字幕窗与离线词卡"]
    E -->|"自动归档"| G["vocab.py<br/>SQLite (dict.db + study.db)"]
    E --> H["ui/ + Tray<br/>模块化主控中心"]
    G <--> H
```

---

## 核心实测摘要

测试模型：`large-v3-turbo-int8`（流式 `beam=1` vs 同模型离线 `beam=5`），全部数据均可用 `bench_real.py` 复现。

| 测试维度 | 旧版 `EnergyVAD(6s) + legacy` | **新版 `SileroVAD + LocalAgreement-2`** | 离线 `beam=5` / 备注 |
|---|---:|---:|---|
| **演讲 / 朗读类 6 组真 WER**（282.6s, 562 词，含 JFK 登月 / MLK） | `8.72%` (49) | **`3.38%`** (19，**-61.2%**) | 离线 `1.78%`（清晰单人分布） |
| **印度 IIT 重口音网课真 WER**（60s, 128 词人工真值） | `43.75%` (56) | **`7.81%`** / **`5.47%`** (`560ms` 预设) | 离线 `9.38%`（零时长过滤除死循环） |
| **多人快嘴圆桌 1.0× / 1.5× 真 WER**（251 / 376 WPM 人工真值） | `11.55%` / `22.71%` | **`8.76%`** / **`17.53%`** | 离线 `7.97%` / `22.31%` |
| **游戏炮火实况 ΔWER**（BF4 1× / 1.5× 285 WPM / CoD 丧尸） | `11.05%` / `11.05%` / `10.22%` | **`2.63%`** / **`3.16%`** / **`7.30%`** | 极端 AM 短波为失效边界 (`39.2%`) |
| **纯音乐 / 强伴唱 `(BGM)` & 3 人交替说话人分离** | 无此能力 | **演唱 `0` 漏词 / 40% 钢琴解说 `0` 误杀 / 3 人 `9/9`** | 纯 CPU ONNX，零额外显存 |
| **模型离线再量化**（FP16 → `int8_float16`） | `1,618 MB` / 冷启 `3.45s` | **`814 MB` (-49.7%) / 冷启 `1.03s`** | 5/5 测试文本一致 |

👉 **[查看完整 13 组实测数据、误差拆解与 `hotwords` 消融反例 →](docs/BENCHMARKS.md)**

```powershell
python bench_real.py --self-test-scene            # 零素材自检 (BGM) 抗误报与 CAM++ 延迟
python bench_real.py --record 30 --fast           # 直接录 30s 本机正在播放的视频并自动评测
python bench_real.py path/to/video.mp4 --scene    # 输出任意视频的 (BGM) 与 [S1]/[S2] 时间线
python bench_real.py --speakers a.wav b.wav c.wav # 复现多人交替说话人分离准确率
```

---

## 快捷键与已知局限

| 快捷键 | 功能 |
|---|---|
| `Ctrl + Alt + O` | 打开 / 激活主控面板（已避开 `Ctrl+Alt+D` 冲突） |
| `Ctrl + Alt + S` / `P` / `M` | 显隐字幕 / 点击穿透 / 切换系统声与麦克风 |
| `Ctrl + Alt + + / -` / `Q` | 调字号 / 彻底退出（热键被占用时启动会主动提示） |

**已知局限与边界**：
- **仅支持 Windows 10/11**（WASAPI 环回与 Win32 API；Releases 提供免 Python 绿色 `.exe`，源码运行需 Python 3.10–3.12）。
- **同毫秒完全重叠说话 / 同室相近音色**：实时说话人分离为语段级声纹聚类，并非波形级源分离；同毫秒抢话仍会混句。
- **有意不做双语整句翻译**：专注纯英文精听与点词查词。
- **极端低信噪比 / 蓝牙 HFP / 独占全屏**：AM 短波等音频超出底层 Whisper 声学上限；蓝牙切 `--mic` 会进入 Hands-Free 通话档；独占全屏游戏需改无边框窗口化。

---

## 项目目录结构

| 路径 | 说明 |
|---|---|
| `app.py` / `launch.vbs` / `start.bat` | 主入口、单实例锁、系统托盘、全局热键与无黑框启动脚本 |
| `audio.py` / `audio_worker.py` | 跨进程 WASAPI 捕获、`_read_exact` 完整帧读取与 1s 设备热切换 |
| `vad.py` / `streaming.py` / `engine.py` | `SileroVAD` v6、`LocalAgreement-2`、句尾零时长幻觉切除与 Whisper 调度 |
| `audio_scene.py` / `diarization.py` | 纯本地 CED-tiny `(BGM)` 识别与 CAM++ 实时说话人分离 |
| `fetch_aux_models.py` / `quantize_model.py` / `build_exe.py` | 辅助 ONNX 模型一键拉取、离线 `int8_float16` 再量化与 PyInstaller 绿包构建 |
| `vocab.py` / `build_dict.py` / `wordcard.py` | 离线 ECDICT 词库编译、生词本、历史存储与无边框离线词卡 |
| `overlay.py` / `ui/` / `assets/` | 悬浮字幕窗、模块化主控中心与专属多分辨率应用图标 |
| `filemode.py` / `hotkeys.py` / `bench_real.py` | 本地视频转 SRT、Win32 热键与全功能复现评测脚本 |
| `config.py` / `config.example.json` | 配置读写与本地模型自动扫描 |

---

## 致谢与许可

- [OpenAI Whisper](https://github.com/openai/whisper)、[faster-whisper](https://github.com/SYSTRAN/faster-whisper)、[CTranslate2](https://github.com/OpenNMT/CTranslate2)、[Silero VAD](https://github.com/snakers4/silero-vad)
- [3D-Speaker (CAM++)](https://github.com/modelscope/3D-Speaker)、[CED Audio Tagging](https://github.com/RicherMans/CED)、[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
- [UFAL whisper_streaming](https://github.com/ufal/whisper_streaming) (Macháček et al., IJCNLP-AACL 2023)、[ECDICT](https://github.com/skywind3000/ECDICT) (MIT)

本项目采用 [MIT License](LICENSE) 开源许可。
