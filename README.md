<p align="center">
  <img src="assets/lexwave.png" width="88" alt="LexWave Logo" />
</p>

<h1 align="center">听澜拾词 · LexWave v2.0</h1>

<p align="center">
  <strong>Windows 纯本地离线实时英文字幕悬浮窗</strong><br/>
  跨进程 WASAPI 音频热切换 · Silero VAD v6 + LocalAgreement-2 · 音乐/强伴唱 <code>(BGM)</code> 识别 · 实时说话人分离 (本地 CAM++) · 离线点词查词 · 本地视频转 SRT
</p>

给 Windows 上任意正在播放的英文视频、网课、直播或会议叠加一层本地离线实时英文字幕——不修改原视频、不依赖平台字幕轨、零云端上传。遇到生词时，直接单击字幕里的英文单词即可弹出离线词卡查看释义与形态还原。

![悬浮字幕与离线词卡](docs/screenshots/01_overlay_wordcard.png)

---

## 核心架构与特性

- **跨进程 WASAPI 音频捕获 + 1 秒设备热切换**（`audio.py` / `audio_worker.py`）
  - 音频捕获运行在独立子进程，彻底隔离 PySide6 主线程与 Windows COM 线程模型冲突；无缓冲管道按完整帧（`_read_exact`）读取，杜绝 `float32` 字节错位。
  - 未固定设备时每秒轮询一次默认音频设备（实测 `0.31 ms` CPU），配合流异常重连与父进程退出断管检测：插拔外置声卡或切换蓝牙耳机 1 秒内无感续接，退出不留孤儿进程。
- **Silero VAD v6 + LocalAgreement-2 流式稳定引擎**（`vad.py` / `streaming.py` / `engine.py`）
  - 复用 `faster-whisper` 内置 `silero_vad_v6.onnx`（1.2 MB，无需 PyTorch），持久化 LSTM 隐状态，有效抑制纯背景音乐误触发。
  - 基于词级时间戳的 LocalAgreement-2 策略：连续两轮一致的前缀词锁定为纯白固定显示，仅末尾待稳定词淡蓝预览；遇到句末标点且后续新词出现（或无标点长独白超阈值）时，在词间静默中点动态裁剪 VAD 前端缓冲，减少长语音截断与重复词。
  - 针对短句停顿处 Whisper 30s 零填充诱发的贪婪续写幻觉，内置 **句尾 DTW 零时长堆积过滤与末端复读循环切除**（`strip_tail_hallucinations`）及动态 `max_new_tokens` 上限，将印度口音网课板书停顿场景的流式偏离误差压降 `71%`。
- **音乐 / 强人声伴唱 `(BGM)` 识别与实时说话人分离（纯本地，无需联网）**（`audio_scene.py` / `diarization.py`）
  - **音频场景监测（CED-tiny INT8, `5.85 MiB` ONNX, CPU `~6–8 ms`）**：纯音乐播放或带歌词强人声伴唱触发 VAD 时，自动拦截歌词幻觉并在悬浮窗柔和显示 `(BGM)`（不写入字幕历史）；同时保留「背景配乐下的正常解说 / 枪火实况」不误杀。
  - **实时说话人分离（3D-Speaker CAM++, `28.2 MiB` ONNX, 本地 CPU `~25 ms`，零额外显存）**：纯 NumPy 80 维 Kaldi Fbank + 流式余弦聚类 + 短语段待确认融合。单人视频自动保持极简无标界面，检测到多人时自动以柔和配色标出 `[S1]` / `[S2]` / `[S3]` 并归档至历史，支持右键一键重置编号或单独屏蔽指定说话人（如干扰声/伴唱声）。
- **轻量离线点词词卡与记录（刻意保持纯英文精听定位，不做整句双语翻译）**（`vocab.py` / `wordcard.py` / `build_dict.py`）
  - 可选运行 `build_dict.py` 将 MIT 协议 ECDICT 编译为 `11 MiB` 的 SQLite 索引词库（42,954 核心词条 + 34,715 词形还原映射，查词均值 `0.32 ms`）。
  - 单击字幕中任意英文单词弹离线词卡（按住拖动 > 5px 自动转为移动窗口，防误触）；可选收藏原句至生词本（支持导出 CSV / Anki），考纲词表高亮默认关闭，按需在设置或右键开启。
- **离线模型再量化 + 硬件自适应**（`quantize_model.py` / `engine.py`）
  - 可将本地 FP16 CTranslate2 Whisper 模型直接离线再量化为 `int8_float16`（体积减少约 50%，冷启动提速约 3×）。
  - 优先 `CUDA (int8_float16)`，若老卡不支持或无 NVIDIA 独显则自动降级至 `CPU (int8)`；支持运行时先释显存再切换模型。
- **系统托盘、模块化主控中心与热键冲突检测**（`ui/` / `hotkeys.py` / `filemode.py`）
  - 提供实时监控、字幕历史、生词本、本地视频转 SRT、参数设置 5 个独立模块标签页；全局热键注册失败时（如被其他桌面软件占用）会在托盘与面板明确提示，不再静默失效。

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
    B -->|"16kHz float32 PCM"| C["vad.py<br/>Silero VAD v6 (ONNX)<br/>双阈值滞回 + trim_front"]
    C -->|"语音段音频"| D["engine.py + streaming.py<br/>Whisper (INT8) + LocalAgreement-2<br/>词边界滑动窗裁剪"]
    D -->|"confirmed / pending / final / metrics"| E["overlay.py<br/>悬浮字幕窗"]
    D -->|"自动归档"| F["vocab.py<br/>SQLite (dict.db + study.db)"]
    E -->|"单击单词"| G["wordcard.py<br/>离线弹窗词卡"]
    G <-->|"查词 / 收藏"| F
    D --> H["ui/ + Tray<br/>模块化主控中心"]
    F <--> H
```

---

## 可复现实测基准

所有流式评测均可通过仓库内置脚本复现：
```powershell
python bench_real.py path/to/video.mp4 --fast [--speed 1.5] [--ref "参考文本"]
python bench_real.py --record 30 --fast   # 直接录制本机正在播放的任意视频 30 秒并自动对比评测
```
测试环境：Windows 11，NVIDIA CUDA GPU / CPU 6 线程，`faster-whisper 1.2.1`，流式模型 `large-v3-turbo-int8`（`beam=1`），对比同模型离线整段非流式 `beam=5` 上限。

> **如何正确解读以下两组评测**：本工具构建的是 Whisper 之上的**流式切段与稳定调度层**，不重新训练底层声学模型。在真实快语速/重口音/强混音视频中，即使离线 `beam=5` 本身的绝对 WER 也常在 8%–15% 甚至更高；因此第 1 组验证引擎在清晰单人语料上能否逼近离线上限，第 2 组则直接检验高压对抗场景下的**流式额外偏离（ΔWER vs 离线 `beam=5`）**、抗死循环能力与真实失效边界。

### 1. 公开演讲 / 朗读 / 独白类素材（共 6 组、282.6 秒、562 词）

> 本组均为单人清晰演讲、朗读或学术独白分布，用于验证基础流式调度层逼近离线 `beam=5` 上限，**不代表**快语速、重口音或强游戏混音场景的绝对准确率。

| 演讲 / 朗读 / 独白测试集 | 时长 / 词数 | 离线 `beam=5` 上限 | 旧版 `EnergyVAD(6s) + legacy` | **新版 `SileroVAD + LocalAgreement-2`** | 流式 RTF |
|---|---:|---:|---:|---:|---:|
| **JFK 1962 *We choose to go to the Moon***（Rice 大学，掌声+室外回声） | `54.6 s` / 117 词 | `2.56%` (3) | `8.55%` (10) | **`2.56%`** (3) | `0.082` |
| **MLK 1963 *I Have a Dream***（林肯纪念堂，欢呼+广场混响） | `83.3 s` / 148 词 | `1.35%` (2) | `4.05%` (6) | **`3.38%`** (5) | `0.070` |
| **Harvard US**（8kHz 窄带电话音质美音，10 句） | `33.6 s` / 80 词 | `3.75%` (3) | `5.00%` (4) | **`5.00%`** (4) | `0.092` |
| **Harvard UK**（8kHz 窄带英音，10 句，`ffmpeg` 重采样） | `40.0 s` / 80 词 | `2.50%` (2) | `13.75%` (11) | **`2.50%`** (2) | `0.081` |
| **Silero 60s Podcast**（学术连续独白，以离线 `beam=5` 为参照） | `60.0 s` / 115 词 | `0.00%` (参照) | `12.17%` (14) | **`4.35%`** (5) | `0.055` |
| **JFK 1961 + 35% BGM**（原始模拟录音叠加合成背景音乐） | `11.0 s` / 22 词 | `0.00%` (0) | `18.18%` (4) | **`0.00%`** (0) | `0.088` |
| **小计 Micro-WER** | **`282.6 s` / 562 词** | **`1.78%`** (10) | **`8.72%`** (49) | **`3.38%`** (19，**-61.2%**) | **`~0.076`** |

> 慢节奏演讲补充：默认 `end_silence_ms=380` 会将演讲家的刻意戏剧停顿拆成较短句；观看慢节奏演讲或网课时可在设置中调至 `500–650 ms`。

### 2. 高压对抗真实场景 —— 人工逐字校对真 WER（核心分布验证）

针对「仅对比离线 `beam=5`（divergence）无法排除离线自身错听」的问题，对**印度重口音技术网课**与**多人快嘴重叠圆桌**两段完整 60 秒原声进行了人工逐字听校（含口头禅、自我重复与插话），并排计算离线 `beam=5`、旧版流式与新版流式的**真实 WER**：

| 高压对抗测试集（人工逐字校对真值） | 时长 / 词数 / 语速 | 离线 `beam=5` 真 WER | 旧版 `EnergyVAD(6s) + legacy` | **新版 `SileroVAD + LocalAgreement-2`** | 流式 RTF |
|---|---:|---:|---:|---:|---:|
| **印度 IIT 教授技术网课**（NPTEL 数值分析，重口音 + 板书停顿，默认 `380ms`） | `60.0 s` / 128 词 / 128 WPM | `9.38%` (12) | `43.75%` (56) | **`7.81%`** (10，**-82.1%**) | `0.092` |
| **印度 IIT 教授技术网课**（切换设置页「慢板书网课预设 `560ms`」） | `60.0 s` / 128 词 / 128 WPM | `9.38%` (12) | `43.75%` (56) | **`5.47%`** (7，**-87.5%**) | `0.072` |
| **Rooster Teeth 多人圆桌 1.0×**（3–4 人重叠插话/笑声/"uh, like"） | `60.0 s` / 251 词 / 251 WPM | `7.97%` (20) | `11.55%` (29) | **`8.76%`** (22，仅比离线多 2 词) | `0.074` |
| **Rooster Teeth 多人圆桌 @ 1.5× 倍速**（极限 `376 WPM` 多人插话） | `40.0 s` / 251 词 / 376 WPM | `22.31%` (56) | `22.71%` (57) | **`17.53%`** (44，**-22.8%**) | `0.095` |

> **真 WER 复盘与实测反例**：
> - **为什么印度网课离线 `beam=5` 反而高达 `9.38%`？** 离线整段在 30 秒切分边界自身重复了一句 `"then one writes this as point"` 与 `"number"`，结尾又多幻觉了 `"going to be the"`；而新版在修复句尾 DTW 零时长堆积幻觉（`strip_tail_hallucinations`，此前该项曾高达 `43.17%`）后，默认 `380ms` 真 WER 为 `7.81%`，切至「慢板书预设 `560ms`」避免把停顿词 `0 to beta` 切碎后进一步降至 **`5.47%`**（其中 2 处仅为 `0→zero`、`raised→raise`）。
> - **多人快嘴圆桌（251 WPM）**：人工逐字真值包含原声口吃（`we just, we just` / `they were, they were`）和重叠插话；离线 `beam=5` 真 WER 为 `7.97%`，新版流式为 `8.76%`（仅多 `0.79%`）；拉到极限 `1.5×`（376 WPM）时离线整段漏掉 34 词（`22.31%`），流式仍保持在 `17.53%`。
> - **`hotwords` 消融反例（实事求是）**：设置页虽提供可选 `hotwords` 输入框（默认留空），但我们在印度网课上实测发现，向 `large-v3-turbo` 填入含数字或常见词组的热词反而会让离线（`9.38% → 11.72%`）与流式（`5.47% → 13.28%`）同时降分；因此**默认留空**，仅建议在出现罕见专有名词/缩写（如 `CUDA`、`PyTorch`）时少量填写。

### 3. 其余对抗场景流式偏离回归（相对离线 `beam=5` 的 `ΔWER`）

| 对抗回归测试集（公开真实音视频截取） | 时长 / 语速 | 参照基准 | 旧版 `EnergyVAD(6s) + legacy` | **新版 `SileroVAD + LocalAgreement-2`** | 流式 RTF |
|---|---:|---:|---:|---:|---:|
| **BF4 游戏实况解说**（枪声/迫击炮爆炸 + 快嘴解说） | `60.0 s` / 190 WPM | 离线 `beam=5` (190 词) | `11.05%` (21) | **`2.63%`** (5，**-76.2%**) | `0.053` |
| **BF4 游戏实况 @ 1.5× 倍速**（极端 `285 WPM` 炮火解说） | `40.0 s` / 285 WPM | 1.0× 离线（1.5× 离线 `3.68%`） | `11.05%` (21) | **`3.16%`** (6，**-71.4%**) | `0.063` |
| **CoD 丧尸模式实况**（丧尸嘶吼/枪声 + 口语俚语即兴吐槽） | `60.0 s` / 137 WPM | 离线 `beam=5` (137 词) | `10.22%` (14) | **`7.30%`** (10，**-28.6%**) | `0.096` |
| **BBC 2014 世界杯 13.66MHz AM 短波**（电离层衰落+球场咆哮，*极限失效边界*） | `60.0 s` / 199 WPM | 离线 `beam=5` 本身已大面积错听 | `40.70%` (81) | **`39.20%`** (78) | `0.055` |

> **明确承认的失效边界**：在 13.66MHz AM 短波体育实况这类极低信噪比 + 重度信道衰落音频上，底层 Whisper 声学模型本身已严重失真（连离线 `beam=5` 都会将人名与解说词错听成乱词），流式调度层无法无中生有。

### 4. 音乐 / 强伴唱 `(BGM)` 拦截与实时说话人分离实测（纯本地 ONNX CPU，零额外显存）

- **纯音乐与强人声伴唱（CED-tiny INT8, `5.85 MiB`, 单次 `~6–8 ms`）**：
  - 真实纯钢琴曲（*Moonlight Sonata*）→ 稳定显示 `(BGM)`，`0` 条误转写；
  - 真实带英文唱词歌曲（*Amazing Grace*，10s 连续演唱）→ 结合 3.5s 滚动上下文滞回，`0` 条歌词漏网，全程保持 `(BGM)`；
  - 真实防误杀压测：**JFK 演讲叠加 40% / 50% 真实钢琴配乐**、**BF4 机枪炮火解说** → `0` 次误判 `(BGM)`，全部对话正常转写；白噪声与 60Hz 交流底噪同样 `0` 误报。
- **实时说话人分离（CAM++ VoxCeleb, `28.2 MiB`, 本地 CPU 单次 `~25 ms`）**：
  - **单人稳定性（防误拆）**：JFK 登月（54.6s, 16 段）、MLK（83.3s, 17 段）、印度 IIT 网课（60s, 24 段）、BF4 实况（60s, 4 段）4 组单人素材均保持 **`100.0%` 单一 `S1`**，零误拆；
  - **3 人交替访谈（9 轮交替：JFK / 印度女教授 / MLK）**：流式余弦聚类命中 **`9/9 (100.0%)`**，准确收敛为 `3` 个簇；
  - **全链路端到端串烧**（`JFK → 钢琴 BGM → 真人唱词歌曲 → 印度教授 → MLK`）：自动输出 `S1 → (BGM) → S2 → S3`，`0` 条唱词漏网。

### 5. VAD 抗 BGM 与合成极限语段补充测试

- **纯 BGM（4.0s 合成和弦+噪声，无人声）**：`EnergyVAD` 误触发整段 `4.0s`；`SileroVAD v6` 误触发 `0` 次（最高概率 `0.072`，每 100ms 块耗时 `0.15 ms`）。
- **合成连续三句（11.94s TTS 音频，句间压缩至 100ms 无停顿）**：`EnergyVAD(6s) + legacy` 在第 6 秒处将 `real-time` 硬劈成两段并重复 `time`；`SileroVAD + LocalAgreement-2` 在标点边界切为 3 段（`avg_RTF = 0.078`）。

### 6. 离线权重再量化对比（FP16 磁盘 vs `int8_float16` 磁盘）

| 模型 | `model.bin` 体积 | 独立进程冷启动加载 | 11.6s 样本推理 (CUDA) | 5 条本地测试 WAV 文本对比 |
|---|---|---|---|---|
| `large-v3-turbo` (FP16) | `1,617.9 MB` | `3.45 s` | `232.4 ms` | 基准 |
| **`large-v3-turbo-int8`** | **`814.1 MB` (-49.7%)** | **`1.03 s` (3.3×)** | **`232.3 ms`** | 5/5 一致 |
| **`small-int8`** | **`244.6 MB` (-49.4%)** | **`0.32 s` (CUDA) / `0.34 s` (CPU)** | `231 ms` (CUDA) / 3×实时 (CPU) | 极接近原版（轻薄本 CPU 可实时运行） |

---

## 快速上手

### 1. 环境要求
- Windows 10 / 11，Python 3.10–3.12
- 可选：NVIDIA 显卡（CUDA 加速）；无独显自动降级 CPU (`int8`)
- 可选：`ffmpeg` 加入 PATH（仅「视频转 SRT」和 `bench_real.py` 解码非 WAV 文件时需要）

### 2. 安装依赖
```powershell
.\install.ps1
# 或手动安装
pip install -r requirements.txt
```

### 3. 准备语音模型（放进 `models/`）
- **主识别模型（必选）**：
  - 有独显推荐 `large-v3-turbo`，可用内置脚本离线量化砍半体积：
    ```powershell
    python quantize_model.py models\large-v3-turbo models\large-v3-turbo-int8
    ```
  - 轻薄本 / 无独显推荐 `small` 或量化后的 `models\small-int8`（约 245 MB）。
- **场景与说话人辅助模型（可选，缺失时程序自动优雅降级，不影响字幕主功能）**：
  - 将以下两枚轻量纯 ONNX 模型放入 `models\aux\`，即可启用纯本地 `(BGM)` 音乐/强伴唱拦截与实时说话人分离（合计 `34.1 MiB`，纯 CPU 推理、零显存占用）：
    - `models\aux\campplus_voxceleb.onnx`（`28.2 MiB`）：[3D-Speaker CAM++ VoxCeleb ONNX](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx)
    - `models\aux\ced_tiny.int8.onnx`（`5.85 MiB`）：从 [sherpa-onnx CED-tiny](https://github.com/k2-fsa/sherpa-onnx/releases/download/audio-tagging-models/sherpa-onnx-ced-tiny-audio-tagging-2024-04-19.tar.bz2) 解压 `model.int8.onnx` 并重命名为 `ced_tiny.int8.onnx`

### 4. 构建离线词库（可选，用于点词查词，约 11 MiB）
```powershell
python build_dict.py
```

### 5. 启动
```powershell
copy config.example.json config.json
python app.py                              # 系统声实时字幕（或直接双击 launch.vbs 无黑框启动）
python app.py --mic                        # 麦克风模式
python app.py --list                       # 列出音频设备
python app.py --file "D:\videos\demo.mp4"  # 命令行生成 .en.srt
```

---

## 快捷键与交互

| 快捷键 | 功能 |
|---|---|
| `Ctrl + Alt + O` | 打开 / 激活主控面板（已避开网易云音乐常用的 `Ctrl+Alt+D`） |
| `Ctrl + Alt + S` | 显示 / 隐藏悬浮字幕窗 |
| `Ctrl + Alt + P` | 点击穿透开关 |
| `Ctrl + Alt + M` | 切换系统声 / 麦克风 |
| `Ctrl + Alt + + / -` | 增大 / 减小字幕字号 |
| `Ctrl + Alt + Q` | 彻底退出 |

> 若某快捷键已被本机其他软件占用，启动时系统托盘与主控面板顶部会给出明确提示，此时仍可直接点击托盘图标或右键字幕窗操作。

---

## 已知局限与边界

- **仅支持 Windows 10/11**（音频环回基于 WASAPI，全局热键与点击穿透基于 Win32 API；运行需本地 Python 3.10–3.12 环境）。
- **同毫秒完全重叠说话 / 同室相近音色**：实时说话人分离属于**语段级声纹聚类**（区分轮流发言者），并非波形级人声分离（Source Separation）；多人完全同时抢话重叠时仍会混句，且同室极相近音色（如两位声线接近的男主播快节奏互相打断）区分难度高于异音色访谈。
- **纯英文精听定位（有意不做整句双语翻译）**：本工具刻意只提供纯英文实时字幕 + 点词离线查中文释义，不支持整句自动机翻。
- **极端低信噪比 / 信道衰落**：如 AM 短波电台等连底层 Whisper 离线 `beam=5` 均大面积失真的极端音频，超出流式调度层可修复范围；离线高精度需求可用「视频转 SRT」整段转写模式（`beam_size=5`）。
- **蓝牙耳机**：请使用 Stereo (A2DP) 播放模式；开启 `--mic` 麦克风模式时 Windows 可能将蓝牙拉入 Hands-Free 通话档导致音质下降。
- **独占全屏游戏/播放器**：部分独占全屏窗口会覆盖普通置顶窗，需改用无边框窗口化。

---

## 项目目录结构

| 路径 | 说明 |
|---|---|
| `app.py` | 主入口、单实例锁、系统托盘、全局热键与事件组装 |
| `audio.py` / `audio_worker.py` | 跨进程 WASAPI 捕获、`_read_exact` 完整帧读取与 1s 设备热切换 |
| `vad.py` | 流式 `SileroVAD` v6 (ONNX) 与 `EnergyVAD` 基线、`trim_front` 滑动裁剪 |
| `audio_scene.py` | 基于 CED-tiny INT8 ONNX 的纯音乐与强人声伴唱 `(BGM)` 实时检测与滞回拦截 |
| `diarization.py` | 基于 3D-Speaker CAM++ ONNX + 纯 NumPy Kaldi Fbank 的本地实时说话人聚类分离 |
| `streaming.py` | `LocalAgreement-2` 词级前缀确认、缩写保护、句尾零时长幻觉过滤与词边界裁切 |
| `engine.py` | Whisper 封装、CUDA→CPU 自动降级、热切模型、热词与场景/说话人调度 |
| `assets/` | 专属多分辨率应用图标（`lexwave.ico`、`lexwave.png`） |
| `vocab.py` / `build_dict.py` | 离线 ECDICT SQLite 词库编译、词形还原、生词本与字幕历史存储 |
| `wordcard.py` | 无边框置顶离线词卡弹窗 |
| `overlay.py` | 悬浮字幕窗、双色预览与点击/拖拽防误触 |
| `ui/` | 模块化主控中心（`theme.py`、`panel.py`、`dashboard_tab.py`、`history_tab.py`、`vocab_tab.py`、`file_tab.py`、`settings_tab.py`） |
| `filemode.py` | 本地媒体离线转 SRT（CLI 与 GUI 共用） |
| `hotkeys.py` | 纯 Win32 API 全局热键与冲突回报 |
| `quantize_model.py` | CTranslate2 Whisper 模型离线 `int8_float16` 再量化工具 |
| `bench_real.py` | 真实音频流式 WER / 延迟 / 抗 BGM 对比评测脚本 |
| `config.py` / `config.example.json` | 配置读写、相对路径解析与本地模型自动扫描 |

---

## 致谢与许可

- 语音识别与推理：[OpenAI Whisper](https://github.com/openai/whisper)、[faster-whisper](https://github.com/SYSTRAN/faster-whisper)、[CTranslate2](https://github.com/OpenNMT/CTranslate2)
- 神经网络 VAD：[Silero VAD](https://github.com/snakers4/silero-vad)
- 声纹分离与音频事件 ONNX：[3D-Speaker (CAM++)](https://github.com/modelscope/3D-Speaker)、[CED Audio Tagging](https://github.com/RicherMans/CED)、[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
- 流式策略参考：[UFAL whisper_streaming](https://github.com/ufal/whisper_streaming) (Macháček et al., IJCNLP-AACL 2023)
- 离线英汉词典数据：[ECDICT](https://github.com/skywind3000/ECDICT) (MIT License)

本项目采用 [MIT License](LICENSE) 开源许可。
