"""配置读写。JSON 一律 UTF-8 无 BOM 写盘。"""
import json
import os
import sys

if getattr(sys, "frozen", False):
    APP_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(APP_DIR, "config.json")

DEFAULTS = {
    "model": "small",
    "device": "cuda",
    "compute_type": "int8_float16",
    "cpu_threads": 6,
    "language": "en",
    "task": "transcribe",
    "show_translation": False,
    "translate_provider": "off",
    "font_size": 30,
    "opacity": 0.55,
    "click_through": False,
    "auto_hide_seconds": 12,
    "max_lines": 2,
    "lane_colors": ["#7fb2ff", "#ffd479", "#8ff0c0", "#ff9ec7", "#c9a6ff"],
    "source_name": "system",
    "input_device": "",
    "mic_device": "",
    "preview_enabled": True,
    "vad_mode": "silero",
    "vad_threshold": 0.45,
    "streaming_mode": "local_agreement",
    "min_speech_ms": 160,
    "end_silence_ms": 380,
    "partial_interval_ms": 350,
    "max_segment_seconds": 18,
    "trim_threshold_seconds": 7.5,
    "bgm_detection": True,
    "diarization": True,
    "diarization_threshold": 0.46,
    "hotwords": "",
    "highlight_level": "off",
}

MODEL_ALIASES = {
    "small": "Systran/faster-whisper-small",
    "small.en": "Systran/faster-whisper-small.en",
    "base": "Systran/faster-whisper-base",
    "medium": "Systran/faster-whisper-medium",
    "medium.en": "Systran/faster-whisper-medium.en",
    "large-v3": "Systran/faster-whisper-large-v3",
    "turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
}


def load_config():
    cfg = dict(DEFAULTS)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
                cfg.update(json.load(f))
        except Exception as e:
            print(f"[config] 读取失败，用默认值: {e}", file=sys.stderr)
    else:
        # 首次无 config.json 时自动优先选用 models/ 目录下已有的本地模型
        local_models = list_local_models()
        if local_models:
            cfg["model"] = local_models[0][1]
    return cfg


def save_config(cfg):
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CONFIG_PATH)


def resolve_model(name):
    """把别名换成本地目录或 HF 仓库名。"""
    name = (name or "small").strip()
    if os.path.isdir(name):
        return name
    rel = os.path.join(APP_DIR, name)
    if os.path.isdir(rel):
        return rel
    return MODEL_ALIASES.get(name, name)


def normalize_model_key(name):
    """把模型配置值归一化，便于比较两个配置是否指向同一模型。"""
    resolved = resolve_model(name)
    if os.path.isdir(resolved):
        return os.path.normcase(os.path.abspath(resolved))
    return resolved.lower()


def list_local_models():
    """扫描 models/ 下所有包含 model.bin 的本地模型目录，返回 [(显示名, 配置值), ...]。"""
    models_dir = os.path.join(APP_DIR, "models")
    items = []
    if os.path.isdir(models_dir):
        for entry in os.listdir(models_dir):
            full = os.path.join(models_dir, entry)
            if os.path.isdir(full) and os.path.isfile(os.path.join(full, "model.bin")):
                items.append((entry, os.path.join("models", entry)))

    def _sort_key(item):
        name = item[0].lower()
        is_int8 = 0 if "int8" in name else 1
        if "turbo" in name:
            tier = 0
        elif "small" in name:
            tier = 1
        elif "medium" in name:
            tier = 2
        elif "large" in name:
            tier = 3
        else:
            tier = 4
        return (is_int8, tier, name)

    items.sort(key=_sort_key)
    return items
