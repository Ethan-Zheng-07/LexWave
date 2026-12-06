"""文件模式：本地视频/音频 -> 英文 SRT（同时支持命令行与主控面板图形界面）。"""
import os
import subprocess
import tempfile

from config import resolve_model


def srt_time(t):
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60.0
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def extract_audio(path, sr=16000):
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    cmd = ["ffmpeg", "-y", "-i", path, "-vn", "-ac", "1", "-ar", str(sr),
           "-f", "wav", tmp]
    creationflags = 0x08000000 if os.name == "nt" else 0
    try:
        r = subprocess.run(cmd, capture_output=True, creationflags=creationflags)
    except FileNotFoundError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError("未找到 ffmpeg，请先安装 ffmpeg 并加入系统 PATH。")
    if r.returncode != 0:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError("ffmpeg 抽取音频失败: " + r.stderr.decode("utf-8", "ignore")[-400:])
    return tmp


def write_srt(segments, out_path):
    lines = []
    for i, (start, end, text) in enumerate(segments, 1):
        lines.append(f"{i}\n{srt_time(start)} --> {srt_time(end)}\n{text}\n")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    return out_path


def run_file_mode(cfg, path, out="", beam_size=5, on_status=None,
                  on_segment=None, on_progress=None, cancel_event=None):
    """将本地视频/音频文件转写为英文 SRT，返回 (out_path, count)。"""
    from engine import create_whisper_model

    def _status(msg):
        if on_status:
            on_status(msg)
        else:
            print(msg)

    if not os.path.exists(path):
        raise FileNotFoundError(f"文件不存在: {path}")

    _status(f"[file] 抽取音频: {os.path.basename(path)}")
    tmp = extract_audio(path)
    out_segs = []
    try:
        if cancel_event is not None and cancel_event.is_set():
            return "", 0
        _status(f"[file] 加载模型: {cfg.get('model')} ({cfg.get('device')}/{cfg.get('compute_type')})")
        model, actual_dev, actual_ct = create_whisper_model(
            resolve_model(cfg.get("model", "small")),
            device=cfg.get("device", "cuda"),
            compute_type=cfg.get("compute_type", "int8_float16"),
            cpu_threads=cfg.get("cpu_threads", 6),
        )
        _status(f"[file] 转写中… ({actual_dev}/{actual_ct}, beam={beam_size})")
        lang = cfg.get("language", "en")
        hotwords = " ".join((cfg.get("hotwords") or "").split()) or None
        segs, info = model.transcribe(
            tmp,
            language=None if lang == "auto" else lang,
            task=cfg.get("task", "transcribe"),
            beam_size=int(beam_size),
            vad_filter=True,
            condition_on_previous_text=False,
            hotwords=hotwords,
        )
        total_dur = float(getattr(info, "duration", 0.0) or 0.0)
        for s in segs:
            if cancel_event is not None and cancel_event.is_set():
                _status("[file] 已取消转写")
                return "", 0
            text = " ".join((s.text or "").split())
            if text:
                out_segs.append((s.start, s.end, text))
                if on_segment:
                    on_segment(s.start, s.end, text)
                else:
                    print(f"  {srt_time(s.start)}  {text}")
            if on_progress and total_dur > 0:
                pct = max(0, min(99, int(s.end / total_dur * 100)))
                on_progress(pct)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass

    if not out_segs:
        _status("[file] 没有识别到语音")
        return "", 0

    if not out:
        base, _ext = os.path.splitext(path)
        out = base + ".en.srt"
    write_srt(out_segs, out)
    if on_progress:
        on_progress(100)
    _status(f"[file] 写出完成: {out} ({len(out_segs)} 条)")
    return out, len(out_segs)
