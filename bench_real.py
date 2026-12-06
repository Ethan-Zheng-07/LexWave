"""真实人声与场景评测脚本：对比离线 beam=5 上限与流式引擎的 WER / ΔWER、延迟、
以及纯本地 (BGM) 音乐/伴唱拦截与实时说话人分离（CAM++ Diarization）效果。

用法：
  python bench_real.py path/to/speech.wav --fast --ref "reference transcript..."
  python bench_real.py path/to/video.mp4 --fast --speed 1.5       # 1.5x 倍速快语速压测
  python bench_real.py --record 30 --fast                         # 录制 30s 系统播放声音并立即评测
  python bench_real.py --self-test-scene                          # 零素材验证 (BGM) 与说话人模型就绪
  python bench_real.py path/to/video.mp4 --scene                  # 输出 (BGM) 拦截与 S1/S2 说话人时间线
  python bench_real.py --speakers spk1.wav spk2.wav spk3.wav      # 复现多人交替说话人分离准确率
"""
import argparse
import datetime
import os
import queue
import re
import shutil
import subprocess
import tempfile
import time
import wave

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import config as cfgmod
from audio import AudioCapture
from engine import StreamWorker, WhisperEngine, split_sentences
from streaming import LocalAgreementBuffer
from vad import EnergyVAD, SileroVAD

_WORD_RE = re.compile(r"[a-z0-9']+")


def tokenize_wer(text):
    return _WORD_RE.findall((text or "").lower().replace("-", " "))


def word_error_rate(ref_text, hyp_text):
    ref = tokenize_wer(ref_text)
    hyp = tokenize_wer(hyp_text)
    if not ref:
        return 0.0, 0, 0
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    dist = dp[-1][-1]
    return dist / len(ref), dist, len(ref)


def load_audio_16k(path, speed=1.0):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav" and abs(speed - 1.0) < 1e-3:
        with wave.open(path, "rb") as w:
            rate, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            if sw == 2 and rate == 16000:
                a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    a = a.reshape(-1, ch).mean(axis=1)
                return a
            if sw == 2 and not shutil.which("ffmpeg"):
                a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    a = a.reshape(-1, ch).mean(axis=1)
                idx = np.linspace(0, len(a) - 1, int(len(a) * 16000 / rate)).astype(np.int64)
                return a[idx]
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        cmd = ["ffmpeg", "-y", "-i", path, "-vn"]
        if abs(speed - 1.0) >= 1e-3:
            # ffmpeg atempo 单级支持 [0.5, 2.0]，超出时自动串联
            rem = float(speed)
            filters = []
            while rem > 2.0:
                filters.append("atempo=2.0")
                rem /= 2.0
            while rem < 0.5:
                filters.append("atempo=0.5")
                rem /= 0.5
            filters.append(f"atempo={rem:.4f}")
            cmd += ["-af", ",".join(filters)]
        cmd += ["-ac", "1", "-ar", "16000", "-f", "wav", tmp]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg 解码失败: " + r.stderr.decode("utf-8", "ignore")[-300:])
        return load_audio_16k(tmp, speed=1.0)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def save_wav_16k(path, audio):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


def record_live_audio(seconds, kind="system", device_id=None):
    """复用项目 WASAPI 跨进程捕获模块录制指定秒数的真实音频（16kHz float32）。"""
    q = queue.Queue(maxsize=120)
    cap = AudioCapture(q, kind=kind, device_id=device_id, sr=16000, block_ms=100)
    cap.start()
    target_samples = int(max(1.0, float(seconds)) * 16000)
    chunks = []
    got = 0
    t0 = time.monotonic()
    print(f"正在录制 {seconds:.1f}s ({'系统声音/环回' if kind == 'system' else '麦克风'})... 请直接播放英文视频")
    try:
        while got < target_samples and (time.monotonic() - t0) < (seconds + 8.0):
            try:
                c = q.get(timeout=0.5)
            except queue.Empty:
                continue
            chunks.append(c)
            got += len(c)
            sec_done = min(seconds, got / 16000.0)
            rms = float(np.sqrt(np.mean(c * c)))
            bars = "#" * min(20, int(rms * 180))
            print(f"\r  进度: {sec_done:5.1f}s / {seconds:5.1f}s | 电平: [{bars:<20}] {rms:.4f}", end="", flush=True)
    finally:
        print()
        cap.stop()
        cap.join(timeout=2.0)
    if not chunks:
        raise RuntimeError(f"未能采集到音频数据：{cap.error or '请确认播放设备处于活动状态'}")
    audio = np.concatenate(chunks)[:target_samples].astype(np.float32)
    return audio


def mix_bgm(audio, level=0.2):
    if level <= 0:
        return audio
    rng = np.random.default_rng(7)
    t = np.arange(len(audio), dtype=np.float32) / 16000.0
    bgm = (
        0.40 * np.sin(2 * np.pi * 196.0 * t)
        + 0.30 * np.sin(2 * np.pi * 246.94 * t)
        + 0.25 * np.sin(2 * np.pi * 293.66 * t)
        + 0.08 * rng.standard_normal(len(t))
    ).astype(np.float32)
    rms_speech = float(np.sqrt(np.mean(audio * audio)) + 1e-6)
    rms_bgm = float(np.sqrt(np.mean(bgm * bgm)) + 1e-6)
    scaled = bgm * (rms_speech * level / rms_bgm)
    return np.clip(audio + scaled, -1.0, 1.0).astype(np.float32)


def run_mode(audio, cfg_overrides, pace_s=0.09):
    cfg = cfgmod.load_config()
    cfg.update(cfg_overrides)
    msgs = []
    sw = StreamWorker(cfg, lane="system", emit=msgs.append)
    sw.start()
    while not any(m.get("type") == "state" and m.get("state") == "ready" for m in msgs):
        time.sleep(0.05)

    # 末尾补 0.8s 静音确保收尾
    padded = np.concatenate([audio, np.zeros(int(0.8 * 16000), dtype=np.float32)])
    for i in range(0, len(padded), 1600):
        sw.audio_q.put(padded[i:i + 1600])
        time.sleep(pace_s)
    time.sleep(0.6)
    sw.stop()
    sw.join(timeout=3.0)

    finals = [m["text"] for m in msgs if m.get("type") == "final"]
    previews = [m for m in msgs if m.get("type") == "preview" and (m.get("confirmed") or m.get("pending"))]
    rtfs = [m["metrics"]["rtf"] for m in msgs if isinstance(m.get("metrics"), dict)]
    infers = [m["metrics"]["infer_ms"] for m in msgs if isinstance(m.get("metrics"), dict)]
    return {
        "finals": finals,
        "joined": " ".join(finals).strip(),
        "previews": len(previews),
        "avg_rtf": sum(rtfs) / max(1, len(rtfs)),
        "avg_infer_ms": sum(infers) / max(1, len(infers)),
    }


def run_mode_fast(audio, eng, vad_mode, streaming_mode, max_seg_s, end_sil_ms=380, partial_s=0.35):
    """确定性虚拟时钟流式仿真（无需实时等待，与实时流走完全相同的 VAD + LocalAgreement 路径）。"""
    if vad_mode == "silero":
        vad = SileroVAD(threshold=0.45, min_speech_ms=160, end_silence_ms=end_sil_ms, max_segment_seconds=max_seg_s)
    else:
        vad = EnergyVAD(min_speech_ms=160, end_silence_ms=end_sil_ms, max_segment_seconds=max_seg_s)
    la = LocalAgreementBuffer(sr=16000, tail_guard_s=0.25, trim_threshold_s=7.5)
    finals, infer_times, audio_secs = [], [], []
    previews = 0
    t_sim, last_p_t, last_p_s = 0.0, -9.0, 0

    def handle_final(seg):
        nonlocal last_p_s
        last_p_s = 0
        if seg is None or len(seg) < int(0.45 * 16000) or float(np.max(np.abs(seg))) < 5e-4:
            la.reset_utterance()
            return
        use_la = (streaming_mode == "local_agreement")
        if use_la and la.buffer_offset_s > 0 and len(seg) < int(1.5 * 16000) and not vad.has_speech(seg):
            la.reset_utterance()
            return
        t0 = time.perf_counter()
        text, lp, nsp, items = eng.transcribe(seg, beam_size=1, word_timestamps=use_la)
        infer_times.append(time.perf_counter() - t0)
        audio_secs.append(len(seg) / 16000.0)
        if not text or (lp < -1.3 and nsp > 0.7):
            la.reset_utterance()
            return
        if use_la:
            ws = [w for it in items for w in (it.get("words") or [])]
            if ws:
                text, _ = la.finalize_words(ws)
            else:
                la.reset_utterance()
            if text:
                finals.extend(split_sentences(text) or [text])
        else:
            sents = [s for it in items for s in split_sentences(it["text"])] or [text]
            finals.extend(sents)

    padded = np.concatenate([audio, np.zeros(int(0.8 * 16000), dtype=np.float32)])
    for i in range(0, len(padded), 1600):
        chunk = padded[i:i + 1600]
        t_sim += len(chunk) / 16000.0
        for ev in vad.feed(chunk):
            if ev == "start":
                la.reset_utterance()
                last_p_t, last_p_s = -9.0, 0
            elif isinstance(ev, tuple) and ev[0] == "end":
                handle_final(ev[1])
        if vad.speech_active and (t_sim - last_p_t) >= partial_s and vad.seg_samples > last_p_s:
            seg = vad.current_segment()
            if seg is not None and len(seg) >= int(0.8 * 16000):
                last_p_t, last_p_s = t_sim, vad.seg_samples
                previews += 1
                if streaming_mode == "local_agreement":
                    t0 = time.perf_counter()
                    text, lp, nsp, items = eng.transcribe(seg, beam_size=1, word_timestamps=True)
                    infer_times.append(time.perf_counter() - t0)
                    audio_secs.append(len(seg) / 16000.0)
                    if text and not (lp < -1.2 and nsp > 0.6):
                        ws = [w for it in items for w in (it.get("words") or [])]
                        if ws:
                            res = la.update(ws, len(seg) / 16000.0)
                            if res.trim_samples > 0 and res.emitted_finals:
                                actual = vad.trim_front(res.trim_samples)
                                la.notify_trimmed(actual)
                                last_p_s = vad.seg_samples
                                finals.extend(res.emitted_finals)
                else:
                    win = seg[-int(6.0 * 16000):]
                    t0 = time.perf_counter()
                    eng.transcribe(win, beam_size=1, word_timestamps=False)
                    infer_times.append(time.perf_counter() - t0)
                    audio_secs.append(len(win) / 16000.0)
    for ev in vad.flush():
        if isinstance(ev, tuple) and ev[0] == "end":
            handle_final(ev[1])

    return {
        "finals": finals,
        "joined": " ".join(finals).strip(),
        "previews": previews,
        "avg_rtf": sum(infer_times) / max(0.01, sum(audio_secs)),
        "avg_infer_ms": (sum(infer_times) / max(1, len(infer_times))) * 1000.0,
    }


def run_self_test_scene():
    """零外部素材自检：验证 SileroVAD、CED-tiny (BGM) 分类抗误报与 CAM++ 声纹推理延迟。"""
    from audio_scene import AudioSceneClassifier
    from diarization import SpeakerEmbedder

    clf = AudioSceneClassifier()
    emb = SpeakerEmbedder()
    print(f"[Aux Models] CED-tiny (BGM/Singing): {clf.available} | CAM++ (Diarization): {emb.available}")
    if not clf.available or not emb.available:
        print("提示：请先运行 `python fetch_aux_models.py` 下载辅助 ONNX 模型（~34 MiB）。")
        return

    sr = 16000
    t = np.arange(4 * sr, dtype=np.float32) / sr
    rng = np.random.default_rng(7)
    chord_bgm = (
        (0.30 * np.sin(2 * np.pi * 261.63 * t)
         + 0.25 * np.sin(2 * np.pi * 329.63 * t)
         + 0.20 * np.sin(2 * np.pi * 392.00 * t)
         + 0.15 * np.sin(2 * np.pi * 523.25 * t))
        * (0.6 + 0.4 * np.sin(2 * np.pi * 2.0 * t))
    ).astype(np.float32)
    white_noise = (0.05 * rng.standard_normal(4 * sr)).astype(np.float32)
    hum_60hz = (0.05 * np.sin(2 * np.pi * 60.0 * t)).astype(np.float32)

    print("\n[Scene Self-Test (4.0s synthetic signals)]")
    for label, sig, expect_bgm in [
        ("Harmonic Chord BGM", chord_bgm, True),
        ("White Static Noise", white_noise, False),
        ("60Hz AC Hum", hum_60hz, False),
    ]:
        vad = SileroVAD(threshold=0.45, min_speech_ms=160, end_silence_ms=380)
        vad_hits = 0
        for i in range(0, len(sig), 1600):
            for ev in vad.feed(sig[i:i + 1600]):
                if ev == "start":
                    vad_hits += 1
        t0 = time.perf_counter()
        res = clf.classify(sig)
        ms = (time.perf_counter() - t0) * 1000.0
        ok = (res.is_bgm == expect_bgm) and (vad_hits == 0)
        print(
            f"  {'PASS' if ok else 'FAIL'} | {label:<20} | SileroVAD_triggers={vad_hits} | "
            f"speech={res.speech_prob:.2f} music={res.music_prob:.2f} is_bgm={res.is_bgm} ({ms:.1f}ms)"
        )

    t0 = time.perf_counter()
    v = emb.embed(chord_bgm)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[CAM++ Embedder Latency] dim={len(v) if v is not None else 0}, 4.0s audio -> {ms:.1f}ms (CPU)")


def run_scene_timeline(audio, label_name, end_sil_ms=380):
    """输出任意音频的实时 (BGM) 识别、唱词拦截与 CAM++ 说话人 [S1]/[S2] 时间线。"""
    from audio_scene import AudioSceneClassifier, StreamingBGMMonitor
    from diarization import OnlineDiarizer

    clf = AudioSceneClassifier()
    mon = StreamingBGMMonitor(clf)
    diar = OnlineDiarizer()
    print(f"Scene & Diarization timeline: {label_name} ({len(audio)/16000:.2f}s) | CED={clf.available} CAM++={diar.available}")
    if not clf.available and not diar.available:
        print("提示：请先运行 `python fetch_aux_models.py` 下载辅助 ONNX 模型。")
        return

    vad = SileroVAD(threshold=0.45, min_speech_ms=160, end_silence_ms=end_sil_ms, max_segment_seconds=18)
    padded = np.concatenate([audio, np.zeros(int(0.8 * 16000), dtype=np.float32)])
    t_cur = 0.0
    bgm_events = suppressed = speech_segs = 0
    speakers = []
    for i in range(0, len(padded), 1600):
        c = padded[i:i + 1600]
        t_cur += len(c) / 16000.0
        if clf.available:
            mon.push(c)
        for ev in vad.feed(c):
            if isinstance(ev, tuple) and ev[0] == "end":
                seg = ev[1]
                dur = len(seg) / 16000.0
                is_bgm, sc = mon.check_segment(seg) if clf.available else (False, None)
                if is_bgm:
                    suppressed += 1
                    bgm_events += 1
                    print(f"  {t_cur:6.2f}s | (BGM)  [suppressed singing/music dur={dur:.2f}s, mu={sc.music_prob:.2f}, sp={sc.speech_prob:.2f}]")
                else:
                    mon.notify_speech()
                    speech_segs += 1
                    sp, sim = diar.identify(seg) if diar.available else ("", 0.0)
                    if sp:
                        speakers.append(sp)
                    print(f"  {t_cur:6.2f}s | [{sp or '--':>2}]   speech dur={dur:.2f}s (sim={sim:.2f})")
        if not vad.speech_active and clf.available:
            flip = mon.poll_idle()
            if flip is True:
                bgm_events += 1
                print(f"  {t_cur:6.2f}s | (BGM)  [idle music detected]")
            elif flip is False:
                print(f"  {t_cur:6.2f}s | (idle) [BGM ended]")
    counts = {k: speakers.count(k) for k in sorted(set(speakers))}
    print(f"\nSummary: speech_segs={speech_segs}, suppressed_as_BGM={suppressed}, bgm_events={bgm_events}, speakers={counts}")


def run_multi_speaker_eval(paths):
    """将多个不同说话人音频按 4.5s 交替拼接为访谈，评估实时流式说话人分离准确率。"""
    from diarization import OnlineDiarizer

    diar = OnlineDiarizer()
    if not diar.available:
        print("提示：请先运行 `python fetch_aux_models.py` 下载 CAM++ 声纹模型。")
        return
    clips = [(os.path.basename(p), load_audio_16k(p)) for p in paths]
    turns = []
    # 每个说话人切 3 段 4.5s 语音，交错排成 3*N 轮对话
    turn_len = int(4.5 * 16000)
    for round_idx in range(3):
        order = range(len(clips)) if round_idx % 2 == 0 else reversed(range(len(clips)))
        for idx in order:
            name, audio = clips[idx]
            start = round_idx * int(6.0 * 16000)
            if start + turn_len <= len(audio):
                turns.append((name, audio[start:start + turn_len]))
            elif len(audio) >= int(2.0 * 16000):
                turns.append((name, audio[:min(len(audio), turn_len)]))

    mapping = {}
    correct = 0
    lat_ms = []
    print(f"[Alternating Multi-Speaker Diarization Eval] {len(clips)} speakers, {len(turns)} turns:")
    for true_name, seg in turns:
        t0 = time.perf_counter()
        pred, sim = diar.identify(seg)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if true_name not in mapping:
            mapping[true_name] = pred
        ok = (mapping[true_name] == pred)
        correct += int(ok)
        print(f"  True={true_name:<26} -> Pred={pred} (sim={sim:.2f}) {'OK' if ok else 'MISS'}")
    acc = correct / max(1, len(turns)) * 100.0
    print(f"\nTurn Accuracy = {correct}/{len(turns)} ({acc:.1f}%) | clusters={diar.speaker_count} | avg_infer={sum(lat_ms)/max(1,len(lat_ms)):.1f}ms")


def main():
    p = argparse.ArgumentParser(description="Benchmark streaming subtitle accuracy, BGM detection, and speaker diarization")
    p.add_argument("audio", nargs="?", default="", help="path to real English audio/video file (omit when using --record)")
    p.add_argument("--record", type=float, default=0.0, help="capture N seconds of live system/mic audio first (e.g. 30)")
    p.add_argument("--record-kind", choices=("system", "mic"), default="system", help="audio source for --record")
    p.add_argument("--save-wav", default="", help="where to save captured WAV when using --record")
    p.add_argument("--ref", default="", help="optional reference transcript text for WER")
    p.add_argument("--ref-file", default="", help="optional UTF-8 file containing reference transcript")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed factor via ffmpeg atempo (e.g. 1.5)")
    p.add_argument("--add-bgm", type=float, default=0.0, help="optional BGM mix ratio (e.g. 0.35)")
    p.add_argument("--end-silence-ms", type=int, default=380, help="VAD end_silence_ms (default 380)")
    p.add_argument("--hotwords", default="", help="optional domain hotwords passed to Whisper (default empty)")
    p.add_argument("--fast", action="store_true", help="use deterministic virtual-clock simulation (faster)")
    p.add_argument("--self-test-scene", action="store_true", help="zero-asset self-test for (BGM) & CAM++ diarization")
    p.add_argument("--scene", action="store_true", help="run BGM + speaker diarization timeline only (fast, no Whisper)")
    p.add_argument("--speakers", nargs="+", default=None, help="evaluate alternating multi-speaker accuracy across 2+ audio files")
    args = p.parse_args()

    if args.self_test_scene:
        run_self_test_scene()
        return

    if args.speakers:
        if len(args.speakers) < 2:
            p.error("--speakers 至少需要 2 个不同说话人的音频文件")
        run_multi_speaker_eval(args.speakers)
        return

    if not args.audio and args.record <= 0:
        p.error("请提供音频/视频路径，或使用 --record <秒数> / --self-test-scene / --speakers")

    if args.record > 0:
        audio = record_live_audio(args.record, kind=args.record_kind)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        wav_out = args.save_wav or os.path.join("_dev", "recorded", f"live_{args.record_kind}_{ts}.wav")
        save_wav_16k(wav_out, audio)
        label_name = wav_out
        print(f"已保存录音: {wav_out}")
        if abs(args.speed - 1.0) >= 1e-3:
            audio = load_audio_16k(wav_out, speed=args.speed)
    else:
        audio = load_audio_16k(args.audio, speed=args.speed)
        label_name = os.path.basename(args.audio)

    if args.add_bgm > 0:
        audio = mix_bgm(audio, args.add_bgm)

    if args.scene:
        run_scene_timeline(audio, label_name, end_sil_ms=args.end_silence_ms)
        return

    ref_text = args.ref
    if args.ref_file and not ref_text:
        with open(args.ref_file, "r", encoding="utf-8") as f:
            ref_text = f.read().strip()

    print(
        f"Audio: {label_name} | duration={len(audio)/16000:.2f}s | speed={args.speed:.2f}x | "
        f"bgm_ratio={args.add_bgm} | end_sil={args.end_silence_ms}ms"
    )

    cfg = cfgmod.load_config()
    eng = WhisperEngine(
        cfgmod.resolve_model(cfg.get("model", "small")),
        device=cfg.get("device", "cuda"),
        compute_type=cfg.get("compute_type", "int8_float16"),
        cpu_threads=cfg.get("cpu_threads", 6),
        language="en",
        hotwords=args.hotwords,
    )

    segs, _ = eng.model.transcribe(
        audio, language="en", beam_size=5, vad_filter=True,
        condition_on_previous_text=False, hotwords=(args.hotwords.strip() or None),
    )
    off_txt = " ".join(s.text.strip() for s in segs).strip()
    off_wer = None
    if ref_text:
        off_wer, ed_o, nref = word_error_rate(ref_text, off_txt)
        print(f"\n[Offline ceiling (beam=5, vad_filter=True)] WER = {off_wer*100:.2f}% (edits={ed_o}/{nref})")
    else:
        print(f"\n[Offline ceiling (beam=5, vad_filter=True)] ({len(tokenize_wer(off_txt))} words — used as pseudo-reference)")
    print(f"  {off_txt}")

    configs = [
        ("EnergyVAD(6s) + legacy", "energy", "legacy", 6),
        ("SileroVAD + LocalAgreement-2", "silero", "local_agreement", 18),
    ]
    for label, vmode, smode, max_s in configs:
        if args.fast:
            res = run_mode_fast(audio, eng, vmode, smode, max_s, end_sil_ms=args.end_silence_ms)
        else:
            res = run_mode(
                audio,
                {
                    "vad_mode": vmode,
                    "streaming_mode": smode,
                    "max_segment_seconds": max_s,
                    "end_silence_ms": args.end_silence_ms,
                    "hotwords": args.hotwords,
                },
            )
        print(f"\n[{label}]")
        print(f"  finals={len(res['finals'])}, previews={res['previews']}, avg_infer={res['avg_infer_ms']:.1f}ms, avg_RTF={res['avg_rtf']:.3f}")
        for idx, line in enumerate(res["finals"], 1):
            print(f"    {idx}. {line}")
        if ref_text:
            wer, dist, nref = word_error_rate(ref_text, res["joined"])
            delta = (wer - off_wer) * 100.0
            print(f"  WER = {wer*100:.2f}% (edits={dist}/{nref}) | ΔWER vs offline = {delta:+.2f}%")
        else:
            dwer, dist, nref = word_error_rate(off_txt, res["joined"])
            print(f"  Streaming divergence vs offline beam=5 = {dwer*100:.2f}% (edits={dist}/{nref})")


if __name__ == "__main__":
    main()
