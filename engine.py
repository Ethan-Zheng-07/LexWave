"""Whisper 转写引擎 + 流式会话（预览 / 终稿两态）。"""
import gc
import os
import queue
import re
import sys
import threading
import time

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from faster_whisper import WhisperModel

from audio_scene import AudioSceneClassifier, StreamingBGMMonitor
from diarization import OnlineDiarizer
from streaming import LocalAgreementBuffer, WordToken, join_words, strip_tail_hallucinations
from vad import create_vad

_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def _clean(text):
    return " ".join((text or "").split()).strip()


def split_sentences(text):
    out = []
    for part in _SENT_RE.split((text or "").strip()):
        part = part.strip()
        if part:
            out.append(part)
    return out


def normalize(audio, target_peak=0.7, min_peak=0.02, max_gain=60.0):
    """只放大不衰减，保证低系统音量也能被 Whisper 正常识别。"""
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a
    peak = float(np.max(np.abs(a))) + 1e-9
    gain = min(max_gain, target_peak / max(peak, min_peak))
    if gain <= 1.0:
        return a
    return np.clip(a * gain, -1.0, 1.0)


def create_whisper_model(model_path, device="cuda", compute_type="int8_float16", cpu_threads=6):
    """加载 faster-whisper 模型；CUDA 不可用或不支持当前精度时自动降级到 CPU (int8)。"""
    device = (device or "auto").lower()
    compute_type = (compute_type or "int8_float16").lower()

    candidates = []
    if device in ("cuda", "auto"):
        has_cuda = False
        try:
            import ctranslate2
            has_cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            has_cuda = False
        if has_cuda:
            candidates.append(("cuda", compute_type))
            if compute_type != "int8":
                candidates.append(("cuda", "int8"))
        candidates.append(("cpu", "int8"))
    else:
        cpu_ct = "int8" if compute_type in ("int8_float16", "float16", "bfloat16", "int8_bfloat16") else compute_type
        candidates.append(("cpu", cpu_ct))
        if cpu_ct != "int8":
            candidates.append(("cpu", "int8"))

    last_err = None
    for idx, (dev, ctype) in enumerate(candidates):
        kwargs = dict(device=dev, compute_type=ctype)
        if dev == "cpu":
            kwargs["cpu_threads"] = cpu_threads
        try:
            model = WhisperModel(model_path, **kwargs)
            if idx > 0 or (device == "cuda" and dev == "cpu"):
                print(f"[engine] 回退至 {dev}/{ctype}", file=sys.stderr)
            return model, dev, ctype
        except Exception as e:
            last_err = e
            print(f"[engine] 加载 {dev}/{ctype} 失败: {type(e).__name__}: {e}", file=sys.stderr)
    raise last_err


class WhisperEngine:
    def __init__(self, model_path, device="cpu", compute_type="int8",
                 cpu_threads=6, language="en", task="transcribe", hotwords=""):
        self.language = None if language in ("auto", "", None) else language
        self.task = task
        self.hotwords = _clean(hotwords) or None
        self.model, self.device, self.compute_type = create_whisper_model(
            model_path,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )

    def transcribe(self, audio, beam_size=1, word_timestamps=False):
        """返回 (text, avg_logprob, no_speech_prob, segments)。

        当 word_timestamps=True 时，每个 segment 还包含 "words": list[WordToken]，
        并自动剥离句尾 DTW 零时长堆积幻觉与末端复读死循环。
        """
        if audio is None or len(audio) < 1600:
            return "", -9.0, 1.0, []
        audio = normalize(audio)
        audio_s = len(audio) / 16000.0
        # 上限按 ~12 tokens/s + 16 估算（可容纳 400+ WPM 极快语速），阻断贪婪解码失控耗时
        max_tokens = max(24, int(audio_s * 12) + 16)
        try:
            segs, _info = self.model.transcribe(
                np.ascontiguousarray(audio, dtype=np.float32),
                language=self.language,
                task=self.task,
                beam_size=beam_size,
                vad_filter=False,
                without_timestamps=False,
                word_timestamps=word_timestamps,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                log_prob_threshold=-1.0,
                temperature=0.0,
                max_new_tokens=max_tokens,
                hotwords=self.hotwords,
            )
            items, probs, nsp = [], [], []
            for s in segs:
                t = _clean(s.text)
                probs.append(s.avg_logprob)
                nsp.append(s.no_speech_prob)
                words = []
                if word_timestamps and getattr(s, "words", None):
                    for w in s.words:
                        raw_w = w.word or ""
                        wt = _clean(raw_w)
                        if wt:
                            words.append(WordToken(
                                start=float(w.start),
                                end=float(w.end),
                                word=wt,
                                prob=float(getattr(w, "probability", 1.0)),
                                leading_space=raw_w[:1].isspace(),
                            ))
                    if words:
                        seg_end_ref = max(float(s.end), audio_s) if float(s.end) >= audio_s - 0.6 else float(s.end)
                        words = strip_tail_hallucinations(words, seg_end_ref)
                        t = _clean(join_words(words))
                if t:
                    items.append({
                        "text": t,
                        "start": float(s.start),
                        "end": float(s.end),
                        "logprob": float(s.avg_logprob),
                        "nsp": float(s.no_speech_prob),
                        "words": words,
                    })
            text = _clean(" ".join(x["text"] for x in items))
            return text, (min(probs) if probs else -9.0), (max(nsp) if nsp else 1.0), items
        except Exception:
            return "", -9.0, 1.0, []


class StreamWorker(threading.Thread):
    """从音频队列取数据，VAD 切段，通过 LocalAgreement-2 或传统模式输出流式预览与终稿。"""

    def __init__(self, cfg, lane="system", emit=None, device_override=None):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.lane = lane
        self.emit = emit or (lambda msg: None)
        self.device_override = device_override
        self.audio_q = queue.Queue(maxsize=200)
        self._stop_ev = threading.Event()
        self._reset_req = threading.Event()
        self._reload_lock = threading.Lock()
        self._pending_model = None
        self._pending_settings = None
        self.engine = None
        self.scene_clf = AudioSceneClassifier()
        self.bgm_monitor = StreamingBGMMonitor(self.scene_clf)
        self.diarizer = OnlineDiarizer(
            sim_threshold=float(cfg.get("diarization_threshold", 0.46)),
        )
        self._muted_speakers = set()
        self._last_bgm_check_at = 0.0
        self._active_speaker = ""
        self.vad = create_vad(cfg)
        self.streaming_mode = str(cfg.get("streaming_mode", "local_agreement") or "local_agreement").lower()
        self.la = LocalAgreementBuffer(
            sr=16000,
            tail_guard_s=0.25,
            trim_threshold_s=float(cfg.get("trim_threshold_seconds", 7.5)),
        )
        self.partial_interval = max(0.2, cfg.get("partial_interval_ms", 350) / 1000.0)
        self.max_partial_window = 6.0
        self.last_partial_at = 0.0
        self._last_partial_samples = 0
        self._last_audio_at = 0.0
        self.preview_text = ""
        self._last_preview_pair = ("", "")
        self.recent_finals = []

    # ---------- 生命周期 ----------
    def stop(self):
        self._stop_ev.set()

    def _drain_audio(self):
        while True:
            try:
                self.audio_q.get_nowait()
            except queue.Empty:
                break

    def reset_stream(self):
        """线程安全地清空音频队列并重置 VAD（切音源时调用）。"""
        self._reset_req.set()
        self._drain_audio()

    def reset_speakers(self):
        """线程安全地重置实时说话人编号（换新视频时重新从 S1 编号）并清空静音列表。"""
        with self._reload_lock:
            self.diarizer.reset()
            self._muted_speakers.clear()
            self._active_speaker = ""

    def set_speaker_muted(self, speaker, muted):
        """线程安全地静音/取消静音指定说话人（如背景歌手或干扰人声 S2）。"""
        sp = str(speaker or "").strip()
        if not sp:
            return
        with self._reload_lock:
            if muted:
                self._muted_speakers.add(sp)
            else:
                self._muted_speakers.discard(sp)

    def switch_model(self, model_name):
        """线程安全地切换模型：释放旧模型后再加载新模型，避免显存翻倍。"""
        with self._reload_lock:
            self._pending_model = model_name
        self._drain_audio()

    def apply_settings(self, new_cfg, reload_model=False):
        """线程安全地热更新 VAD / 流式参数；若模型或设备变化则同时触发重载。"""
        with self._reload_lock:
            self._pending_settings = (dict(new_cfg), bool(reload_model))
        if reload_model:
            self._drain_audio()

    def load(self):
        from config import resolve_model
        if self.device_override:
            device, ctype = self.device_override
        else:
            device = self.cfg.get("device", "cuda")
            ctype = self.cfg.get("compute_type", "int8_float16")
        self.emit({"type": "state", "state": "loading", "lane": self.lane})
        t0 = time.time()
        self.engine = WhisperEngine(
            resolve_model(self.cfg.get("model", "small")),
            device=device,
            compute_type=ctype,
            cpu_threads=self.cfg.get("cpu_threads", 6),
            language=self.cfg.get("language", "en"),
            task=self.cfg.get("task", "transcribe"),
            hotwords=self.cfg.get("hotwords", ""),
        )
        self.emit({"type": "state", "state": "ready", "lane": self.lane,
                   "device": self.engine.device,
                   "compute_type": self.engine.compute_type,
                   "vad": self.vad.name,
                   "streaming": self.streaming_mode,
                   "bgm_ready": self.scene_clf.available,
                   "diar_ready": self.diarizer.available,
                   "load_seconds": round(time.time() - t0, 2)})

    def _reset_session_state(self, clear_recent=False):
        self.vad.reset()
        self.la.reset_all()
        self.bgm_monitor.reset()
        self._last_bgm_check_at = 0.0
        self.preview_text = ""
        self._last_preview_pair = ("", "")
        self._last_partial_samples = 0
        self._last_audio_at = 0.0
        if clear_recent:
            self.recent_finals = []

    def _identify_speaker(self, audio):
        if not self.cfg.get("diarization", True) or not self.diarizer.available:
            return ""
        with self._reload_lock:
            sp, _sim = self.diarizer.identify(audio)
            self._active_speaker = sp
            return sp

    def _is_muted(self, speaker):
        if not speaker:
            return False
        with self._reload_lock:
            return speaker in self._muted_speakers

    def _emit_bgm(self, active):
        self.emit({
            "type": "bgm",
            "lane": self.lane,
            "active": bool(active),
            "label": "(BGM)" if active else "",
        })

    def _make_metrics(self, infer_s, audio_s):
        return {
            "infer_ms": round(infer_s * 1000.0, 1),
            "audio_s": round(audio_s, 2),
            "rtf": round(infer_s / max(audio_s, 0.01), 3),
            "vad": self.vad.name,
            "streaming": self.streaming_mode,
            "device": self.engine.device if self.engine else "",
        }

    # ---------- 主循环 ----------
    def run(self):
        try:
            self.load()
        except Exception as e:
            self.engine = None
            self.emit({"type": "state", "state": "error", "lane": self.lane,
                       "error": f"{type(e).__name__}: {e}"})

        while not self._stop_ev.is_set():
            pending_cfg = None
            pending = None
            with self._reload_lock:
                if self._pending_settings is not None:
                    pending_cfg = self._pending_settings
                    self._pending_settings = None
                if self._pending_model is not None:
                    pending = self._pending_model
                    self._pending_model = None

            if pending_cfg is not None:
                new_cfg, need_reload = pending_cfg
                self.cfg.update(new_cfg)
                self.vad = create_vad(self.cfg)
                self.streaming_mode = str(
                    self.cfg.get("streaming_mode", "local_agreement") or "local_agreement"
                ).lower()
                self.la = LocalAgreementBuffer(
                    sr=16000,
                    tail_guard_s=0.25,
                    trim_threshold_s=float(self.cfg.get("trim_threshold_seconds", 7.5)),
                )
                self.partial_interval = max(0.2, self.cfg.get("partial_interval_ms", 350) / 1000.0)
                if self.engine is not None:
                    self.engine.hotwords = _clean(self.cfg.get("hotwords", "")) or None
                with self._reload_lock:
                    self.diarizer.sim_threshold = float(self.cfg.get("diarization_threshold", 0.46))
                self._reset_session_state(clear_recent=False)
                if need_reload and pending is None:
                    pending = self.cfg.get("model", "small")
                elif not need_reload and self.engine is not None:
                    self.emit({"type": "state", "state": "ready", "lane": self.lane,
                               "device": self.engine.device,
                               "compute_type": self.engine.compute_type,
                               "vad": self.vad.name,
                               "streaming": self.streaming_mode,
                               "load_seconds": 0.0})

            if pending is not None:
                self.cfg["model"] = pending
                self._reset_session_state(clear_recent=True)
                self.engine = None
                gc.collect()
                try:
                    self.load()
                except Exception as e:
                    self.engine = None
                    self.emit({"type": "state", "state": "error", "lane": self.lane,
                               "error": f"{type(e).__name__}: {e}"})
                self._drain_audio()
                continue

            if self.engine is None:
                self._drain_audio()
                self._stop_ev.wait(0.1)
                continue

            if self._reset_req.is_set():
                self._reset_req.clear()
                self._reset_session_state(clear_recent=False)
            try:
                chunk = self.audio_q.get(timeout=0.08)
            except queue.Empty:
                if self.vad.speech_active:
                    # 若音频流中断超过 1.5s（如切蓝牙/外置设备瞬间），主动收尾当前句
                    if self._last_audio_at > 0 and (time.monotonic() - self._last_audio_at) > 1.5:
                        for ev in self.vad.flush():
                            if isinstance(ev, tuple) and ev[0] == "end":
                                self._final(ev[1])
                    else:
                        self._maybe_partial()
                continue

            self._last_audio_at = time.monotonic()
            if self.cfg.get("bgm_detection", True) and self.scene_clf.available:
                self.bgm_monitor.push(chunk)
            events = self.vad.feed(chunk)
            for ev in events:
                if ev == "start":
                    self.la.reset_utterance()
                    self.preview_text = ""
                    self._last_preview_pair = ("", "")
                    self.last_partial_at = 0.0
                    self._last_partial_samples = 0
                    self._last_bgm_check_at = 0.0
                    if not self.bgm_monitor.bgm_active:
                        self.emit({"type": "preview", "lane": self.lane,
                                   "text": "", "confirmed": "", "pending": "", "active": True})
                elif isinstance(ev, tuple) and ev[0] == "end":
                    self._final(ev[1])

            if self.vad.speech_active:
                self._maybe_partial()
            elif self.cfg.get("bgm_detection", True) and self.scene_clf.available:
                bgm_flip = self.bgm_monitor.poll_idle()
                if bgm_flip is not None:
                    self._emit_bgm(bgm_flip)

        for ev in self.vad.flush():
            if isinstance(ev, tuple) and ev[0] == "end":
                self._final(ev[1])

    # ---------- 输出 ----------
    def _maybe_partial(self):
        if self.engine is None:
            return
        now = time.time()
        if now - self.last_partial_at < self.partial_interval:
            return
        if not self.cfg.get("preview_enabled", True):
            return
        if self.vad.seg_samples <= self._last_partial_samples:
            return
        audio = self.vad.current_segment()
        if audio is None or len(audio) < int(0.8 * 16000):
            return
        self.last_partial_at = now
        self._last_partial_samples = self.vad.seg_samples

        if self.streaming_mode == "local_agreement":
            self._partial_local_agreement(audio)
        else:
            self._partial_legacy(audio)

    def _partial_local_agreement(self, audio):
        audio_s = len(audio) / 16000.0
        # 强人声伴唱/音乐预览拦截：已处于 (BGM) 或语段 >= 1.0s 时校验，避免歌词幻觉刷屏
        if self.cfg.get("bgm_detection", True) and self.scene_clf.available:
            now_m = time.monotonic()
            need_check = self.bgm_monitor.bgm_active or (audio_s >= 1.0 and (now_m - self._last_bgm_check_at) >= 1.0)
            if need_check and audio_s >= 0.6:
                self._last_bgm_check_at = now_m
                is_bgm, _ = self.bgm_monitor.check_segment(audio)
                if is_bgm:
                    self.preview_text = ""
                    self._last_preview_pair = ("", "")
                    self._emit_bgm(True)
                    return

        t0 = time.perf_counter()
        text, logprob, nsp, items = self.engine.transcribe(
            audio, beam_size=1, word_timestamps=True
        )
        infer_s = time.perf_counter() - t0
        if not text or (logprob < -1.2 and nsp > 0.6):
            return

        all_words = []
        for it in items:
            all_words.extend(it.get("words") or [])
        if not all_words:
            return

        metrics = self._make_metrics(infer_s, audio_s)
        res = self.la.update(all_words, audio_s)

        emitted_any = False
        if res.trim_samples > 0 and res.emitted_finals:
            trimmed_audio = audio[:min(len(audio), res.trim_samples)].copy()
            actual = self.vad.trim_front(res.trim_samples)
            self.la.notify_trimmed(actual)
            self._last_partial_samples = self.vad.seg_samples
            is_bgm = False
            if self.cfg.get("bgm_detection", True) and self.scene_clf.available:
                is_bgm, _ = self.bgm_monitor.check_segment(trimmed_audio)
            if is_bgm:
                self._emit_bgm(True)
            else:
                self.bgm_monitor.notify_speech()
                sp = self._identify_speaker(trimmed_audio)
                if not self._is_muted(sp):
                    for sent in res.emitted_finals:
                        self.emit({"type": "final", "lane": self.lane, "text": sent,
                                   "speaker": sp, "speaker_count": self.diarizer.speaker_count,
                                   "seconds": round(actual / 16000.0, 2),
                                   "ts": time.time(), "metrics": metrics})
                        self.recent_finals = (self.recent_finals + [sent])[-6:]
                        emitted_any = True

        confirmed = res.confirmed_text
        pending = res.pending_text
        combined = f"{confirmed} {pending}".strip() if (confirmed and pending) else (confirmed or pending)
        if len(combined) > 180:
            # 仅截断过长显示，优先保留最新尾部
            overflow = len(combined) - 180
            if len(confirmed) > overflow + 10:
                confirmed = "…" + confirmed[overflow:]
            combined = "…" + combined[-180:]

        pair = (confirmed, pending)
        if not emitted_any and pair == self._last_preview_pair:
            return
        self._last_preview_pair = pair
        self.preview_text = combined
        if not self.bgm_monitor.bgm_active:
            self.bgm_monitor.notify_speech()
        self.emit({
            "type": "preview",
            "lane": self.lane,
            "text": combined,
            "confirmed": confirmed,
            "pending": pending,
            "speaker": self._active_speaker if self.cfg.get("diarization", True) else "",
            "speaker_count": self.diarizer.speaker_count if self.cfg.get("diarization", True) else 0,
            "active": True,
            "metrics": metrics,
        })

    def _partial_legacy(self, audio):
        win = audio[-int(self.max_partial_window * 16000):]
        t0 = time.perf_counter()
        text, logprob, nsp, _items = self.engine.transcribe(win, beam_size=1)
        infer_s = time.perf_counter() - t0
        if not text:
            return
        if logprob < -1.2 and nsp > 0.6:
            return
        sents = split_sentences(text)
        fresh = [s for s in sents if s not in self.recent_finals]
        preview = fresh[-1] if fresh else ""
        if not preview:
            return
        if len(preview) > 170:
            preview = "…" + preview[-170:]
        if preview == self.preview_text:
            return
        self.preview_text = preview
        self._last_preview_pair = ("", preview)
        self.emit({
            "type": "preview",
            "lane": self.lane,
            "text": preview,
            "confirmed": "",
            "pending": preview,
            "active": True,
            "metrics": self._make_metrics(infer_s, len(win) / 16000.0),
        })

    def _final(self, audio):
        self._last_partial_samples = 0
        self._last_preview_pair = ("", "")
        if self.engine is None:
            return
        if audio is None or len(audio) < int(0.45 * 16000) or float(np.max(np.abs(audio))) < 5e-4:
            self.la.reset_utterance()
            self.preview_text = ""
            self.emit({"type": "preview", "lane": self.lane,
                       "text": "", "confirmed": "", "pending": "", "active": False})
            return

        use_la = (self.streaming_mode == "local_agreement")
        # 句中提前裁切后，剩余短尾若不含人声（仅尾静音），跳过 Whisper 防止“Thank you.”静音幻觉
        if use_la and self.la.buffer_offset_s > 0 and len(audio) < int(1.5 * 16000):
            if not self.vad.has_speech(audio):
                self.la.reset_utterance()
                self.preview_text = ""
                self.emit({"type": "preview", "lane": self.lane,
                           "text": "", "confirmed": "", "pending": "", "active": False})
                return
        # 强人声伴唱/纯音乐语段拦截：识别为音乐时显示 (BGM) 且不送 Whisper 产生歌词幻觉
        if self.cfg.get("bgm_detection", True) and self.scene_clf.available:
            is_bgm, _ = self.bgm_monitor.check_segment(audio)
            if is_bgm:
                self.la.reset_utterance()
                self.preview_text = ""
                self._emit_bgm(True)
                return

        audio_s = len(audio) / 16000.0
        t0 = time.perf_counter()
        text, logprob, nsp, items = self.engine.transcribe(
            audio, beam_size=1, word_timestamps=use_la
        )
        infer_s = time.perf_counter() - t0
        self.preview_text = ""
        if not text or (logprob < -1.3 and nsp > 0.7):
            self.la.reset_utterance()
            self.emit({"type": "preview", "lane": self.lane,
                       "text": "", "confirmed": "", "pending": "", "active": False})
            return

        metrics = self._make_metrics(infer_s, audio_s)
        cleaned_words = []
        offset_before = self.la.buffer_offset_s
        if use_la:
            all_words = []
            for it in items:
                all_words.extend(it.get("words") or [])
            if all_words:
                text, cleaned_words = self.la.finalize_words(all_words)
            else:
                self.la.reset_utterance()
            if not text:
                self.emit({"type": "preview", "lane": self.lane,
                           "text": "", "confirmed": "", "pending": "", "active": False})
                return
            sentences = split_sentences(text) or [text]
        else:
            sentences = []
            for it in items:
                for sent in split_sentences(it["text"]):
                    if sentences and len(sent.split()) <= 2 and not sent.endswith((".", "!", "?")):
                        sentences[-1] = sentences[-1] + " " + sent
                    else:
                        sentences.append(sent)
            if not sentences:
                sentences = [text]

        # 合并极短非完整尾句碎片
        merged = []
        for sent in sentences:
            if merged and len(sent.split()) <= 2 and not sent.endswith((".", "!", "?")):
                merged[-1] = merged[-1] + " " + sent
            else:
                merged.append(sent)

        self.bgm_monitor.notify_speech()
        self.emit({"type": "preview", "lane": self.lane,
                   "text": "", "confirmed": "", "pending": "", "active": False})
        ts_now = time.time()

        # 按词级时间戳为同段内多句分别切出对应音频识别说话人
        sent_slices = []
        if len(merged) > 1 and cleaned_words and self.cfg.get("diarization", True) and self.diarizer.available:
            w_idx = 0
            n_w = len(cleaned_words)
            for sent in merged:
                n_tok = max(1, len(sent.split()))
                lo = min(w_idx, n_w - 1)
                hi = min(n_w - 1, w_idx + n_tok - 1)
                w_idx = min(n_w, w_idx + n_tok)
                t0_s = max(0.0, cleaned_words[lo].start - offset_before)
                t1_s = min(audio_s, cleaned_words[hi].end - offset_before + 0.08)
                sl = audio[int(t0_s * 16000):int(t1_s * 16000)]
                sent_slices.append(sl if len(sl) >= int(0.45 * 16000) else audio)
        else:
            sp_all = self._identify_speaker(audio)
            sent_slices = [sp_all] * len(merged)

        emitted_texts = []
        for sent, sl_or_sp in zip(merged, sent_slices):
            sp = sl_or_sp if isinstance(sl_or_sp, str) else self._identify_speaker(sl_or_sp)
            if self._is_muted(sp):
                continue
            self.emit({"type": "final", "lane": self.lane, "text": sent,
                       "speaker": sp, "speaker_count": self.diarizer.speaker_count,
                       "seconds": round(audio_s, 2), "ts": ts_now, "metrics": metrics})
            emitted_texts.append(sent)
        if emitted_texts:
            self.recent_finals = (self.recent_finals + emitted_texts)[-6:]
