"""语音活动检测（VAD）：提供神经网络 Silero VAD v6（ONNX 流式）与轻量 EnergyVAD。

两者对外暴露完全一致的事件接口与滑动窗裁剪接口：
  feed(audio)          -> ["start", ("end", audio), ...]
  current_segment()    -> 当前未结束语音段的全部音频（副本）
  trim_front(samples)  -> 丢弃当前段开头已确认的采样，支持无停顿长语音流式提交
  flush()              -> 强制收尾当前语音段
  reset()              -> 重置状态与历史缓冲
"""
from collections import deque
import sys

import numpy as np


class _BaseVAD:
    """公共的语音段缓存与滑动窗裁剪基类。"""

    name = "base"

    def __init__(self, sr, frame_len, min_speech_ms, end_silence_ms,
                 max_segment_seconds, preroll_ms):
        self.sr = int(sr)
        self.frame_len = int(frame_len)
        frame_ms = self.frame_len * 1000.0 / self.sr
        self.min_speech_frames = max(1, int(round(min_speech_ms / frame_ms)))
        self.end_silence_frames = max(1, int(round(end_silence_ms / frame_ms)))
        self.max_samples = int(max_segment_seconds * self.sr)
        self.history = deque(maxlen=max(1, int(round(preroll_ms / frame_ms))))

        self.speech_active = False
        self.speech_frames = 0
        self.silence_frames = 0
        self.segment = []           # list[np.ndarray]
        self.seg_samples = 0
        self._rem = np.zeros(0, dtype=np.float32)
        self.last_prob = 0.0

    def _reset_segment(self):
        self.segment = []
        self.seg_samples = 0
        self.speech_frames = 0
        self.silence_frames = 0

    def _update_state(self, frame, start_voiced, sustain_voiced):
        """基于双阈值滞回更新状态机，返回事件列表。"""
        events = []
        self.history.append(frame)

        if not self.speech_active:
            if start_voiced:
                self.speech_frames += 1
                if self.speech_frames >= self.min_speech_frames:
                    self.speech_active = True
                    self.silence_frames = 0
                    events.append("start")
                    # 回溯 preroll，把句首弱音一起带上
                    self.segment = list(self.history)
                    self.seg_samples = sum(len(x) for x in self.segment)
            else:
                self.speech_frames = 0
            return events

        # 语音中
        self.segment.append(frame)
        self.seg_samples += len(frame)
        if sustain_voiced:
            self.silence_frames = 0
        else:
            self.silence_frames += 1

        if self.silence_frames >= self.end_silence_frames or self.seg_samples >= self.max_samples:
            audio = np.concatenate(self.segment) if self.segment else np.zeros(0, dtype=np.float32)
            events.append(("end", audio))
            self.speech_active = False
            self._reset_segment()
        return events

    def current_segment(self):
        """当前未结束语音段的全部音频（副本）。"""
        if not self.segment:
            return None
        if self._rem.size > 0:
            return np.concatenate(self.segment + [self._rem])
        return np.concatenate(self.segment)

    def trim_front(self, num_samples):
        """丢弃当前语音段开头已确认的 num_samples 个采样，支持长语音滑动窗无停顿推进。"""
        n = int(num_samples)
        if n <= 0 or not self.segment:
            return 0
        removed = 0
        while self.segment and removed < n:
            head = self.segment[0]
            need = n - removed
            if len(head) <= need:
                removed += len(head)
                self.segment.pop(0)
            else:
                self.segment[0] = head[need:].copy()
                removed += need
        self.seg_samples = max(0, self.seg_samples - removed)
        return removed

    def flush(self):
        """强制结束当前段（切换输入源或退出时调用）。"""
        rem = self._rem
        self._rem = np.zeros(0, dtype=np.float32)
        if self.speech_active and (self.seg_samples > 0 or rem.size > 0):
            parts = list(self.segment)
            if rem.size > 0:
                parts.append(rem)
            audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
            self._reset_segment()
            self.speech_active = False
            return [("end", audio)]
        self._reset_segment()
        self.speech_active = False
        return []

    def reset(self):
        self._reset_segment()
        self.speech_active = False
        self.history.clear()
        self._rem = np.zeros(0, dtype=np.float32)
        self.last_prob = 0.0

    def has_speech(self, audio):
        """快速判断一段短音频是否真含人声（用于过滤提前裁切后残留的纯静音尾）。"""
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        return a.size > 0 and float(np.max(np.abs(a))) >= 5e-4


class EnergyVAD(_BaseVAD):
    """轻量能量 VAD：自适应噪声底 + preroll 回溯。只依赖 numpy。"""

    name = "energy"

    def __init__(self, sr=16000, frame_ms=30, start_ratio=3.0,
                 min_speech_ms=180, end_silence_ms=620, max_segment_seconds=18,
                 preroll_ms=420):
        super().__init__(
            sr=sr,
            frame_len=int(sr * frame_ms / 1000),
            min_speech_ms=min_speech_ms,
            end_silence_ms=end_silence_ms,
            max_segment_seconds=max_segment_seconds,
            preroll_ms=preroll_ms,
        )
        self.start_ratio = start_ratio
        self.noise = 2e-5  # 自适应噪声底

    def _threshold(self):
        return max(self.noise * self.start_ratio, 5e-5)

    def _frame_events(self, frame):
        rms = float(np.sqrt(np.mean(frame * frame)) + 1e-9)
        th = self._threshold()
        voiced = rms > th
        self.last_prob = min(1.0, rms / max(th * 2.0, 1e-6))

        if not self.speech_active:
            # 静音期缓慢跟踪噪声底，避免被语音污染
            if rms < self.noise * 2.5:
                self.noise = 0.97 * self.noise + 0.03 * rms
            self.noise = max(self.noise, 5e-6)
        return self._update_state(frame, voiced, voiced)

    def feed(self, audio):
        """喂入 float32 单声道音频，返回事件列表。"""
        events = []
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return events
        if self._rem.size > 0:
            audio = np.concatenate((self._rem, audio))
            self._rem = np.zeros(0, dtype=np.float32)
        n = len(audio)
        i = 0
        while i + self.frame_len <= n:
            events.extend(self._frame_events(audio[i:i + self.frame_len]))
            i += self.frame_len
        if i < n:
            self._rem = audio[i:].copy()
        return events

    def reset(self):
        super().reset()
        self.noise = 2e-5


class SileroVAD(_BaseVAD):
    """神经网络流式 VAD：直接复用 faster-whisper 内置的 Silero VAD v6 (ONNX)。

    特性：
    - 持久化 LSTM 隐状态 (h, c) 与 64 采样上下文，流式输出与整段批处理逐 bit 等价
    - 双阈值滞回（threshold / neg_threshold），防止句中轻音误切断
    - 仅作用于 VAD 输入侧的温和低音量 AGC，低系统音量也能稳检且不污染原始波形
    - 强抗背景音乐 / 环境稳态噪声能力，单次 100ms 块推理耗时约 0.15ms
    """

    name = "silero"

    def __init__(self, sr=16000, threshold=0.45, neg_threshold=None,
                 min_speech_ms=160, end_silence_ms=420, max_segment_seconds=18,
                 preroll_ms=384, session=None):
        if sr != 16000:
            raise ValueError("SileroVAD currently requires 16000 Hz audio")
        super().__init__(
            sr=sr,
            frame_len=512,  # 32ms @ 16kHz
            min_speech_ms=min_speech_ms,
            end_silence_ms=end_silence_ms,
            max_segment_seconds=max_segment_seconds,
            preroll_ms=preroll_ms,
        )
        self.context_size = 64
        self.threshold = float(threshold)
        self.neg_threshold = float(
            neg_threshold if neg_threshold is not None else max(0.15, self.threshold - 0.15)
        )
        if session is None:
            from faster_whisper.vad import get_vad_model
            session = get_vad_model().session
        self._session = session

        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._ctx = np.zeros(self.context_size, dtype=np.float32)
        self._env_peak = 0.05

    def _apply_vad_agc(self, frames):
        """仅在极低系统音量下温和放大 VAD 输入，绝不放大数字静音，不改动原始音频。"""
        peak = float(np.max(np.abs(frames)))
        if peak <= 5e-4:
            return frames
        if peak > self._env_peak:
            self._env_peak = 0.30 * peak + 0.70 * self._env_peak
        else:
            self._env_peak = 0.01 * peak + 0.99 * self._env_peak
        if self._env_peak < 0.08:
            gain = min(15.0, 0.15 / max(self._env_peak, 0.002))
            if gain > 1.05:
                return np.clip(frames * gain, -1.0, 1.0)
        return frames

    def feed(self, audio):
        """喂入 float32 单声道音频，返回事件列表。"""
        events = []
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return events
        if self._rem.size > 0:
            audio = np.concatenate((self._rem, audio))
            self._rem = np.zeros(0, dtype=np.float32)

        k = len(audio) // self.frame_len
        if k == 0:
            self._rem = audio.copy()
            return events

        used = k * self.frame_len
        raw_frames = audio[:used].reshape(k, self.frame_len)
        self._rem = audio[used:].copy() if used < len(audio) else np.zeros(0, dtype=np.float32)

        vad_frames = self._apply_vad_agc(raw_frames)
        ctxs = np.empty((k, self.context_size), dtype=np.float32)
        ctxs[0] = self._ctx
        if k > 1:
            ctxs[1:] = vad_frames[:-1, -self.context_size:]
        self._ctx = vad_frames[-1, -self.context_size:].copy()

        inp = np.concatenate([ctxs, vad_frames], axis=1)
        probs, self._h, self._c = self._session.run(
            None, {"input": inp, "h": self._h, "c": self._c}
        )
        probs = probs.reshape(-1)

        for idx in range(k):
            p = float(probs[idx])
            self.last_prob = p
            frame = raw_frames[idx]
            start_voiced = p >= self.threshold
            sustain_voiced = p >= self.neg_threshold
            events.extend(self._update_state(frame, start_voiced, sustain_voiced))
        return events

    def reset(self):
        super().reset()
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._ctx.fill(0.0)
        self._env_peak = 0.05

    def has_speech(self, audio):
        """用独立 Silero 状态快速复核一段尾音频是否真含人声（~0.2ms），防纯静音幻觉。"""
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size == 0 or float(np.max(np.abs(a))) < 5e-4:
            return False
        pad = (-len(a)) % self.frame_len
        if pad:
            a = np.pad(a, (0, pad))
        k = len(a) // self.frame_len
        frames = a.reshape(k, self.frame_len)
        ctxs = np.zeros((k, self.context_size), dtype=np.float32)
        if k > 1:
            ctxs[1:] = frames[:-1, -self.context_size:]
        inp = np.concatenate([ctxs, frames], axis=1)
        h = np.zeros((1, 1, 128), dtype=np.float32)
        c = np.zeros((1, 1, 128), dtype=np.float32)
        probs, _, _ = self._session.run(None, {"input": inp, "h": h, "c": c})
        return int(np.sum(probs >= self.threshold)) >= 3


def create_vad(cfg):
    """按配置创建 VAD；silero 初始化失败时自动回退到 EnergyVAD。"""
    mode = str(cfg.get("vad_mode", "silero") or "silero").lower()
    min_speech = cfg.get("min_speech_ms", 160)
    end_silence = cfg.get("end_silence_ms", 380)
    max_seg = cfg.get("max_segment_seconds", 18)
    if mode == "silero":
        try:
            return SileroVAD(
                threshold=float(cfg.get("vad_threshold", 0.45)),
                min_speech_ms=min_speech,
                end_silence_ms=end_silence,
                max_segment_seconds=max_seg,
            )
        except Exception as e:
            print(f"[vad] SileroVAD 初始化失败，回退 EnergyVAD: {e}", file=sys.stderr)
    return EnergyVAD(
        min_speech_ms=min_speech,
        end_silence_ms=end_silence,
        max_segment_seconds=max_seg,
    )
