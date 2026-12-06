"""轻量级纯 ONNX 音频场景分类器（基于 CED-tiny INT8, 5.85 MiB）。

用于实时识别：
1. 纯背景音乐 / 乐器配乐 -> 悬浮窗显示柔和的 (BGM) 提示；
2. 强人声伴唱（带歌词的歌曲）-> 抑制 Whisper 歌词幻觉并切换为 (BGM)，
   同时保留"轻音乐背景下正常解说/游戏枪声解说"的真实语音转写。
"""
from dataclasses import dataclass
import os

import numpy as np

import config as cfgmod

# AudioSet 527 类关键索引（对应 models/aux_models/audioset_labels.csv）
_SPEECH_IDS = (0, 1, 2, 4, 5)                   # Speech, Male/Female speech, Conversation, Narration
_SINGING_IDS = (27, 28, 32, 33, 254, 266)       # Singing, Choir, Male/Female singing, Vocal music, Song
_MUSIC_IDS = (137, 138, 216, 219, 239, 267, 270)  # Music, Instrument, Pop, Rock, Electronic, BGM, Soundtrack


def _htk_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _inv_htk_mel(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _make_htk_mel_fb(sr=16000, n_fft=512, n_mels=64, f_min=0.0, f_max=8000.0):
    n_freqs = n_fft // 2 + 1
    f_pts = _inv_htk_mel(np.linspace(_htk_mel(f_min), _htk_mel(f_max), n_mels + 2))
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        fl, fc, fr = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        up = (fft_freqs - fl) / max(fc - fl, 1e-9)
        down = (fr - fft_freqs) / max(fr - fc, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


_CED_FB = _make_htk_mel_fb(16000, 512, 64, 0.0, 8000.0)
_CED_WIN = np.hanning(512).astype(np.float32)


@dataclass
class SceneResult:
    speech_prob: float
    music_prob: float
    singing_prob: float
    is_bgm: bool
    is_singing_bgm: bool


class AudioSceneClassifier:
    """纯 NumPy + onnxruntime (CPU) 音频场景分类器，单次推理约 6~8 ms，零显存占用。"""

    def __init__(self, model_path=None, num_threads=2):
        if model_path is None:
            model_path = os.path.join(cfgmod.APP_DIR, "models", "aux_models", "ced_tiny.int8.onnx")
            if not os.path.isfile(model_path):
                # 兼容极少数旧版压缩包解压产生的 _aux 目录
                alt = os.path.join(cfgmod.APP_DIR, "models", "_aux", "ced_tiny.int8.onnx")
                if os.path.isfile(alt):
                    model_path = alt
        self.model_path = model_path
        self._sess = None
        self.available = False
        if os.path.isfile(model_path):
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = max(1, int(num_threads))
                opts.inter_op_num_threads = 1
                self._sess = ort.InferenceSession(
                    model_path, sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self.available = True
            except Exception:
                self._sess = None
                self.available = False

    @staticmethod
    def extract_features(audio, sr=16000):
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size < 512:
            a = np.pad(a, (0, 512 - a.size))
        # 最多取最近 4.0 秒，保证单次推理稳定在 ~6~8ms
        max_len = int(4.0 * sr)
        if a.size > max_len:
            a = a[-max_len:]
        a = np.pad(a, (256, 256), mode="reflect")
        n_frames = 1 + (a.size - 512) // 160
        strides = (a.strides[0] * 160, a.strides[0])
        frames = np.lib.stride_tricks.as_strided(a, shape=(n_frames, 512), strides=strides)
        spec = np.abs(np.fft.rfft(frames * _CED_WIN, n=512)) ** 2
        mel = (spec @ _CED_FB.T).T  # (64, T)
        feats = 10.0 * np.log10(np.maximum(mel, 1e-10))
        return feats[None, :, :].astype(np.float32)

    def classify(self, audio, sr=16000):
        if not self.available or self._sess is None:
            return SceneResult(0.0, 0.0, 0.0, False, False)
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size < int(0.35 * sr):
            return SceneResult(0.0, 0.0, 0.0, False, False)
        rms = float(np.sqrt(np.mean(a * a)))
        if rms < 0.002:
            return SceneResult(0.0, 0.0, 0.0, False, False)

        feats = self.extract_features(a, sr=sr)
        probs = self._sess.run(None, {"feats": feats})[0][0]
        sp = float(np.max(probs[list(_SPEECH_IDS)]))
        mu = float(np.max(probs[list(_MUSIC_IDS)]))
        si = float(np.max(probs[list(_SINGING_IDS)]))

        # 滞回保护：正常解说配轻 BGM 时 sp 通常 > 0.35，绝不误杀；纯音乐或强伴唱时 mu >> sp
        is_bgm = (mu >= 0.35) and (sp < 0.25) and ((mu - sp) >= 0.20)
        is_singing_bgm = (
            (mu >= 0.45 and sp < 0.22)
            or (si >= 0.25 and mu >= 0.32 and sp < 0.28)
        )
        return SceneResult(sp, mu, si, is_bgm, is_singing_bgm)


class StreamingBGMMonitor:
    """流式音乐与强伴唱监测器：维护 3.5s 滚动音频上下文，兼顾空闲期 (BGM) 提示与语段级唱词拦截。"""

    def __init__(self, classifier, sr=16000, window_s=3.5, check_interval_s=0.9):
        self.clf = classifier
        self.sr = int(sr)
        self.win_samples = int(window_s * sr)
        self.check_interval_samples = int(check_interval_s * sr)
        self.reset()

    def reset(self):
        self._buf = np.zeros(0, dtype=np.float32)
        self._since_check = 0
        self._music_hits = 0
        self._non_music_hits = 0
        self.bgm_active = False

    def push(self, chunk):
        """喂入任意音频块到滚动上下文窗口（极轻，仅数组拼接）。"""
        c = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if c.size == 0:
            return
        if self._buf.size == 0:
            self._buf = c.copy()
        else:
            self._buf = np.concatenate((self._buf, c))
            if self._buf.size > self.win_samples:
                self._buf = self._buf[-self.win_samples:]
        self._since_check += c.size

    def notify_speech(self):
        """检测到真实对话语音输出时立即清除 BGM 状态。"""
        self._music_hits = 0
        self._non_music_hits = 0
        self.bgm_active = False

    def check_segment(self, seg):
        """校验 VAD 切出的候选语音段是否实为纯音乐或强人声伴唱。

        对短语段或低语音置信段，同时参考最近 3.5s 滚动上下文避免漏判连续歌声。
        """
        if not self.clf or not self.clf.available or seg is None or len(seg) < int(0.45 * self.sr):
            return False, None
        res = self.clf.classify(seg, sr=self.sr)
        if res.is_singing_bgm or res.is_bgm:
            self._music_hits += 1
            self._non_music_hits = 0
            self.bgm_active = True
            return True, res
        # 短唱句间歇：单段语音置信低，或当前已处于 (BGM) 状态且新段未达清晰对话置信时，用 3.5s 滚动上下文复核
        need_ctx = (
            (res.speech_prob < 0.15 and (res.music_prob >= 0.18 or res.singing_prob >= 0.10))
            or (self.bgm_active and res.speech_prob < 0.35)
        )
        if need_ctx:
            if self._buf.size >= int(1.5 * self.sr):
                ctx = self.clf.classify(self._buf, sr=self.sr)
                if ctx.is_singing_bgm or ctx.is_bgm:
                    self._music_hits += 1
                    self._non_music_hits = 0
                    self.bgm_active = True
                    return True, ctx
        return False, res

    def poll_idle(self):
        """在 VAD 空闲期周期性评估是否正在播放纯 BGM；状态翻转时返回 True/False，否则 None。"""
        if not self.clf or not self.clf.available:
            return None
        if self._since_check < self.check_interval_samples or self._buf.size < int(1.2 * self.sr):
            return None
        self._since_check = 0

        tail = self._buf[-int(1.2 * self.sr):]
        rms = float(np.sqrt(np.mean(tail * tail)))
        if rms < 0.004:
            self._music_hits = 0
            self._non_music_hits += 1
            if self.bgm_active and self._non_music_hits >= 1:
                self.bgm_active = False
                return False
            return None

        res = self.clf.classify(self._buf, sr=self.sr)
        if res.is_bgm or res.is_singing_bgm:
            self._music_hits += 1
            self._non_music_hits = 0
            if not self.bgm_active and (res.music_prob >= 0.55 or self._music_hits >= 2):
                self.bgm_active = True
                return True
        else:
            self._music_hits = 0
            self._non_music_hits += 1
            if self.bgm_active and self._non_music_hits >= 2:
                self.bgm_active = False
                return False
        return None

    def feed_idle(self, chunk):
        """兼容接口：推入音频并轮询空闲 BGM 状态。"""
        self.push(chunk)
        return self.poll_idle()
