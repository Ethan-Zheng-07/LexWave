"""轻量级纯本地 ONNX 实时说话人分离（Streaming Speaker Diarization）。

基于阿里达摩院 3D-Speaker CAM++（VoxCeleb 英文 512 维声纹，28.2 MiB ONNX）：
- 纯 NumPy 实现 80 维 Kaldi Fbank（Povey 窗 + 0.97 预加重 + 全局均值 CMVN），零 PyTorch / SciPy 依赖；
- 纯本地 CPU 推理（~20~35ms / 语段，无需联网，零额外显存占用）；
- 流式余弦聚类 + 短语段稳态保护（<1.6s 短插话待确认融合）+ 质心指数滑动更新。
"""
import os
import numpy as np

import config as cfgmod


def _htk_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _inv_htk_mel(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _make_kaldi_mel_fb(sr=16000, n_fft=512, n_mels=80, low_freq=20.0, high_freq=8000.0):
    n_freqs = n_fft // 2 + 1
    f_pts = _inv_htk_mel(np.linspace(_htk_mel(low_freq), _htk_mel(high_freq), n_mels + 2))
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        fl, fc, fr = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        up = (fft_freqs - fl) / max(fc - fl, 1e-9)
        down = (fr - fft_freqs) / max(fr - fc, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


_CAMP_FB = _make_kaldi_mel_fb(16000, 512, 80, 20.0, 8000.0)
_CAMP_WIN = (np.hanning(400) ** 0.85).astype(np.float32)  # Kaldi Povey window


class SpeakerEmbedder:
    """CAM++ 512 维英文声纹提取器（onnxruntime CPU）。"""

    def __init__(self, model_path=None, num_threads=4):
        if model_path is None:
            model_path = os.path.join(cfgmod.APP_DIR, "models", "aux_models", "campplus_voxceleb.onnx")
            if not os.path.isfile(model_path):
                alt = os.path.join(cfgmod.APP_DIR, "models", "_aux", "campplus_voxceleb.onnx")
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
    def extract_fbank(audio, sr=16000):
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        # 限制单次最多取 6 秒（足够稳定提取声纹且保持 ~25ms 低延迟）
        max_len = int(6.0 * sr)
        if a.size > max_len:
            # 取能量较高的中间段（避免头尾静音）
            mid = a.size // 2
            half = max_len // 2
            a = a[mid - half:mid + half]
        if a.size < 400:
            a = np.pad(a, (0, 400 - a.size))
        n_frames = 1 + (a.size - 400) // 160
        strides = (a.strides[0] * 160, a.strides[0])
        frames = np.lib.stride_tricks.as_strided(a, shape=(n_frames, 400), strides=strides).copy()
        frames -= frames.mean(axis=1, keepdims=True)
        frames[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
        frames[:, 0] *= 0.03
        frames *= _CAMP_WIN
        spec = np.abs(np.fft.rfft(frames, n=512)) ** 2
        mel = np.maximum(spec @ _CAMP_FB.T, 1e-10)
        feats = np.log(mel).astype(np.float32)
        feats -= feats.mean(axis=0, keepdims=True)
        return feats[None, :, :]

    def embed(self, audio, sr=16000):
        if not self.available or self._sess is None:
            return None
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size < int(0.45 * sr):
            return None
        feats = self.extract_fbank(a, sr=sr)
        vec = self._sess.run(None, {"x": feats})[0][0].astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return None
        return vec / norm


class OnlineDiarizer:
    """流式实时说话人聚类器（纯本地）：实时给每条语音段分配 S1 / S2 / S3 ... 标签。"""

    def __init__(self, embedder=None, sim_threshold=0.44, update_threshold=0.52,
                 min_new_speaker_s=1.6, max_speakers=6):
        self.embedder = embedder if embedder is not None else SpeakerEmbedder()
        self.sim_threshold = float(sim_threshold)
        self.update_threshold = float(update_threshold)
        self.min_new_speaker_s = float(min_new_speaker_s)
        self.max_speakers = max(2, int(max_speakers))
        self.reset()

    @property
    def available(self):
        return bool(self.embedder and self.embedder.available)

    def reset(self):
        self._centroids = []     # list[np.ndarray]
        self._counts = []        # list[int]
        self._pending_vec = None # 待确认短段新声纹缓冲（避免单条 1s 碎片误拆新簇）
        self.last_speaker = ""

    @property
    def speaker_count(self):
        return len(self._centroids)

    def identify(self, audio, sr=16000):
        """返回 (speaker_label, confidence)，如 ('S1', 0.78)；不可用时返回 ('', 0.0)。"""
        if not self.available:
            return "", 0.0
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        dur = a.size / float(sr)
        vec = self.embedder.embed(a, sr=sr)
        if vec is None:
            return (self.last_speaker or "S1"), 0.0

        if not self._centroids:
            self._centroids.append(vec.copy())
            self._counts.append(1)
            self._pending_vec = None
            self.last_speaker = "S1"
            return "S1", 1.0

        sims = [float(np.dot(vec, c)) for c in self._centroids]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]

        # 命中已有说话人
        if best_sim >= self.sim_threshold:
            self._pending_vec = None
            if dur >= 0.9 and best_sim >= self.update_threshold:
                n = self._counts[best_idx]
                alpha = 1.0 / (n + 1) if n < 6 else 0.14
                updated = (1.0 - alpha) * self._centroids[best_idx] + alpha * vec
                norm = float(np.linalg.norm(updated))
                if norm > 1e-8:
                    self._centroids[best_idx] = updated / norm
                self._counts[best_idx] = n + 1
            label = f"S{best_idx + 1}"
            self.last_speaker = label
            return label, best_sim

        # 达到最大说话人上限时，直接归入最相似簇
        if len(self._centroids) >= self.max_speakers:
            self._pending_vec = None
            label = f"S{best_idx + 1}"
            self.last_speaker = label
            return label, best_sim

        # 短语段（< min_new_speaker_s）：先与上一条未命中短段比对，若连续两段声纹一致则合并晋升为新说话人
        if dur < self.min_new_speaker_s:
            if self._pending_vec is not None and float(np.dot(vec, self._pending_vec)) >= (self.sim_threshold - 0.04):
                merged_vec = self._pending_vec + vec
                norm = float(np.linalg.norm(merged_vec))
                self._centroids.append(merged_vec / max(norm, 1e-8))
                self._counts.append(2)
                self._pending_vec = None
                label = f"S{len(self._centroids)}"
                self.last_speaker = label
                return label, 1.0
            self._pending_vec = vec.copy()
            label = f"S{best_idx + 1}" if (best_sim >= self.sim_threshold - 0.14 or not self.last_speaker) else self.last_speaker
            self.last_speaker = label
            return label, best_sim

        # 稳定长语段（>= 1.6s）且与所有已有声纹差距显著 -> 开辟新说话人（若有吻合的待确认短段则融合）
        if self._pending_vec is not None and float(np.dot(vec, self._pending_vec)) >= (self.sim_threshold - 0.04):
            merged_vec = 0.35 * self._pending_vec + 0.65 * vec
            vec = merged_vec / max(float(np.linalg.norm(merged_vec)), 1e-8)
        self._pending_vec = None
        self._centroids.append(vec.copy())
        self._counts.append(1)
        label = f"S{len(self._centroids)}"
        self.last_speaker = label
        return label, 1.0
