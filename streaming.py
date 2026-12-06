"""LocalAgreement-2 流式字幕稳定与滑动窗提交引擎。

参考 UFAL whisper_streaming (Macháček et al., IJCNLP-AACL 2023) 的 LocalAgreement 策略：
1. 每次流式推理输出带词级时间戳的候选词序列；
2. 将当前候选未确认尾部与上一次候选做最长公共前缀匹配（LocalAgreement-2），
   一致且距离音频末端留有安全边距（0.25s）的词立即锁定为已确认前缀（confirmed），
   其余作为未定稿预览（pending）；
3. 当已确认前缀中出现完整句末标点（排除常见缩写），或无标点连续语音超过滑动窗阈值时，
   在精确词边界处提交终稿字幕并通知 VAD 裁剪前端已确认音频，避免长语音 6 秒硬切截断单词。
"""
from dataclasses import dataclass
import re

_NORM_RE = re.compile(r"[^\w']+")
_ABBREV = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.",
    "etc.", "e.g.", "i.e.", "u.s.", "u.k.", "a.m.", "p.m.", "no.", "fig.",
}
_CLAUSE_CONJ = {
    "and", "but", "so", "or", "because", "which", "that", "when", "while",
    "although", "though", "however", "if", "then",
}


def norm_word(text):
    return _NORM_RE.sub("", (text or "").lower())


def join_words(words):
    out = []
    for w in words:
        t = (w.word or "").strip()
        if not t:
            continue
        if not out:
            out.append(t)
        elif not getattr(w, "leading_space", True) or t[0] in (",", ".", "!", "?", ";", ":", ")", "]"):
            out[-1] = out[-1] + t
        else:
            out.append(t)
    return " ".join(out).strip()


def strip_tail_hallucinations(words, audio_dur_s):
    """过滤 Whisper 句尾零时长堆积幻觉与末端重复死循环。

    当语段在句中停顿处切分后，Whisper 的 30s 零填充可能诱导解码器续写不存在的后文；
    交叉注意力 DTW 无法将这些虚构词对齐到真实语音帧，导致多个词坍缩在末尾零时长点
    （end - start <= 0.025s），或陷入连续 3 次以上的短语复读。
    """
    if not words:
        return []
    words = list(words)
    n = len(words)
    dur_ref = max(float(audio_dur_s or 0.0), float(words[-1].end))

    def _is_zero(w):
        return (w.end - w.start) <= 0.025

    cut = n
    for i in range(n):
        if not _is_zero(words[i]):
            continue
        # 模式 1：末尾或后半段出现连续 >=2 个独立词的零时长堆积（排除连字符/缩写子词）
        j = i
        distinct_words = 0
        while j < n and _is_zero(words[j]):
            if j == i or getattr(words[j], "leading_space", True):
                distinct_words += 1
            j += 1
        if distinct_words >= 2 and (j >= n - 2 or words[i].start >= max(0.4, dur_ref - 0.85)):
            cut = i
            break

        # 模式 2：交替零时长循环（如 "one [0.2s] increases [0.0s] one [0.2s] increases [0.0s]"）
        if i >= 2:
            tail_zeros = sum(
                1 for k in range(i, n)
                if _is_zero(words[k]) and getattr(words[k], "leading_space", True)
            )
            if tail_zeros >= 2 and tail_zeros * 2 >= (n - i):
                cut = i
                break

    if cut < n:
        # 向前回溯被幻觉拖出的 1~3 个桥接词（低概率 / 停顿跳变后 / 尾段弱置信衔接）
        while cut > 0:
            prev = words[cut - 1]
            prev_prev = words[cut - 2] if cut >= 2 else None
            gap = (prev.start - prev_prev.end) if prev_prev is not None else 0.0
            if prev.prob < 0.50 and (prev.start >= dur_ref - 0.90 or gap >= 0.12):
                cut -= 1
                continue
            if cut >= 2 and prev.start >= dur_ref - 0.65 and words[cut - 2].prob < 0.45:
                cut -= 1
                continue
            break
        words = words[:cut]

    # 模式 3：末端连续 >=3 次重复的 1~5 词 n-gram 死循环，仅保留首次出现
    norms = [norm_word(w.word) for w in words]
    changed = True
    while changed and len(words) >= 3:
        changed = False
        m = len(words)
        for k in range(1, min(6, m // 3) + 1):
            pat = norms[m - k:m]
            if not any(pat):
                continue
            reps = 1
            pos = m - 2 * k
            while pos >= 0 and norms[pos:pos + k] == pat:
                reps += 1
                pos -= k
            if reps >= 3:
                keep = m - (reps - 1) * k
                words = words[:keep]
                norms = norms[:keep]
                changed = True
                break
    return words


def _is_sentence_end(token_text):
    t = (token_text or "").strip()
    if not t:
        return False
    if not t.endswith((".", "!", "?", '."', '!"', '?"', ".'", "!'", "?'")):
        return False
    low = t.rstrip("\"'").lower()
    if low in _ABBREV:
        return False
    # 排除单字母缩写如 "A." "J."
    if len(low) == 2 and low[0].isalpha() and low[1] == ".":
        return False
    return True


@dataclass
class WordToken:
    start: float  # 相对于当前语段起点的绝对时间（秒）
    end: float
    word: str
    prob: float = 1.0
    leading_space: bool = True


@dataclass
class StepResult:
    confirmed_text: str
    pending_text: str
    emitted_finals: list  # list[str]
    trim_samples: int     # 建议从 VAD 前端裁掉的采样点数


class LocalAgreementBuffer:
    """单语段内的 LocalAgreement-2 状态机。

    核心不变量：
    - `buffer_offset_s` 之前的所有音频均已作为 final 发出并从 VAD 裁掉；
    - `self.committed` 中的词都位于当前未裁掉的 VAD 音频窗口内（尚未发 final），
      在界面上以稳定白色显示，直到凑成完整句/长从句被裁掉，或由 VAD 停顿收尾。
    """

    def __init__(self, sr=16000, tail_guard_s=0.25, trim_threshold_s=7.5):
        self.sr = int(sr)
        self.tail_guard_s = float(tail_guard_s)
        self.trim_threshold_s = float(trim_threshold_s)
        self.reset_utterance()

    def reset_utterance(self):
        self.buffer_offset_s = 0.0
        self.committed = []          # list[WordToken] 当前窗内已确认词
        self.prev_uncommitted = []   # list[WordToken] 上一次未确认尾部
        self.last_emitted_tail = []  # list[WordToken] 最近提交句尾词（用于跨窗接缝去重）

    def reset_all(self):
        self.reset_utterance()

    # ---------- 接缝去重与对齐 ----------
    def strip_seam_overlap(self, words):
        """若新窗口开头重复了上一条已提交终稿的末尾 1~5 个词，剥离重复前缀。"""
        if not words or not self.last_emitted_tail:
            return list(words)
        tail_norms = [norm_word(w.word) for w in self.last_emitted_tail[-5:]]
        tail_norms = [x for x in tail_norms if x]
        if not tail_norms:
            return list(words)

        word_norms = [norm_word(w.word) for w in words]
        max_k = min(len(tail_norms), len(word_norms), 5)
        for k in range(max_k, 0, -1):
            if tail_norms[-k:] == word_norms[:k]:
                # 额外检查：单字去重时仅去掉出现在窗首 0.8s 内的极近接缝回声，防误伤正常重复词
                if k == 1 and (words[0].start - self.buffer_offset_s) > 0.8:
                    continue
                return list(words[k:])
        return list(words)

    def _align_uncommitted(self, words):
        """从本轮识别词列表中定位 self.committed 之后的未确认新词。"""
        if not self.committed:
            return list(words)
        if not words:
            return []

        c_norms = [norm_word(w.word) for w in self.committed]
        w_norms = [norm_word(w.word) for w in words]
        c_len = len(c_norms)

        # 1. 优先精确前缀匹配
        if len(w_norms) >= c_len and w_norms[:c_len] == c_norms:
            return list(words[c_len:])

        # 2. 次选：用已确认末尾 1~3 个词在最后已确认时间附近锚定
        last_end = self.committed[-1].end
        for k in range(min(3, c_len), 0, -1):
            needle = c_norms[-k:]
            best_idx = None
            best_dist = 1e9
            for i in range(0, len(w_norms) - k + 1):
                if w_norms[i:i + k] == needle:
                    dist = abs(words[i + k - 1].end - last_end)
                    if dist <= 0.65 and dist < best_dist:
                        best_dist = dist
                        best_idx = i + k
            if best_idx is not None:
                return list(words[best_idx:])

        # 3. 兜底：按时间戳过滤
        return [w for w in words if w.start >= last_end - 0.06]

    # ---------- 主更新 ----------
    def update(self, raw_words, audio_duration_s):
        """输入当前窗口的词级结果（本地时间 0..audio_duration_s），返回稳定前缀与可选裁剪。"""
        abs_words = [
            WordToken(
                start=self.buffer_offset_s + float(w.start),
                end=self.buffer_offset_s + float(w.end),
                word=str(w.word).strip(),
                prob=float(getattr(w, "prob", 1.0)),
                leading_space=bool(getattr(w, "leading_space", True)),
            )
            for w in raw_words
            if str(w.word).strip()
        ]
        # 始终对当前窗口开头做接缝去重，以便后续切句时可直接取完整上下文词序列
        abs_words = self.strip_seam_overlap(abs_words)

        new_tail = self._align_uncommitted(abs_words)
        safe_limit_s = self.buffer_offset_s + max(0.0, float(audio_duration_s) - self.tail_guard_s)

        # LocalAgreement-2：取 prev_uncommitted 与 new_tail 的最长一致前缀
        agree = 0
        limit = min(len(self.prev_uncommitted), len(new_tail))
        while agree < limit:
            a = self.prev_uncommitted[agree]
            b = new_tail[agree]
            na, nb = norm_word(a.word), norm_word(b.word)
            if not na or na != nb:
                break
            if b.end > safe_limit_s:
                break
            agree += 1

        if agree > 0:
            self.committed.extend(new_tail[:agree])
        self.prev_uncommitted = new_tail[agree:]

        emitted_finals, trim_samples = self._maybe_extract_final(abs_words, audio_duration_s)

        confirmed_text = join_words(self.committed)
        pending_text = join_words(self.prev_uncommitted)
        return StepResult(
            confirmed_text=confirmed_text,
            pending_text=pending_text,
            emitted_finals=emitted_finals,
            trim_samples=trim_samples,
        )

    def _maybe_extract_final(self, abs_words, audio_duration_s):
        """若已确认词中出现完整句子，或长语音超过阈值，提取终稿并计算精确裁剪采样数。"""
        if not self.committed:
            return [], 0

        # 情况 1：已确认词中存在完整句末标点，且其后已出现后续词（确认未停顿，直接在两词间隙裁切）
        cut_idx = None
        for i, w in enumerate(self.committed):
            if _is_sentence_end(w.word):
                has_following = (i < len(self.committed) - 1) or bool(self.prev_uncommitted)
                local_end = w.end - self.buffer_offset_s
                if has_following and local_end >= 0.8:
                    cut_idx = i

        # 情况 2：无标点超长连续独白超过 trim_threshold_s，在自然从句边界切分（绝不截断单词）
        if cut_idx is None and audio_duration_s >= self.trim_threshold_s:
            max_cut_local = audio_duration_s - 1.5
            min_cut_local = 2.5
            # 优先逗号/分号/冒号
            for i, w in enumerate(self.committed):
                le = w.end - self.buffer_offset_s
                if min_cut_local <= le <= max_cut_local and w.word.endswith((",", ";", ":")):
                    cut_idx = i
            # 次选连词之前
            if cut_idx is None:
                for i in range(1, len(self.committed)):
                    le = self.committed[i - 1].end - self.buffer_offset_s
                    if min_cut_local <= le <= max_cut_local and norm_word(self.committed[i].word) in _CLAUSE_CONJ:
                        cut_idx = i - 1
            # 兜底：选安全区最后一个已确认词
            if cut_idx is None:
                for i, w in enumerate(self.committed):
                    le = w.end - self.buffer_offset_s
                    if min_cut_local <= le <= max_cut_local:
                        cut_idx = i

        if cut_idx is None:
            return [], 0

        emit_words = self.committed[:cut_idx + 1]
        rest_committed = self.committed[cut_idx + 1:]
        next_word = rest_committed[0] if rest_committed else (
            self.prev_uncommitted[0] if self.prev_uncommitted else None
        )

        # 裁切点优先取相邻两词的静默中点；若后面尚无新词则精确裁到句尾词结束（留微小安全余量）
        last_w = emit_words[-1]
        if next_word is not None and next_word.start > last_w.end:
            cut_abs_s = 0.5 * (last_w.end + next_word.start)
            max_cut_s = audio_duration_s - 0.10
        else:
            cut_abs_s = last_w.end + 0.04
            max_cut_s = audio_duration_s - 0.02

        cut_local_s = max(0.0, min(cut_abs_s - self.buffer_offset_s, max_cut_s))
        trim_samples = int(cut_local_s * self.sr)
        if trim_samples <= 0:
            return [], 0

        # 终稿优先取本轮完整上下文 abs_words 中截至裁切点的词序列（补回早期短窗漏掉的句首轻音词如 "The"）
        full_emit = [w for w in abs_words if w.end <= cut_abs_s + 0.05]
        final_words = full_emit if len(full_emit) >= len(emit_words) else emit_words

        text = join_words(final_words)
        self.last_emitted_tail = final_words[-5:]
        self.committed = rest_committed
        return ([text] if text else []), trim_samples

    def notify_trimmed(self, actual_trimmed_samples):
        """VAD 实际裁剪后同步推进窗口偏移。"""
        if actual_trimmed_samples > 0:
            self.buffer_offset_s += actual_trimmed_samples / float(self.sr)

    def finalize_words(self, raw_words):
        """VAD 停顿收尾时：对剩余窗口的完整识别结果做接缝去重并返回干净文本。"""
        abs_words = [
            WordToken(
                start=self.buffer_offset_s + float(w.start),
                end=self.buffer_offset_s + float(w.end),
                word=str(w.word).strip(),
                prob=float(getattr(w, "prob", 1.0)),
                leading_space=bool(getattr(w, "leading_space", True)),
            )
            for w in raw_words
            if str(w.word).strip()
        ]
        cleaned = self.strip_seam_overlap(abs_words)
        text = join_words(cleaned)
        if cleaned:
            self.last_emitted_tail = cleaned[-5:]
        self.committed = []
        self.prev_uncommitted = []
        self.buffer_offset_s = 0.0
        return text, cleaned
