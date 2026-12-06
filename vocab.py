"""离线英汉词库 + 形态还原 + SQLite 生词本与字幕历史存储。

纯 Python 标准库（sqlite3 / csv / re），零额外依赖：
- OfflineDict : 读取 data/dict.db（由 build_dict.py 从 MIT 协议 ECDICT 编译），毫秒级查词、
                不规则词形还原与考纲分级高亮集合（CET-4/CET-6/考研/IELTS/TOEFL/GRE/自定义）。
- StudyStore  : 持久化 data/study.db，管理生词本（含原句上下文与 Anki/CSV 导出）、
                自定义词表导入（.txt/.csv/.docx）及实时字幕历史记录。
"""
import csv
from dataclasses import dataclass, field
import os
import re
import sqlite3
import threading
import time

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
DEFAULT_DICT_PATH = os.path.join(DATA_DIR, "dict.db")
DEFAULT_STUDY_PATH = os.path.join(DATA_DIR, "study.db")

_CLEAN_EDGE_RE = re.compile(r"^[^A-Za-z]+|[^A-Za-z]+$")
_WORD_EXTRACT_RE = re.compile(r"\b[A-Za-z][A-Za-z'\-]{1,32}\b")

HIGHLIGHT_LEVELS = [
    ("off", "关闭词表高亮"),
    ("cet4", "CET-4 四级"),
    ("cet6", "CET-6 六级"),
    ("ky", "考研核心"),
    ("ielts", "IELTS 雅思"),
    ("toefl", "TOEFL 托福"),
    ("gre", "GRE 进阶"),
    ("custom", "自定义词表"),
]

TAG_LABELS = {
    "zk": "中考",
    "gk": "高考",
    "cet4": "CET-4",
    "cet6": "CET-6",
    "ky": "考研",
    "ielts": "IELTS",
    "toefl": "TOEFL",
    "gre": "GRE",
    "oxford": "牛津3000",
}

_STOP_WORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
    "been", "were", "was", "are", "not", "but", "what", "when", "where", "who",
    "why", "how", "your", "you", "they", "them", "their", "our", "his", "her",
    "she", "him", "its", "will", "would", "could", "should", "can", "may",
    "might", "must", "shall", "about", "there", "which", "just", "very", "also",
    "more", "most", "some", "any", "into", "onto", "only", "than", "then",
    "make", "made", "like", "time", "know", "knew", "take", "took", "come",
    "came", "good", "well", "work", "even", "much", "many", "here", "over",
    "such", "back", "after", "before", "first", "still", "because", "really",
    "think", "going", "want", "need", "look", "give", "said", "says", "tell",
    "told", "very", "thing", "things", "people", "right", "great", "little",
    "every", "other", "another", "between", "through", "under", "again",
})


def clean_word(raw):
    s = (raw or "").replace("’", "'").replace("‘", "'").strip()
    return _CLEAN_EDGE_RE.sub("", s)


def _morph_candidates(word):
    """规则词形还原候选（作为 lemmas 查表未命中时的补充）。"""
    cands = []
    w = word.lower()
    if w.endswith("'s") and len(w) > 3:
        cands.append(w[:-2])
    if w.endswith("ies") and len(w) > 4:
        cands.append(w[:-3] + "y")
    if w.endswith("ves") and len(w) > 4:
        cands.extend([w[:-3] + "f", w[:-3] + "fe"])
    if w.endswith("es") and len(w) > 3:
        cands.append(w[:-2])
    if w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
        cands.append(w[:-1])
    if w.endswith("ied") and len(w) > 4:
        cands.append(w[:-3] + "y")
    if w.endswith("ed") and len(w) > 4:
        stem = w[:-2]
        cands.extend([stem, stem + "e"])
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            cands.append(stem[:-1])
    if w.endswith("ing") and len(w) > 5:
        stem = w[:-3]
        cands.extend([stem, stem + "e"])
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            cands.append(stem[:-1])
        if stem.endswith("y"):
            cands.append(stem[:-1] + "ie")
    if w.endswith("ier") and len(w) > 4:
        cands.append(w[:-3] + "y")
    if w.endswith("er") and len(w) > 4:
        stem = w[:-2]
        cands.extend([stem, stem + "e"])
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            cands.append(stem[:-1])
    if w.endswith("iest") and len(w) > 5:
        cands.append(w[:-4] + "y")
    if w.endswith("est") and len(w) > 5:
        stem = w[:-3]
        cands.extend([stem, stem + "e"])
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            cands.append(stem[:-1])
    if w.endswith("ily") and len(w) > 5:
        cands.append(w[:-3] + "y")
    if w.endswith("ly") and len(w) > 4:
        cands.extend([w[:-2], w[:-2] + "e"])
    if "-" in w:
        cands.append(w.replace("-", ""))
    # 去重保序
    seen = set()
    out = []
    for c in cands:
        if c and c != w and c not in seen:
            seen.add(c)
            out.append(c)
    return out


@dataclass
class WordEntry:
    word: str
    display: str
    queried: str
    phonetic: str = ""
    translation: str = ""
    definition: str = ""
    tags: list = field(default_factory=list)
    collins: int = 0
    oxford: int = 0
    bnc: int = 0
    frq: int = 0

    @property
    def is_redirect(self):
        return clean_word(self.queried).lower() != self.word.lower()

    def formatted_tags(self):
        out = []
        for t in self.tags:
            if t in TAG_LABELS:
                out.append(TAG_LABELS[t])
        if self.oxford and "牛津3000" not in out:
            out.append("牛津3000")
        if self.collins > 0:
            out.append(f"★{self.collins}")
        return out


class OfflineDict:
    """只读离线 SQLite 词典封装。"""

    def __init__(self, db_path=DEFAULT_DICT_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = None
        self._hl_cache = {}
        self._open()

    def _open(self):
        if not os.path.isfile(self.db_path):
            return
        try:
            uri = f"file:{self.db_path}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        except Exception:
            try:
                self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
                self._conn.row_factory = sqlite3.Row
            except Exception:
                self._conn = None

    @property
    def available(self):
        return self._conn is not None

    def close(self):
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def stats(self):
        if not self.available:
            return {"available": False, "entries": 0, "lemmas": 0, "path": self.db_path}
        with self._lock:
            rows = dict(self._conn.execute("SELECT key, value FROM meta").fetchall())
        return {
            "available": True,
            "entries": int(rows.get("entries_count", 0)),
            "lemmas": int(rows.get("lemmas_count", 0)),
            "source": rows.get("source", ""),
            "built_at": rows.get("built_at", ""),
            "path": self.db_path,
        }

    def _fetch_entry(self, key, queried):
        row = self._conn.execute(
            "SELECT word, display, phonetic, translation, definition, collins, oxford, tag, bnc, frq "
            "FROM entries WHERE word = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        tags = [t for t in (row["tag"] or "").split() if t]
        return WordEntry(
            word=row["word"],
            display=row["display"],
            queried=queried,
            phonetic=row["phonetic"] or "",
            translation=row["translation"] or "",
            definition=row["definition"] or "",
            tags=tags,
            collins=int(row["collins"] or 0),
            oxford=int(row["oxford"] or 0),
            bnc=int(row["bnc"] or 0),
            frq=int(row["frq"] or 0),
        )

    def lookup(self, raw_word):
        """查词并自动还原词形（含不规则变位），未找到返回 None。"""
        if not self.available:
            return None
        cleaned = clean_word(raw_word)
        if not cleaned:
            return None
        key = cleaned.lower()

        with self._lock:
            # 1. 精确命中
            ent = self._fetch_entry(key, cleaned)
            if ent is not None:
                return ent
            # 2. 查 lemmas 不规则/规则变形表
            lrow = self._conn.execute(
                "SELECT lemma FROM lemmas WHERE inflected = ?", (key,)
            ).fetchone()
            if lrow is not None:
                ent = self._fetch_entry(lrow["lemma"], cleaned)
                if ent is not None:
                    return ent
            # 3. 规则形态还原兜底
            for cand in _morph_candidates(key):
                ent = self._fetch_entry(cand, cleaned)
                if ent is not None:
                    return ent
                lrow = self._conn.execute(
                    "SELECT lemma FROM lemmas WHERE inflected = ?", (cand,)
                ).fetchone()
                if lrow is not None:
                    ent = self._fetch_entry(lrow["lemma"], cleaned)
                    if ent is not None:
                        return ent
        return None

    def get_highlight_set(self, level, custom_words=None):
        """返回需在实时字幕中高亮的词形集合（含常见变位，已剔除基础停用词）。"""
        level = (level or "off").strip().lower()
        if level == "off":
            return frozenset()
        if level == "custom":
            base = {clean_word(w).lower() for w in (custom_words or []) if len(clean_word(w)) >= 3}
            base -= _STOP_WORDS
            if not base or not self.available:
                return frozenset(base)
            return self._expand_inflections(base)

        if not self.available:
            return frozenset()
        if level in self._hl_cache:
            return self._hl_cache[level]

        # 排除更低学段基础词，避免整屏刷黄
        exclude = {"zk"} if level == "cet4" else {"zk", "gk"}
        base = set()
        with self._lock:
            cur = self._conn.execute("SELECT word, tag FROM entries WHERE tag != ''")
            for word, tag_str in cur:
                if len(word) < 3 or word in _STOP_WORDS:
                    continue
                tags = set(tag_str.split())
                if level in tags and not (tags & exclude):
                    base.add(word)
        expanded = self._expand_inflections(base)
        self._hl_cache[level] = expanded
        return expanded

    def _expand_inflections(self, base_set):
        if not base_set:
            return frozenset()
        out = set(base_set)
        with self._lock:
            for infl, lem in self._conn.execute("SELECT inflected, lemma FROM lemmas"):
                if lem in base_set and len(infl) >= 3 and infl not in _STOP_WORDS:
                    out.add(infl)
        return frozenset(out)


def _srt_ts(sec):
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60.0
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


class StudyStore:
    """用户学习数据持久化：生词本 + 自定义词表 + 实时字幕历史记录。"""

    def __init__(self, db_path=DEFAULT_STUDY_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        with self._lock:
            self._conn.executescript("""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS vocab (
                    word TEXT PRIMARY KEY,
                    display TEXT NOT NULL,
                    phonetic TEXT DEFAULT '',
                    translation TEXT DEFAULT '',
                    tags TEXT DEFAULT '',
                    context TEXT DEFAULT '',
                    lookup_count INTEGER DEFAULT 1,
                    saved INTEGER DEFAULT 1,
                    note TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS custom_words (
                    word TEXT PRIMARY KEY,
                    source TEXT DEFAULT '',
                    added_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    lane TEXT DEFAULT 'system',
                    text TEXT NOT NULL,
                    seconds REAL DEFAULT 0.0,
                    model TEXT DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_history_ts ON history(ts DESC);
                CREATE INDEX IF NOT EXISTS idx_vocab_updated ON vocab(updated_at DESC);
            """)
            self._conn.commit()

    def close(self):
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # ---------- 生词本 ----------
    def save_word(self, entry, context=""):
        """收藏或更新生词（自动累计查词次数并更新原句上下文）。"""
        now = time.time()
        word = entry.word.lower()
        tags = " ".join(entry.tags or [])
        with self._lock:
            row = self._conn.execute("SELECT lookup_count FROM vocab WHERE word = ?", (word,)).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO vocab (word, display, phonetic, translation, tags, context, "
                    "lookup_count, saved, note, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 1, 1, '', ?, ?)",
                    (word, entry.display, entry.phonetic, entry.translation, tags,
                     (context or "").strip(), now, now),
                )
            else:
                self._conn.execute(
                    "UPDATE vocab SET saved = 1, lookup_count = lookup_count + 1, "
                    "context = CASE WHEN ? != '' THEN ? ELSE context END, "
                    "translation = CASE WHEN ? != '' THEN ? ELSE translation END, "
                    "phonetic = CASE WHEN ? != '' THEN ? ELSE phonetic END, "
                    "updated_at = ? WHERE word = ?",
                    (context, (context or "").strip(),
                     entry.translation, entry.translation,
                     entry.phonetic, entry.phonetic, now, word),
                )
            self._conn.commit()

    def unsave_word(self, word):
        key = clean_word(word).lower()
        with self._lock:
            self._conn.execute("DELETE FROM vocab WHERE word = ?", (key,))
            self._conn.commit()

    def is_saved(self, word):
        key = clean_word(word).lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM vocab WHERE word = ? AND saved = 1", (key,)
            ).fetchone()
            return row is not None

    def saved_words_set(self):
        with self._lock:
            rows = self._conn.execute("SELECT word FROM vocab WHERE saved = 1").fetchall()
            return frozenset(r["word"] for r in rows)

    def vocab_count(self):
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM vocab WHERE saved = 1").fetchone()[0])

    def list_vocab(self, search="", limit=500):
        q = (search or "").strip()
        with self._lock:
            if q:
                pat = f"%{q}%"
                rows = self._conn.execute(
                    "SELECT * FROM vocab WHERE saved = 1 AND "
                    "(word LIKE ? OR translation LIKE ? OR context LIKE ? OR note LIKE ?) "
                    "ORDER BY updated_at DESC LIMIT ?",
                    (pat, pat, pat, pat, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM vocab WHERE saved = 1 ORDER BY updated_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [dict(r) for r in rows]

    def update_note(self, word, note):
        key = clean_word(word).lower()
        with self._lock:
            self._conn.execute(
                "UPDATE vocab SET note = ?, updated_at = ? WHERE word = ?",
                ((note or "").strip(), time.time(), key),
            )
            self._conn.commit()

    def export_vocab_csv(self, out_path):
        rows = self.list_vocab(limit=100000)
        with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Word", "Phonetic", "Translation", "Tags", "Context", "Note", "Lookups", "Updated"])
            for r in rows:
                writer.writerow([
                    r["display"],
                    r["phonetic"],
                    r["translation"].replace("\n", " ; "),
                    r["tags"],
                    r["context"],
                    r["note"],
                    r["lookup_count"],
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(r["updated_at"])),
                ])
        return len(rows)

    def export_vocab_anki(self, out_path):
        """导出 Anki 可直接导入的制表符分隔卡片（Front / Back / Tags）。"""
        rows = self.list_vocab(limit=100000)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                front = r["display"]
                if r["phonetic"]:
                    front += f"  [{r['phonetic']}]"
                if r["context"]:
                    front += f"<br><small>{r['context']}</small>"
                back = r["translation"].replace("\n", "<br>")
                if r["note"]:
                    back += f"<br><i>{r['note']}</i>"
                tags = "lexwave " + (r["tags"] or "")
                front = front.replace("\t", " ").replace("\r", "").replace("\n", " ")
                back = back.replace("\t", " ").replace("\r", "").replace("\n", "<br>")
                f.write(f"{front}\t{back}\t{tags.strip()}\n")
        return len(rows)

    # ---------- 自定义词表 ----------
    def import_wordlist(self, path):
        """从 .txt / .csv / .docx 导入自定义高亮词表，返回新增/更新词数。"""
        ext = os.path.splitext(path)[1].lower()
        chunks = []
        if ext == ".docx":
            import docx
            doc = docx.Document(path)
            for p in doc.paragraphs:
                if p.text:
                    chunks.append(p.text)
            for tb in doc.tables:
                for row in tb.rows:
                    for cell in row.cells:
                        if cell.text:
                            chunks.append(cell.text)
        else:
            with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
                chunks.append(f.read())

        words = set()
        for text in chunks:
            for m in _WORD_EXTRACT_RE.findall(text):
                w = clean_word(m).lower()
                if len(w) >= 3 and w not in _STOP_WORDS:
                    words.add(w)

        now = time.time()
        src = os.path.basename(path)
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO custom_words (word, source, added_at) VALUES (?, ?, ?)",
                [(w, src, now) for w in words],
            )
            self._conn.commit()
        return len(words)

    def get_custom_words(self):
        with self._lock:
            rows = self._conn.execute("SELECT word FROM custom_words").fetchall()
            return frozenset(r["word"] for r in rows)

    def clear_custom_words(self):
        with self._lock:
            self._conn.execute("DELETE FROM custom_words")
            self._conn.commit()

    # ---------- 实时字幕历史 ----------
    def add_history(self, text, lane="system", seconds=0.0, model="", ts=None):
        text = (text or "").strip()
        if not text:
            return
        with self._lock:
            self._conn.execute(
                "INSERT INTO history (ts, lane, text, seconds, model) VALUES (?, ?, ?, ?, ?)",
                (float(ts if ts is not None else time.time()), lane, text, float(seconds or 0.0), str(model or "")),
            )
            self._conn.commit()

    def list_history(self, search="", limit=500):
        q = (search or "").strip()
        with self._lock:
            if q:
                rows = self._conn.execute(
                    "SELECT * FROM history WHERE text LIKE ? ORDER BY ts DESC LIMIT ?",
                    (f"%{q}%", int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM history ORDER BY ts DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [dict(r) for r in rows]

    def clear_history(self):
        with self._lock:
            self._conn.execute("DELETE FROM history")
            self._conn.commit()

    def export_history_txt(self, out_path, limit=5000):
        rows = list(reversed(self.list_history(limit=limit)))
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                tstr = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["ts"]))
                f.write(f"[{tstr}] {r['text']}\n")
        return len(rows)

    def export_history_srt(self, out_path, limit=5000):
        rows = list(reversed(self.list_history(limit=limit)))
        if not rows:
            return 0
        base_ts = rows[0]["ts"]
        lines = []
        for idx, r in enumerate(rows, 1):
            dur = max(0.8, float(r["seconds"] or 2.0))
            end_s = max(dur, r["ts"] - base_ts)
            start_s = max(0.0, end_s - dur)
            lines.append(f"{idx}\n{_srt_ts(start_s)} --> {_srt_ts(end_s)}\n{r['text']}\n")
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines))
        return len(rows)
