"""离线英汉词库构建脚本：将开源 MIT 协议 ECDICT CSV 编译为精简高速的 data/dict.db。

用法：
  python build_dict.py                      # 自动下载 ECDICT 并构建 data/dict.db
  python build_dict.py --csv path/to.csv    # 从本地 CSV 离线构建
  python build_dict.py --all                # 收录全量词条（默认仅收录常用/考纲约 6~8 万核心词，体积约 10MB）
"""
import argparse
import csv
import io
import os
import re
import sqlite3
import sys
import time
import urllib.request

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(APP_DIR, "data", "dict.db")
ECDICT_URLS = [
    "https://raw.githubusercontent.com/skywind3000/ECDICT/master/ecdict.csv",
    "https://ghfast.top/https://raw.githubusercontent.com/skywind3000/ECDICT/master/ecdict.csv",
]

_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'\-]{0,36}$")
_EXAM_TAGS = {"zk", "gk", "cet4", "cet6", "ky", "ielts", "toefl", "gre"}


def _to_int(val):
    try:
        return int(val)
    except Exception:
        return 0


def _keep_row(word, translation, collins, oxford, tag, bnc, frq, include_all):
    if not word or not translation:
        return False
    if not _WORD_RE.match(word):
        return False
    if include_all:
        return True
    tags = set((tag or "").lower().split())
    if tags & _EXAM_TAGS:
        return True
    if oxford > 0 or collins >= 1:
        return True
    if (0 < bnc <= 35000) or (0 < frq <= 35000):
        return True
    return False


def _parse_exchange(exchange, base_word):
    """解析 ECDICT 的 exchange 字段，提取 (变形词 -> 原型) 映射。

    ECDICT 格式如：p:went/d:gone/i:going/3:goes/s:books/r:better/t:best/0:go
    """
    out = []
    if not exchange:
        return out
    base = base_word.lower()
    for part in exchange.split("/"):
        if ":" not in part:
            continue
        code, val = part.split(":", 1)
        val = val.strip().lower()
        if not val or not _WORD_RE.match(val):
            continue
        if code in ("p", "d", "i", "3", "s", "r", "t") and val != base:
            out.append((val, base))
        elif code == "0" and val != base:
            # 0 表示当前词的原型是 val
            out.append((base, val))
    return out


def _open_csv_stream(csv_path):
    if csv_path:
        print(f"[dict] 读取本地 CSV: {csv_path}")
        return open(csv_path, "r", encoding="utf-8-sig", newline="")

    last_err = None
    for url in ECDICT_URLS:
        try:
            print(f"[dict] 下载 ECDICT: {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "LexWave/2.0"})
            resp = urllib.request.urlopen(req, timeout=30)
            return io.TextIOWrapper(resp, encoding="utf-8-sig", newline="")
        except Exception as e:
            last_err = e
            print(f"[dict] 下载失败，尝试下一个源: {e}", file=sys.stderr)
    raise RuntimeError(f"无法下载 ECDICT: {last_err}")


def build_database(out_path=DEFAULT_OUT, csv_path="", include_all=False):
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    conn = sqlite3.connect(tmp_path)
    cur = conn.cursor()
    cur.executescript("""
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;

        CREATE TABLE entries (
            word TEXT PRIMARY KEY,
            display TEXT NOT NULL,
            phonetic TEXT DEFAULT '',
            translation TEXT NOT NULL,
            definition TEXT DEFAULT '',
            pos TEXT DEFAULT '',
            collins INTEGER DEFAULT 0,
            oxford INTEGER DEFAULT 0,
            tag TEXT DEFAULT '',
            bnc INTEGER DEFAULT 0,
            frq INTEGER DEFAULT 0,
            exchange TEXT DEFAULT ''
        );

        CREATE TABLE lemmas (
            inflected TEXT PRIMARY KEY,
            lemma TEXT NOT NULL
        );

        CREATE TABLE meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );
    """)

    kept = {}       # word_lower -> tuple
    lemma_map = {}  # inflected -> lemma
    total_rows = 0

    stream = _open_csv_stream(csv_path)
    try:
        reader = csv.DictReader(stream)
        for row in reader:
            total_rows += 1
            raw_word = (row.get("word") or "").strip()
            translation = (row.get("translation") or "").strip().replace("\\n", "\n")
            collins = _to_int(row.get("collins"))
            oxford = _to_int(row.get("oxford"))
            tag = (row.get("tag") or "").strip().lower()
            bnc = _to_int(row.get("bnc"))
            frq = _to_int(row.get("frq"))
            exchange = (row.get("exchange") or "").strip()

            if not _keep_row(raw_word, translation, collins, oxford, tag, bnc, frq, include_all):
                # 即使该变形词本身不在核心词表，也采集其 0:lemma 映射（如不规则变位）
                if exchange and raw_word and _WORD_RE.match(raw_word):
                    for infl, lem in _parse_exchange(exchange, raw_word):
                        lemma_map.setdefault(infl, lem)
                continue

            key = raw_word.lower()
            # 若同一小写词存在多个大小写版本，优先保留全小写或考纲/星级更高的词条
            prev = kept.get(key)
            if prev is not None:
                prev_score = (prev[1] == key, bool(prev[8]), prev[6], prev[7])
                curr_score = (raw_word == key, bool(tag), collins, oxford)
                if curr_score <= prev_score:
                    continue

            phonetic = (row.get("phonetic") or "").strip()
            definition = (row.get("definition") or "").strip().replace("\\n", "\n")
            pos = (row.get("pos") or "").strip()
            kept[key] = (
                key, raw_word, phonetic, translation, definition,
                pos, collins, oxford, tag, bnc, frq, exchange,
            )
            for infl, lem in _parse_exchange(exchange, raw_word):
                lemma_map.setdefault(infl, lem)
    finally:
        stream.close()

    # 只保留目标原型确实存在于 entries 里的词形映射，保持库精简准确
    valid_lemmas = [(infl, lem) for infl, lem in lemma_map.items() if lem in kept and infl != lem]

    cur.executemany(
        "INSERT OR REPLACE INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        kept.values(),
    )
    cur.executemany(
        "INSERT OR REPLACE INTO lemmas VALUES (?,?)",
        valid_lemmas,
    )
    cur.executemany(
        "INSERT OR REPLACE INTO meta VALUES (?,?)",
        [
            ("source", "ECDICT (MIT License)"),
            ("entries_count", str(len(kept))),
            ("lemmas_count", str(len(valid_lemmas))),
            ("built_at", time.strftime("%Y-%m-%d %H:%M:%S")),
        ],
    )
    cur.execute("CREATE INDEX idx_entries_tag ON entries(tag)")
    conn.commit()
    cur.execute("VACUUM")
    conn.close()

    os.replace(tmp_path, out_path)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(
        f"[dict] 完成: 扫描 {total_rows:,} 行 -> 收录 {len(kept):,} 词条 + {len(valid_lemmas):,} 词形映射，"
        f"文件 {mb:.2f} MiB，耗时 {time.perf_counter() - t0:.2f}s"
    )
    return out_path


def main():
    p = argparse.ArgumentParser(description="Build offline SQLite dictionary from ECDICT")
    p.add_argument("--out", default=DEFAULT_OUT, help="output sqlite db path")
    p.add_argument("--csv", default="", help="optional local ecdict.csv path")
    p.add_argument("--all", action="store_true", help="include all single words instead of core subset")
    args = p.parse_args()
    build_database(out_path=args.out, csv_path=args.csv, include_all=args.all)


if __name__ == "__main__":
    main()
