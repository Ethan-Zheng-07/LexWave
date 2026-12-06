"""音频捕获：主进程侧。

捕获跑在子进程（audio_worker.py），本文件只负责进程管理与 PCM 读取。
子进程崩溃会自动重启；队列满时丢最旧帧，保证实时性不被阻塞。
"""
import os
import queue
import subprocess
import sys
import threading
import time

import numpy as np

import config as cfgmod

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "audio_worker.py")


def _sc():
    import soundcard
    return soundcard


def list_speakers():
    return [{"id": str(s.id), "name": s.name} for s in _sc().all_speakers()]


def list_loopbacks():
    return [{"id": str(m.id), "name": m.name} for m in _sc().all_microphones(include_loopback=True)]


def list_mics():
    return [{"id": str(m.id), "name": m.name} for m in _sc().all_microphones(include_loopback=False)]


def _read_exact(stream, size):
    """从无缓冲管道读满恰好 size 字节，防止短读造成 float32 字节错位。"""
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


class AudioCapture(threading.Thread):
    def __init__(self, out_q, kind="system", device_id=None, sr=16000, block_ms=100, on_error=None):
        super().__init__(daemon=True)
        self.out_q = out_q
        self.kind = kind
        self.device_id = device_id or ""
        self.sr = sr
        self.block = max(160, int(sr * block_ms / 1000))
        self.chunk_bytes = self.block * 4
        self.on_error = on_error
        self._proc = None
        self._stop_ev = threading.Event()
        self.error = None
        self._errpath = os.path.join(cfgmod.APP_DIR, "audio_worker.err.log")
        self._errfile = None

    def stop(self):
        self._stop_ev.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    # ---------- 内部 ----------
    def _spawn(self):
        if getattr(sys, "frozen", False):
            cmd = [sys.executable, "--audio-worker",
                   "--kind", self.kind, "--device", self.device_id,
                   "--sr", str(self.sr), "--block", str(self.block),
                   "--ppid", str(os.getpid())]
        else:
            cmd = [sys.executable, "-u", WORKER,
                   "--kind", self.kind, "--device", self.device_id,
                   "--sr", str(self.sr), "--block", str(self.block),
                   "--ppid", str(os.getpid())]
        creationflags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        return subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=self._errfile,
            bufsize=0, creationflags=creationflags,
        )

    def _run_once(self):
        """跑一段捕获，返回 True 表示正常结束（不重启）。"""
        try:
            self._proc = self._spawn()
        except Exception as e:
            self.error = f"启动捕获进程失败: {e}"
            if self.on_error:
                try:
                    self.on_error(self.error)
                except Exception:
                    pass
            return True

        out = self._proc.stdout
        try:
            while not self._stop_ev.is_set():
                try:
                    data = _read_exact(out, self.chunk_bytes)
                except Exception as e:
                    self.error = f"读取音频失败: {e}"
                    return False
                if data is None:
                    return False
                arr = np.frombuffer(data, dtype=np.float32).copy()
                try:
                    self.out_q.put(arr, timeout=0.3)
                except queue.Full:
                    # 队列堵了说明处理不过来，丢最旧的一帧保实时
                    try:
                        self.out_q.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self.out_q.put_nowait(arr)
                    except queue.Full:
                        pass
        finally:
            if self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            try:
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        return False

    # ---------- 主循环 ----------
    def run(self):
        try:
            self._errfile = open(self._errpath, "wb")
        except Exception:
            self._errfile = subprocess.DEVNULL

        backoff = 1.0
        while not self._stop_ev.is_set():
            started = time.monotonic()
            clean_exit = self._run_once()
            if clean_exit or self._stop_ev.is_set():
                break
            if time.monotonic() - started >= 5.0:
                backoff = 1.0
            # 崩了，等一会儿重启，别把 CPU 打爆
            self._stop_ev.wait(backoff)
            backoff = min(backoff * 1.5, 5.0)

        try:
            if self._errfile not in (None, subprocess.DEVNULL):
                self._errfile.close()
        except Exception:
            pass
        if not self._stop_ev.is_set() and not self.error:
            try:
                if os.path.exists(self._errpath):
                    with open(self._errpath, "rb") as f:
                        tail = f.read()[-400:]
                    if tail:
                        self.error = tail.decode("utf-8", "ignore")
            except Exception:
                pass
