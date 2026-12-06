"""音频捕获子进程：只跑 soundcard，PCM 走 stdout。

主进程（Qt）不 import soundcard，避免 COM 线程模式冲突。
未指定设备时自动跟随系统默认输出/输入，切换蓝牙/外置声卡或设备断开后自动重连；
主进程退出导致 stdout 管道关闭时立即退出，不留孤儿进程。
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import soundcard as sc

_warn_cls = getattr(sc, "SoundcardRuntimeWarning", None)
if _warn_cls is not None:
    warnings.filterwarnings("ignore", category=_warn_cls)


def _parent_alive(ppid):
    if not ppid:
        return True
    try:
        if os.name == "nt":
            import ctypes
            SYNCHRONIZE = 0x00100000
            WAIT_TIMEOUT = 0x00000102
            ERROR_ACCESS_DENIED = 5
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(SYNCHRONIZE, False, int(ppid))
            if not h:
                return k32.GetLastError() == ERROR_ACCESS_DENIED
            try:
                return k32.WaitForSingleObject(h, 0) == WAIT_TIMEOUT
            finally:
                k32.CloseHandle(h)
        os.kill(int(ppid), 0)
        return True
    except Exception:
        return True


def _resolve(kind, device_id):
    if kind == "mic":
        if device_id:
            for m in sc.all_microphones(include_loopback=False):
                if str(m.id) == device_id or m.name == device_id:
                    return m, str(m.id)
        m = sc.default_microphone()
        return m, str(m.id)
    if device_id:
        for m in sc.all_microphones(include_loopback=True):
            if str(m.id) == device_id or m.name == device_id:
                return m, str(m.id)
    spk = sc.default_speaker()
    return sc.get_microphone(id=str(spk.id), include_loopback=True), str(spk.id)


def _default_id(kind):
    if kind == "mic":
        return str(sc.default_microphone().id)
    return str(sc.default_speaker().id)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", default="system", choices=["system", "mic"])
    p.add_argument("--device", default="")
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--block", type=int, default=1600)
    p.add_argument("--ppid", type=int, default=0)
    args = p.parse_args()

    out = sys.stdout.buffer
    follow = not args.device
    consecutive_errors = 0

    while _parent_alive(args.ppid):
        try:
            src, dev_id = _resolve(args.kind, args.device or None)
        except Exception as e:
            consecutive_errors += 1
            print(f"resolve failed: {e}", file=sys.stderr, flush=True)
            if not _parent_alive(args.ppid):
                return 0
            time.sleep(1.5 if consecutive_errors > 1 else 1.0)
            continue

        try:
            with src.recorder(samplerate=args.sr, channels=1, blocksize=args.block) as rec:
                consecutive_errors = 0
                print(f"opened {args.kind}: {src.name}", file=sys.stderr, flush=True)
                last_check = time.monotonic()
                while True:
                    data = rec.record(numframes=args.block)
                    if data is not None:
                        mono = np.asarray(data, dtype=np.float32).reshape(-1)
                        if mono.size:
                            if not np.isfinite(mono).all():
                                mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
                            # 主进程关闭导致 stdout 断管时直接退出，避免孤儿死循环
                            try:
                                out.write(mono.tobytes())
                                out.flush()
                            except (BrokenPipeError, OSError):
                                os._exit(0)
                    # 每 1 秒检查一次系统默认设备（耗时 <1ms），切蓝牙/外置设备或麦克风都能及时跟进
                    now = time.monotonic()
                    if follow and (now - last_check) >= 1.0:
                        last_check = now
                        try:
                            if _default_id(args.kind) != dev_id:
                                print("device changed, reopening", file=sys.stderr, flush=True)
                                break
                        except Exception:
                            # 设备切换瞬间查询可能报错，留给下一拍或当前流异常重连
                            pass
        except KeyboardInterrupt:
            return 0
        except Exception as e:
            consecutive_errors += 1
            print(f"record failed: {e}", file=sys.stderr, flush=True)
            if not _parent_alive(args.ppid):
                return 0
            # 当前音频管线中断（如蓝牙断开/切模式/热插拔），短等后重新扫描最新默认设备
            time.sleep(1.5 if consecutive_errors > 1 else 1.0)

    return 0


if __name__ == "__main__":
    sys.exit(main())
