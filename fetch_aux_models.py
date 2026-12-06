"""一键下载并校验辅助 ONNX 模型（纯本地，无需 PyTorch，总计 ~34 MiB）。

包含两枚轻量 CPU 模型（放进 models/aux_models/，避开 Windows 保留设备名 aux）：
  1. campplus_voxceleb.onnx (28.2 MiB) — 3D-Speaker CAM++ 英文声纹，实时说话人分离 (S1/S2/...)
  2. ced_tiny.int8.onnx      (5.85 MiB) — CED-tiny INT8 AudioSet 527 类，(BGM) 音乐与强伴唱拦截

用法：
  python fetch_aux_models.py             # 自动下载（支持直连失败时切换镜像）
  python fetch_aux_models.py --check     # 仅检查本地模型是否完整可用
  python fetch_aux_models.py --force     # 强制重新下载
"""
import argparse
import os
import sys
import tarfile
import tempfile
import urllib.request

import config as cfgmod

AUX_DIR = os.path.join(cfgmod.APP_DIR, "models", "aux_models")

CAMP_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
)
CED_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "audio-tagging-models/sherpa-onnx-ced-tiny-audio-tagging-2024-04-19.tar.bz2"
)
MIRROR_PREFIXES = ("", "https://gh-proxy.com/")


def _download_with_progress(urls, dst, label):
    last_err = None
    for url in urls:
        tmp = dst + ".part"
        try:
            print(f"[download] {label}: {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                got = 0
                while True:
                    buf = resp.read(262144)
                    if not buf:
                        break
                    out.write(buf)
                    got += len(buf)
                    if total > 0:
                        pct = min(100.0, got * 100.0 / total)
                        print(f"\r  进度: {got / 1048576:5.1f} / {total / 1048576:5.1f} MiB ({pct:5.1f}%)", end="", flush=True)
                    else:
                        print(f"\r  已下载: {got / 1048576:5.1f} MiB", end="", flush=True)
            print()
            os.replace(tmp, dst)
            return
        except Exception as e:
            last_err = e
            print(f"\n  [warn] 下载失败，尝试备用源: {e}")
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
    raise RuntimeError(f"下载 {label} 失败: {last_err}")


def _verify_onnx(path):
    if not os.path.isfile(path) or os.path.getsize(path) < 100_000:
        return False, "文件缺失或损坏"
    try:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        return True, f"{os.path.getsize(path) / 1048576:.2f} MiB"
    except Exception as e:
        return False, f"ONNX 加载失败: {e}"


def check_models():
    items = [
        ("CAM++ 说话人声纹", os.path.join(AUX_DIR, "campplus_voxceleb.onnx")),
        ("CED-tiny 音乐/伴唱分类", os.path.join(AUX_DIR, "ced_tiny.int8.onnx")),
    ]
    all_ok = True
    for name, path in items:
        ok, detail = _verify_onnx(path)
        tag = "OK  " if ok else "MISS"
        print(f"  [{tag}] {name:<22} -> {os.path.relpath(path, cfgmod.APP_DIR)} ({detail})")
        all_ok = all_ok and ok
    return all_ok


def main():
    p = argparse.ArgumentParser(description="Download lightweight ONNX models for BGM & Speaker Diarization")
    p.add_argument("--check", action="store_true", help="only check whether local models are ready")
    p.add_argument("--force", action="store_true", help="re-download even if files already exist")
    p.add_argument("--mirror", default="", help="optional GitHub mirror prefix, e.g. https://gh-proxy.com/")
    args = p.parse_args()

    if args.check:
        print("检查辅助 ONNX 模型状态:")
        sys.exit(0 if check_models() else 1)

    os.makedirs(AUX_DIR, exist_ok=True)
    prefixes = (args.mirror,) + MIRROR_PREFIXES if args.mirror else MIRROR_PREFIXES

    camp_dst = os.path.join(AUX_DIR, "campplus_voxceleb.onnx")
    if args.force or not _verify_onnx(camp_dst)[0]:
        _download_with_progress([pref + CAMP_URL for pref in prefixes], camp_dst, "CAM++ 声纹模型")
    else:
        print(f"[skip] 已存在且有效: {os.path.relpath(camp_dst, cfgmod.APP_DIR)}")

    ced_dst = os.path.join(AUX_DIR, "ced_tiny.int8.onnx")
    lbl_dst = os.path.join(AUX_DIR, "audioset_labels.csv")
    if args.force or not _verify_onnx(ced_dst)[0]:
        fd, tar_tmp = tempfile.mkstemp(suffix=".tar.bz2")
        os.close(fd)
        try:
            _download_with_progress([pref + CED_URL for pref in prefixes], tar_tmp, "CED-tiny 音频事件模型")
            print("[extract] 解压 model.int8.onnx -> ced_tiny.int8.onnx ...")
            with tarfile.open(tar_tmp, "r:bz2") as tf:
                for m in tf.getmembers():
                    base = os.path.basename(m.name)
                    if base == "model.int8.onnx":
                        with tf.extractfile(m) as src, open(ced_dst, "wb") as out:
                            out.write(src.read())
                    elif base == "class_labels_indices.csv":
                        with tf.extractfile(m) as src, open(lbl_dst, "wb") as out:
                            out.write(src.read())
        finally:
            try:
                os.remove(tar_tmp)
            except OSError:
                pass
    else:
        print(f"[skip] 已存在且有效: {os.path.relpath(ced_dst, cfgmod.APP_DIR)}")

    print("\n校验结果:")
    if not check_models():
        sys.exit(1)
    print("全部辅助 ONNX 模型已就绪！重启程序即可生效 (BGM) 识别与实时说话人分离。")


if __name__ == "__main__":
    main()
