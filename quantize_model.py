"""离线 CTranslate2 Whisper 模型权重再量化工具（FP16 -> int8_float16 / int8）。

无需重新下载原始 PyTorch 权重，直接解析本地 CTranslate2 格式的 model.bin，
通过官方 WhisperSpec.optimize() 执行逐行 INT8 线性量化，将模型磁盘体积压缩约 50%
（如 large-v3-turbo: 1.62 GB -> 814 MB；small: 484 MB -> 245 MB），加载提速约 3 倍。

用法：
  python quantize_model.py models\\large-v3-turbo models\\large-v3-turbo-int8
  python quantize_model.py models\\small models\\small-int8 --quantization int8_float16
"""
import argparse
import json
import os
import shutil
import struct
import time

import numpy as np
import ctranslate2.specs.model_spec as ms
from ctranslate2.specs.whisper_spec import WhisperSpec

_CT2_DTYPES = ("float32", "int8", "int16", "int32", "float16", "bfloat16")


def _read_str(f):
    n = struct.unpack("<H", f.read(2))[0]
    return f.read(n)[:-1].decode("utf-8")


def _count_layers(variables, prefix):
    idx = []
    for k in variables:
        parts = k.split("/")
        if len(parts) >= 2 and parts[0] == prefix and parts[1].startswith("layer_") and parts[1][6:].isdigit():
            idx.append(int(parts[1][6:]))
    return max(idx) + 1


def _load_vocabulary(src_dir):
    v_json = os.path.join(src_dir, "vocabulary.json")
    v_txt = os.path.join(src_dir, "vocabulary.txt")
    if os.path.isfile(v_json):
        with open(v_json, "r", encoding="utf-8") as f:
            return json.load(f)
    if os.path.isfile(v_txt):
        with open(v_txt, "r", encoding="utf-8") as f:
            return [line.rstrip("\r\n") for line in f]
    raise FileNotFoundError(f"未找到 vocabulary.json 或 vocabulary.txt: {src_dir}")


def quantize_whisper_dir(src_dir, dst_dir, quantization="int8_float16"):
    src_dir = os.path.abspath(src_dir)
    dst_dir = os.path.abspath(dst_dir)
    if src_dir == dst_dir:
        raise ValueError("输入目录与输出目录不能相同，请指定新的目标目录。")

    src_bin = os.path.join(src_dir, "model.bin")
    if not os.path.isfile(src_bin):
        raise FileNotFoundError(f"未找到 model.bin: {src_bin}")

    t0 = time.perf_counter()
    variables = {}
    aliases = []
    with open(src_bin, "rb") as f:
        _ver = struct.unpack("<I", f.read(4))[0]
        spec_name = _read_str(f)
        _rev, nvars = struct.unpack("<II", f.read(8))
        if spec_name != "WhisperSpec":
            raise ValueError(f"仅支持 WhisperSpec 模型，当前为: {spec_name}")
        for _ in range(nvars):
            name = _read_str(f)
            rank = struct.unpack("<B", f.read(1))[0]
            dims = struct.unpack(f"<{rank}I", f.read(4 * rank))
            tid, nbytes = struct.unpack("<BI", f.read(5))
            raw = f.read(nbytes)
            dt = _CT2_DTYPES[tid]
            arr = np.frombuffer(raw, dtype=dt)[0] if rank == 0 else np.frombuffer(raw, dtype=dt).reshape(dims).copy()
            variables[name] = arr
        naliases = struct.unpack("<I", f.read(4))[0]
        for _ in range(naliases):
            aliases.append((_read_str(f), _read_str(f)))

    enc_layers = _count_layers(variables, "encoder")
    dec_layers = _count_layers(variables, "decoder")
    enc_heads = int(variables["encoder/num_heads"])
    dec_heads = int(variables["decoder/num_heads"])

    spec = WhisperSpec(enc_layers, enc_heads, dec_layers, dec_heads)
    spec.register_vocabulary(_load_vocabulary(src_dir))

    for name, arr in variables.items():
        scope, attr = name.rsplit("/", 1)
        setattr(ms.index_spec(spec, scope), attr, arr)
    for alias_name, target_name in aliases:
        scope, attr = alias_name.rsplit("/", 1)
        setattr(ms.index_spec(spec, scope), attr, variables[target_name])

    spec.validate()
    spec.optimize(quantization=quantization)

    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)

    dst_bin = os.path.join(dst_dir, "model.bin")
    spec._serialize(dst_bin)
    for fn in os.listdir(src_dir):
        if fn == "model.bin":
            continue
        src_item = os.path.realpath(os.path.join(src_dir, fn))
        if os.path.isfile(src_item):
            shutil.copy2(src_item, os.path.join(dst_dir, fn))

    src_mb = os.path.getsize(src_bin) / (1024 * 1024)
    dst_mb = os.path.getsize(dst_bin) / (1024 * 1024)
    ratio = (1.0 - dst_mb / src_mb) * 100.0
    elapsed = time.perf_counter() - t0
    print(
        f"[quantize] 完成 ({quantization}): {src_mb:.1f} MiB -> {dst_mb:.1f} MiB "
        f"(-{ratio:.1f}%), 耗时 {elapsed:.2f}s -> {dst_dir}"
    )
    return dst_dir


def main():
    p = argparse.ArgumentParser(description="Offline CTranslate2 Whisper model re-quantizer")
    p.add_argument("src", help="source CTranslate2 Whisper model directory")
    p.add_argument("dst", help="output quantized model directory")
    p.add_argument("--quantization", default="int8_float16",
                   choices=["int8_float16", "int8", "int8_float32", "float16"])
    args = p.parse_args()
    quantize_whisper_dir(args.src, args.dst, quantization=args.quantization)


if __name__ == "__main__":
    main()
