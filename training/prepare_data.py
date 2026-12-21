#!/usr/bin/env python3
"""把 CatMeows 的 WAV 解码为 float32 raw，并生成清单。

特征不在 Python 里算，而是交给 Node 调用真实的 analyzer.ts analyze()，
保证训练与前端推理走完全相同的特征口径。
"""
import json
import os
import pathlib
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent / "dataset" / "catmeows" / "dataset"
OUT = ROOT / "raw"
OUT.mkdir(exist_ok=True)

LABEL_MAP = {"B": "brushing", "F": "feeding", "I": "isolation"}

manifest = []
for name in sorted(os.listdir(DATA)):
    if not name.lower().endswith(".wav"):
        continue
    code = name[0]
    if code not in LABEL_MAP:
        continue
    samples, sr = sf.read(DATA / name, dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    raw_name = name[:-4] + ".f32"
    samples.tofile(OUT / raw_name)
    # 文件名格式 C_NNNNN_BB_SS_OOOOO_RXX，猫 ID 是第 2 段
    parts = name[:-4].split("_")
    cat_id = parts[1] if len(parts) > 1 else "unknown"
    manifest.append({
        "raw": raw_name,
        "sr": int(sr),
        "label": LABEL_MAP[code],
        "cat_id": cat_id,
        "source": name,
    })

(ROOT / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("准备完成:", len(manifest), "条")
from collections import Counter
print("标签分布:", dict(Counter(m["label"] for m in manifest)))
print("猫数量:", len(set(m["cat_id"] for m in manifest)))
