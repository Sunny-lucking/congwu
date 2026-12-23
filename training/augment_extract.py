#!/usr/bin/env python3
"""为 440 条 CatMeows 生成增强副本并提取 95 维特征（仅用于训练折内增强实验）。

变体：
  speed090 / speed110        变速（同时移调，模仿不同体型/情绪下的音高与时长变化）
  noise20                    SNR 20dB 白噪声
  gain050 / gain150          音量缩放（模拟不同麦克风距离/增益）
  speed090_noise20 / speed110_noise20
产物：training/aug_features.npz（X_aug, y_aug, group_aug, variant_aug, source_aug）
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import exp_v2_extract as E  # noqa: E402

DATA = ROOT.parent / "dataset" / "catmeows" / "dataset"
CLASS_MAP = {"B": "brushing", "F": "feeding", "I": "isolation"}
CLASSES = ["brushing", "feeding", "isolation"]
VARIANTS = ["speed090", "speed110", "noise20", "gain050", "gain150", "speed090_noise20", "speed110_noise20"]


def augment(raw, rate, variant, rng):
    y, r = raw.copy(), rate
    if variant.startswith("speed090"):
        nr = int(round(rate * 0.90))
        y, r = E.resample_linear(raw, rate, sr=nr), nr
    elif variant.startswith("speed110"):
        nr = int(round(rate * 1.10))
        y, r = E.resample_linear(raw, rate, sr=nr), nr
    if "noise20" in variant:
        rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
        y = y + rng.normal(0.0, rms * (10 ** (-20 / 20)), len(y))
    if variant == "gain050":
        y = y * 0.5
    elif variant == "gain150":
        y = y * 1.5
    return y, r


def work(args):
    path, variant, seed = args
    raw, rate = E.load_wav(path)
    rng = np.random.default_rng(seed)
    y, r = augment(raw, rate, variant, rng)
    vec = E.extract_signal(y, r)
    return vec


def main():
    rows = json.loads((ROOT / "exp_v2_features.json").read_text(encoding="utf-8"))["rows"]
    files = [r["source"] for r in rows]
    y = np.array([CLASSES.index(r["label"]) for r in rows], dtype=int)
    groups = np.array([r["cat_id"] for r in rows])
    src_idx = np.arange(len(rows))
    from multiprocessing import Pool
    tasks = []
    for var in VARIANTS:
        for i, name in enumerate(files):
            tasks.append((DATA / name, var, 1000 + i * 17 + sum(map(ord, var))))
    with Pool(min(8, __import__("os").cpu_count() or 4)) as pool:
        vecs = pool.map(work, tasks, chunksize=8)
    D = 95
    X = np.array(vecs, dtype=np.float32).reshape(len(VARIANTS), len(files), D)
    np.savez_compressed(ROOT / "aug_features.npz", X=X,
                        y=np.tile(y, len(VARIANTS)),
                        groups=np.tile(groups, len(VARIANTS)),
                        source_idx=np.tile(src_idx, len(VARIANTS)),
                        variant=np.repeat(np.array(VARIANTS), len(files)))
    print("saved", X.shape, "variants", VARIANTS)


if __name__ == "__main__":
    main()
