#!/usr/bin/env python3
"""把 CatMeows extras.zip 里的连续喵叫序列（*SEQ*.wav）按短时能量 VAD 切成单次喵叫，
写出 8k/16bit 单声道 wav（与原数据集同格式，两侧各补 0.45s 背景，尽量贴近原 440 条的
"0.5s 前后静音"裁剪口径），并生成 training/extras_segments.json 记录切分信息。

用法: python training/segment_extras.py
"""
import json
import pathlib
import wave

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
SEQ_DIR = ROOT.parent / "dataset" / "catmeows_extra" / "sequences"
OUT_DIR = ROOT.parent / "dataset" / "catmeows_extra" / "segments"
META_PATH = ROOT / "extras_segments.json"

CLASS_MAP = {"B": "brushing", "F": "feeding", "I": "isolation"}
THR_RATIO = 0.06      # 相对整段峰值 RMS 的激活阈值
FLOOR_FACTOR = 2.5    # 同时不低于底噪的倍数
FRAME = 0.025
HOP = 0.010
MERGE_GAP = 0.35      # 间隔小于该值的活动段合并（同一次发声内部的短暂停顿）
MIN_DUR = 0.25
PAD = 0.45            # 两侧补背景，和原数据集 0.5s 左右 handle 对齐


def load_wav(path):
    with wave.open(str(path)) as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
        if ch > 1:
            raw = raw.reshape(-1, ch).mean(1)
    return raw, sr


def save_wav(path, x, sr):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.clip(x, -32768, 32767).astype("<i2").tobytes())


def detect(x, sr):
    fl = int(FRAME * sr)
    hop = int(HOP * sr)
    n = 1 + (len(x) - fl) // hop
    idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt((x[idx] ** 2).mean(1) + 1e-12)
    floor = np.percentile(rms, 15)
    peak = rms.max()
    thr = max(floor * FLOOR_FACTOR, peak * THR_RATIO)
    act = rms > thr

    raw_segs = []
    i = 0
    while i < n:
        if act[i]:
            j = i
            while j + 1 < n and act[j + 1]:
                j += 1
            raw_segs.append([i, j])
            i = j + 1
        else:
            i += 1

    merged = []
    for s in raw_segs:
        if merged and (s[0] - merged[-1][1]) * hop / sr <= MERGE_GAP:
            merged[-1][1] = s[1]
        else:
            merged.append(s)

    out = []
    for a, b in merged:
        t0 = a * hop / sr
        t1 = min((b * hop + fl) / sr, len(x) / sr)
        if t1 - t0 >= MIN_DUR:
            out.append((t0, t1))
    return out, float(thr), float(floor), float(peak)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(SEQ_DIR.glob("*.wav")):
        parts = p.stem.split("_")
        label = CLASS_MAP[parts[0]]
        cat_id = parts[1]
        x, sr = load_wav(p)
        segs, thr, floor, peak = detect(x, sr)
        total = len(x) / sr
        for k, (t0, t1) in enumerate(segs, 1):
            # 两侧补背景，但不越过相邻片段中点
            left_limit = 0.0 if k == 1 else (segs[k - 2][1] + t0) / 2
            right_limit = total if k == len(segs) else (t1 + segs[k][0]) / 2
            s0 = max(0.0, t0 - PAD, left_limit)
            s1 = min(total, t1 + PAD, right_limit)
            i0, i1 = int(round(s0 * sr)), int(round(s1 * sr))
            seg = x[i0:i1]
            out_name = f"{p.stem}_{k:02d}.wav"
            save_wav(OUT_DIR / out_name, seg, sr)
            rows.append({
                "source": out_name,
                "seq_file": p.name,
                "seg_index": k,
                "cat_id": cat_id,
                "label": label,
                "sr": sr,
                "onset": round(t0, 3),
                "offset": round(t1, 3),
                "clip_start": round(s0, 3),
                "clip_end": round(s1, 3),
                "voiced_dur": round(t1 - t0, 3),
                "dur": round(len(seg) / sr, 3),
            })
        print(f"{p.name:34s} dur={total:5.1f}s -> {len(segs):2d} segments (thr={thr:.4f})")

    META_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    by_label = {}
    by_cat = {}
    for r in rows:
        by_label[r["label"]] = by_label.get(r["label"], 0) + 1
        by_cat[r["cat_id"]] = by_cat.get(r["cat_id"], 0) + 1
    print(f"\nTOTAL {len(rows)} segments | labels={by_label} | cats={len(by_cat)}")
    print("mean clip dur", round(np.mean([r["dur"] for r in rows]), 2),
          "mean voiced", round(np.mean([r["voiced_dur"] for r in rows]), 2))
    print("->", META_PATH.relative_to(ROOT.parent))


if __name__ == "__main__":
    main()
