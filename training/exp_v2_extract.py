#!/usr/bin/env python3
"""实验 v2：22.05kHz 整段特征（MFCC20 + 谱统计 + YIN 音高统计，95 维），
覆盖全部 440 条录音（含 VAD 检不出但本身仍是有效喵叫的 30 条，补回第 21 只猫 LEO01）。
特征配方参考公开项目 MeowScope 的 95 维特征思路，全部用 numpy/scipy 重新实现。
产物：training/exp_v2_features.json
"""
import json
import math
import os
import pathlib
import re
import wave

import numpy as np
from scipy.fft import rfft, irfft
from scipy.fftpack import dct
from scipy.signal import savgol_filter

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent / "dataset" / "catmeows" / "dataset"
SR = 22050
N_FFT = 2048
HOP = 512
N_MELS = 128
N_MFCC = 20
CLASS_MAP = {"B": "brushing", "F": "feeding", "I": "isolation"}


def load_wav(path):
    w = wave.open(str(path))
    ch, sw, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
    raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        raw = raw.reshape(-1, ch).mean(1)
    return raw, rate


def resample_linear(raw, rate, sr=SR):
    if rate == sr:
        return raw.copy()
    m = int(np.floor(len(raw) * sr / rate))
    p = np.arange(m) * rate / sr
    i0 = np.floor(p).astype(int)
    frac = p - i0
    i1 = np.minimum(i0 + 1, len(raw) - 1)
    return raw[i0] + (raw[i1] - raw[i0]) * frac


def mel_fb(sr=SR, n_fft=N_FFT, n_mels=N_MELS):
    fmax = sr / 2.0
    f_sp = 200.0 / 3.0
    m_min = 1000.0 / f_sp
    logstep = math.log(6.4) / 27.0
    def hz_to_mel(f):
        f = np.asarray(f, dtype=float)
        return np.where(f < 1000.0, f / f_sp, m_min + np.log(np.maximum(f, 1e-9) / 1000.0) / logstep)
    def mel_to_hz(m):
        m = np.asarray(m, dtype=float)
        return np.where(m < m_min, m * f_sp, 1000.0 * np.exp(logstep * (m - m_min)))
    n_freqs = 1 + n_fft // 2
    fftfreqs = np.arange(n_freqs) * sr / n_fft
    mel_pts = np.linspace(hz_to_mel(0.0), hz_to_mel(fmax), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, n_freqs))
    for m in range(n_mels):
        lo, ce, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        down = (fftfreqs - lo) / (ce - lo)
        up = (hi - fftfreqs) / (hi - ce)
        w = np.maximum(0.0, np.minimum(down, up))
        fb[m] = w * (2.0 / (hi - lo))
    return fb


def stft_power(y):
    pad = N_FFT // 2
    yp = np.concatenate([np.zeros(pad), y, np.zeros(pad)])
    n_frames = 1 + len(y) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    raw = yp[idx]  # 未加窗的时域帧（zcr / rms 用，与 librosa 一致）
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    frames = raw * win[None, :]
    spec = np.fft.rfft(frames, axis=1)
    return (spec.real ** 2 + spec.imag ** 2), raw


def yin_f0_stats(y, sr=SR, fl=2048, hop=512, fmin=150.0, fmax=1200.0, thr=0.1):
    tau_min, tau_max = int(sr / fmax), int(math.ceil(sr / fmin))
    taus = np.arange(tau_min, tau_max + 1)
    T = len(taus)
    pad = fl >> 1
    ypad = np.concatenate([np.zeros(pad), y, np.zeros(fl)])
    n_frames = 1 + len(y) // hop
    out = np.zeros(n_frames)
    if n_frames <= 1:
        v = np.clip(yin_single(ypad, 0, fl, taus, sr, tau_min, thr), 150, 1200)
        return v
    idx = np.arange(fl)[None, :] + hop * np.arange(n_frames)[:, None]
    fr = ypad[idx]  # (n_frames, fl)
    # 自相关 -> d(tau)
    n2 = 1 << int(math.ceil(math.log2(2 * fl)))
    spec = rfft(fr, n=n2, axis=1)
    ac = irfft(spec.real ** 2 + spec.imag ** 2, n=n2, axis=1)[:, :fl]  # linear autocorr
    pre = np.concatenate([np.zeros((n_frames, 1)), np.cumsum(fr * fr, axis=1)], axis=1)  # prefix energy
    E_total = pre[:, -1]
    m_arr = fl - taus
    for fi in range(n_frames):
        e0 = pre[fi, m_arr]
        e1 = E_total[fi] - pre[fi, taus]
        d = np.maximum(e0 + e1 - 2.0 * ac[fi, taus], 0.0)
        run = np.cumsum(d)
        cmnd = np.where(run > 0, d * np.arange(1, T + 1) / np.maximum(run, 1e-12), 1.0)
        inner = cmnd[1:-1]
        hits = np.where(inner < thr)[0]
        if len(hits):
            k = int(hits[0]) + 1
            while k + 1 < T - 1 and cmnd[k + 1] < cmnd[k]:
                k += 1
            tau_v = float(taus[k])
            idx_k = k
        else:
            idx_k = int(np.argmin(cmnd))
            tau_v = float(taus[idx_k])
        i = idx_k
        if 0 < i < T - 1:
            s0, s1, s2 = cmnd[i - 1], cmnd[i], cmnd[i + 1]
            den = 2.0 * (2.0 * s1 - s2 - s0)
            if abs(den) > 1e-12:
                tau_v += (s2 - s0) / den
        out[fi] = sr / max(tau_v, 1e-9)
    return np.clip(out, 150, 1200)


def yin_single(ypad, start, fl, taus, sr, tau_min, thr):
    seg = ypad[start:start + fl]
    T = len(taus)
    d = np.empty(T)
    for ti, tau in enumerate(taus):
        m = fl - tau
        diff = seg[:m] - seg[tau:tau + m]
        d[ti] = float(np.dot(diff, diff))
    run = np.cumsum(d)
    cmnd = np.where(run > 0, d * np.arange(1, T + 1) / np.maximum(run, 1e-12), 1.0)
    hits = np.where(cmnd[1:-1] < thr)[0]
    if len(hits):
        k = int(hits[0]) + 1
        while k + 1 < T - 1 and cmnd[k + 1] < cmnd[k]:
            k += 1
        tau_v = float(taus[k])
    else:
        k = int(np.argmin(cmnd))
        tau_v = float(taus[k])
    return sr / max(tau_v, 1e-9)


FB = mel_fb()


def extract(path):
    raw, rate = load_wav(path)
    return extract_signal(raw, rate)


def extract_signal(raw, rate):
    y = resample_linear(raw, rate)
    yp = y
    if len(yp) < SR // 4:
        p = np.zeros(int(math.ceil(SR / 4)))
        p[:len(yp)] = yp
        yp = p
    S, frames = stft_power(yp)
    n_frames = S.shape[0]
    mel = S @ FB.T
    logmel = 10.0 * np.log10(np.maximum(mel, 1e-10))
    maxv = logmel.max()
    logmel = np.maximum(logmel, maxv - 80.0)
    mfcc = dct(logmel, type=2, axis=1, norm="ortho")[:, :N_MFCC].T  # (20, T)
    if n_frames >= 9:
        d1 = savgol_filter(mfcc, 9, 1, deriv=1, axis=1, mode="interp")
    else:
        d1 = np.zeros_like(mfcc)
    mag = np.sqrt(S)
    freqs = np.arange(S.shape[1]) * SR / N_FFT
    denom = mag.sum(axis=1)
    cent = np.where(denom > 0, (mag * freqs[None, :]).sum(axis=1) / np.maximum(denom, 1e-12), 0.0)
    cs = np.cumsum(mag, axis=1)
    roll_idx = np.argmax(cs >= 0.85 * cs[:, -1:], axis=1)
    roll = freqs[roll_idx]
    zcr = (np.diff(np.signbit(frames), axis=1)).mean(axis=1)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    dur = len(yp) / SR
    f0 = yin_f0_stats(y)
    f0n = len(f0)
    t = np.arange(f0n) / (SR / HOP)
    slope = float(np.polyfit(t, f0, 1)[0]) if f0n > 1 else 0.0
    jitter = float(np.std(np.diff(f0))) if f0n > 1 else 0.0
    f0_stats = [float(np.median(f0)), float(np.std(f0)), slope,
                float(np.percentile(f0, 10)), float(np.percentile(f0, 90)), jitter]
    feat = np.concatenate([
        mfcc.mean(1), mfcc.std(1), d1.mean(1), d1.std(1),
        [cent.mean(), cent.std(), roll.mean(), zcr.mean(), zcr.std(),
         rms.mean(), rms.std(), rms.max()],
        [dur], f0_stats,
    ])
    return [round(float(v), 4) for v in feat]


FEATURE_NAMES = (
    [f"mfcc{i}_mean" for i in range(N_MFCC)] + [f"mfcc{i}_std" for i in range(N_MFCC)] +
    [f"d1mfcc{i}_mean" for i in range(N_MFCC)] + [f"d1mfcc{i}_std" for i in range(N_MFCC)] +
    ["cent_mean", "cent_std", "roll_mean", "zcr_mean", "zcr_std",
     "rms_mean", "rms_std", "rms_max", "dur",
     "f0_median", "f0_std", "f0_slope", "f0_p10", "f0_p90", "f0_jitter"]
)


def main():
    rows = []
    files = sorted(f for f in os.listdir(DATA) if f.endswith(".wav"))
    for i, name in enumerate(files):
        m = re.match(r"^([BFI])_([A-Z]{3}\d{2})_", name)
        if not m:
            continue
        vec = extract(DATA / name)
        rows.append({
            "source": name, "label": CLASS_MAP[m.group(1)], "cat_id": m.group(2),
            "ok": True, "vector": vec,
        })
        if (i + 1) % 50 == 0:
            print("progress", i + 1, "/", len(files), flush=True)
    out = ROOT / "exp_v2_features.json"
    out.write_text(json.dumps({"features": FEATURE_NAMES, "rows": rows}, ensure_ascii=False), encoding="utf-8")
    print("done", len(rows), "dim", len(rows[0]["vector"]), "->", out)


if __name__ == "__main__":
    main()
