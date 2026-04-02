"""
voiced_unvoiced.py  —  Cepstrum-based voiced/unvoiced boundary detection
"""
import numpy as np
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(__file__))
from audio_utils import load_audio
from mfcc_manual import (pre_emphasis, frame_signal,
                          apply_window, compute_cepstrum)

def cepstral_features(frames, sr, NFFT=512,
                      low_q_end=0.0015, high_q_start=0.002, high_q_end=0.02):
    q     = np.arange(NFFT) / sr
    l_idx = np.where(q <= low_q_end)[0]
    h_idx = np.where((q >= high_q_start) & (q <= high_q_end))[0]
    le, he = [], []
    for frame in frames:
        c = compute_cepstrum(frame, NFFT)[:NFFT]
        le.append(np.mean(c[l_idx]**2) if len(l_idx) else 0.0)
        he.append(np.mean(c[h_idx]**2) if len(h_idx) else 0.0)
    return np.array(le), np.array(he)

def classify_frames(le, he, lt=None, ht=None):
    if lt is None: lt = np.percentile(le, 50)
    if ht is None: ht = np.percentile(he, 50)
    return ((le > lt) | (he > ht)).astype(int)

def extract_boundaries(voiced, frame_stride=0.010):
    segs, cur, start = [], voiced[0], 0
    for i in range(1, len(voiced)):
        if voiced[i] != cur:
            segs.append((start*frame_stride, i*frame_stride,
                         "voiced" if cur==1 else "unvoiced"))
            start, cur = i, voiced[i]
    segs.append((start*frame_stride, len(voiced)*frame_stride,
                 "voiced" if cur==1 else "unvoiced"))
    return segs

def detect_boundaries(audio_path, frame_size=0.025, frame_stride=0.010,
                      window_type="hamming", NFFT=512):
    sr, data   = load_audio(audio_path)
    emphasized = pre_emphasis(data)
    frames, _  = frame_signal(emphasized, sr, frame_size, frame_stride)
    windowed   = apply_window(frames, window_type)
    le, he     = cepstral_features(windowed, sr, NFFT)
    voiced     = classify_frames(le, he)
    segments   = extract_boundaries(voiced, frame_stride)
    return {"voiced_labels": voiced, "segments": segments,
            "low_q_energy": le, "high_q_energy": he,
            "sample_rate": sr, "raw_data": data,
            "frame_stride": frame_stride, "duration_sec": len(data)/sr}

def plot_boundaries(result, save_path="voiced_unvoiced_plot.png"):
    voiced = result["voiced_labels"]; segs = result["segments"]
    data   = result["raw_data"];      sr   = result["sample_rate"]
    fs     = result["frame_stride"]
    t_f    = np.arange(len(voiced)) * fs
    t_s    = np.arange(len(data)) / sr

    fig, axes = plt.subplots(3, 1, figsize=(14, 9))
    axes[0].plot(t_s, data, color="steelblue", lw=0.4, alpha=0.7)
    for s, e, lbl in segs:
        axes[0].axvspan(s, e, alpha=0.35,
                        color="tomato" if lbl=="voiced" else "lightgrey")
    axes[0].set_title("Waveform — Voiced (red) / Unvoiced (grey)")
    axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Amplitude")
    axes[0].legend(handles=[
        mpatches.Patch(color="tomato",    alpha=0.5, label="Voiced"),
        mpatches.Patch(color="lightgrey", alpha=0.5, label="Unvoiced"),
    ])
    axes[1].plot(t_f, result["low_q_energy"],  color="darkorange")
    axes[1].set_title("Low-Quefrency Energy (Vocal Tract)")
    axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Energy")
    axes[2].plot(t_f, result["high_q_energy"], color="seagreen")
    axes[2].set_title("High-Quefrency Energy (Pitch)")
    axes[2].set_xlabel("Time (s)"); axes[2].set_ylabel("Energy")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150); plt.close()
    print(f"[voiced_unvoiced] Saved → {save_path}")

if __name__ == "__main__":
    audio_file = sys.argv[1] if len(sys.argv) > 1 else "data/sample.wav"
    if not os.path.exists(audio_file):
        print(f"[voiced_unvoiced] File not found: {audio_file}"); sys.exit(1)
    result = detect_boundaries(audio_file)
    print(f"[voiced_unvoiced] {len(result['segments'])} segments found")
    for s in result["segments"][:10]:
        print(f"  {s[2]:10s}  {s[0]:.3f}s – {s[1]:.3f}s")
    plot_boundaries(result)
