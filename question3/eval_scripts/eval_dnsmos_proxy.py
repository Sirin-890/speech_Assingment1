"""
eval_dnsmos_proxy.py
─────────────────────
A lightweight DNSMOS *proxy* that estimates speech quality per group
without requiring the full DNSMOS ONNX server.

Metrics computed per audio file:
  - SNR  (Signal-to-Noise Ratio via voice-activity framing)
  - Spectral Flatness  (low = more tonal/speech-like)
  - High-Freq Energy Ratio  (proxy for speech clarity / bandwidth)
  - Composite score  (weighted combination, 1–5 scale like MOS)

Per-group averages are reported and plotted.

Usage:
    python evaluation_scripts/eval_dnsmos_proxy.py \
        --csv_path  cache/audit_subset/metadata.csv \
        --group_col gender \
        --audio_base cache/audit_subset

Install deps (if missing):
    pip install librosa soundfile pandas matplotlib tqdm
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torchaudio
import torchaudio.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm

TARGET_SR = 16000

# ──────────────────────────────────────────
# Audio loading
# ──────────────────────────────────────────
def load_audio(path: str) -> np.ndarray:
    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != TARGET_SR:
        waveform = F.resample(waveform, sr, TARGET_SR)
    return waveform.squeeze().numpy()


# ──────────────────────────────────────────
# Metric functions
# ──────────────────────────────────────────
def estimate_snr(audio: np.ndarray, sr: int = TARGET_SR,
                 frame_ms: int = 25, hop_ms: int = 10) -> float:
    """
    Simple VAD-based SNR:
      - Frame the signal.
      - Top 10% energy frames → signal; bottom 10% → noise.
    """
    frame_len = int(sr * frame_ms / 1000)
    hop_len   = int(sr * hop_ms  / 1000)

    frames = [
        audio[i : i + frame_len]
        for i in range(0, len(audio) - frame_len, hop_len)
    ]
    if len(frames) < 5:
        return 0.0

    energies = np.array([np.mean(f ** 2) for f in frames])
    threshold_high = np.percentile(energies, 90)
    threshold_low  = np.percentile(energies, 10)

    signal_energy = energies[energies >= threshold_high].mean()
    noise_energy  = energies[energies <= threshold_low].mean()

    if noise_energy < 1e-10:
        return 40.0   # very clean signal

    snr = 10 * np.log10(signal_energy / noise_energy)
    return float(np.clip(snr, -10, 40))


def spectral_flatness(audio: np.ndarray, n_fft: int = 512) -> float:
    """
    Spectral flatness (Wiener entropy). Range [0, 1].
    Low = tonal (speech-like), high = noise-like.
    """
    spectrum = np.abs(np.fft.rfft(audio, n=n_fft)) + 1e-10
    geo_mean = np.exp(np.mean(np.log(spectrum)))
    ari_mean = np.mean(spectrum)
    return float(geo_mean / ari_mean)


def high_freq_energy_ratio(audio: np.ndarray, sr: int = TARGET_SR,
                            cutoff_hz: int = 3400) -> float:
    """
    Ratio of energy above cutoff_hz to total energy.
    Telephone speech cuts off at 3.4 kHz; wideband is higher.
    Higher ratio → better bandwidth / clarity.
    """
    spectrum = np.abs(np.fft.rfft(audio)) ** 2
    freqs    = np.fft.rfftfreq(len(audio), d=1.0 / sr)
    total    = spectrum.sum() + 1e-10
    high     = spectrum[freqs >= cutoff_hz].sum()
    return float(high / total)


def composite_mos_proxy(snr: float, flatness: float, hfer: float) -> float:
    """
    Weighted composite score on a 1–5 MOS-like scale.
    Weights tuned to approximate DNSMOS OVRL rankings directionally.
    """
    # Normalise each metric to [0, 1]
    snr_norm  = (np.clip(snr, 0, 30)) / 30.0      # 0 dB → 0,  30 dB → 1
    flat_norm = 1.0 - np.clip(flatness, 0, 1)      # low flatness (tonal) is good
    hfer_norm = np.clip(hfer * 10, 0, 1)           # typical HFER < 0.1

    score_01 = 0.5 * snr_norm + 0.3 * flat_norm + 0.2 * hfer_norm
    return float(1.0 + 4.0 * score_01)             # map to [1, 5]


# ──────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────
def plot_dnsmos_results(group_df: pd.DataFrame, save_path: str):
    metrics   = ["SNR_dB", "SpectralFlatness", "HighFreqEnergyRatio", "MOS_proxy"]
    titles    = ["SNR (dB)", "Spectral Flatness\n(lower=more tonal)", 
                 "High-Freq Energy Ratio", "Composite MOS Proxy (1–5)"]
    colors    = plt.cm.Set2.colors
    groups    = group_df["group"].tolist()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("DNSMOS Proxy — Per-Group Speech Quality", fontsize=14, fontweight="bold")
    axes = axes.flatten()

    for ax, metric, title in zip(axes, metrics, titles):
        vals = group_df[metric].tolist()
        bars = ax.bar(groups, vals, color=colors[:len(groups)], edgecolor="black", alpha=0.85)
        ax.set_title(title)
        ax.set_ylabel(metric.replace("_", " "))
        ax.axhline(y=np.mean(vals), color="red", linestyle="--", linewidth=1.2, label="Overall avg")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01 * max(vals),
                    f"{v:.2f}", ha="center", va="bottom", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {save_path}")


# ──────────────────────────────────────────
# Main
# ──────────────────────────────────────────
def evaluate(csv_path, group_col="gender", audio_base="cache/audit_subset"):
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} samples")

    records = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Computing metrics"):
        audio_path = os.path.join(audio_base, row["audio_path"])
        try:
            audio = load_audio(audio_path)
        except Exception as e:
            print(f"  Skipping {audio_path}: {e}")
            continue

        snr    = estimate_snr(audio)
        flat   = spectral_flatness(audio)
        hfer   = high_freq_energy_ratio(audio)
        mos    = composite_mos_proxy(snr, flat, hfer)

        records.append({
            "audio_path":        row["audio_path"],
            "group":             str(row[group_col]),
            "SNR_dB":            round(snr,  3),
            "SpectralFlatness":  round(flat, 4),
            "HighFreqEnergyRatio": round(hfer, 4),
            "MOS_proxy":         round(mos,  3),
        })

    results_df = pd.DataFrame(records)

    # ── Per-group summary ──
    group_df = (
        results_df
        .groupby("group")[["SNR_dB", "SpectralFlatness", "HighFreqEnergyRatio", "MOS_proxy"]]
        .mean()
        .reset_index()
        .round(4)
    )

    print(f"\n{'='*60}")
    print(f"  DNSMOS Proxy — Per-Group Summary")
    print(f"{'='*60}")
    print(group_df.to_string(index=False))

    mos_values = group_df["MOS_proxy"].tolist()
    gap = max(mos_values) - min(mos_values)
    print(f"\n  Max−Min MOS Gap (fairness): {gap:.4f}")
    print(f"  (Ideal = 0.0000  |  Lower is fairer)\n")

    # ── Save CSVs ──
    out_dir = os.path.dirname(os.path.abspath(__file__))
    per_file_out = os.path.join(out_dir, "dnsmos_proxy_per_file.csv")
    group_out    = os.path.join(out_dir, "dnsmos_proxy_group_summary.csv")
    results_df.to_csv(per_file_out, index=False)
    group_df.to_csv(group_out, index=False)
    print(f"Per-file results : {per_file_out}")
    print(f"Group summary    : {group_out}")

    # ── Plot ──
    plot_path = os.path.join(out_dir, "dnsmos_proxy_plot.png")
    plot_dnsmos_results(group_df, save_path=plot_path)

    return results_df, group_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path",   default="cache/audit_subset/metadata.csv")
    parser.add_argument("--group_col",  default="gender")
    parser.add_argument("--audio_base", default="cache/audit_subset")
    args = parser.parse_args()

    evaluate(
        csv_path   = args.csv_path,
        group_col  = args.group_col,
        audio_base = args.audio_base,
    )