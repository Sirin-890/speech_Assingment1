"""
leakage_snr.py  —  Spectral Leakage & SNR for Rectangular, Hamming, Hanning windows
"""
import numpy as np
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from audio_utils import load_audio

WINDOWS = {"Rectangular": np.ones, "Hamming": np.hamming, "Hanning": np.hanning}

def spectral_leakage(window_data, NFFT=2048):
    w_spec = np.abs(np.fft.rfft(window_data, NFFT)) ** 2
    total  = np.sum(w_spec)
    i = 0
    while i < len(w_spec) - 1 and w_spec[i+1] <= w_spec[i]:
        i += 1
    main = np.sum(w_spec[:i+1])
    return float((total - main) / (total + 1e-12))

def compute_snr(segment, window_data, NFFT=2048, floor_db=-60.0):
    windowed    = segment[:len(window_data)] * window_data
    spec_db     = 20 * np.log10(np.abs(np.fft.rfft(windowed, NFFT)) + 1e-12)
    peak        = np.max(spec_db)
    sig_bins    = spec_db[spec_db >= peak + floor_db]
    noise_bins  = spec_db[spec_db <  peak + floor_db]
    if len(sig_bins) == 0 or len(noise_bins) == 0:
        return float("nan")
    return float(10 * np.log10(
        np.mean(10**(sig_bins/10)) / (np.mean(10**(noise_bins/10)) + 1e-12)))

def analyse_windows(audio_path, frame_size=0.025, NFFT=2048):
    sr, data     = load_audio(audio_path)
    fl           = int(round(frame_size * sr))
    mid          = len(data) // 2
    segment      = data[mid: mid + fl]
    if len(segment) < fl:
        segment = np.pad(segment, (0, fl - len(segment)))
    results = {}
    for name, wfn in WINDOWS.items():
        w = wfn(fl)
        l = spectral_leakage(w, NFFT)
        s = compute_snr(segment, w, NFFT)
        results[name] = {"Leakage Ratio": l, "SNR (dB)": s}
        print(f"  {name:12s} | Leakage={l:.4f} | SNR={s:.2f} dB")
    return results

def plot_window_spectra(frame_length=400, NFFT=2048, save_path="leakage_snr_plot.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    freqs = np.fft.rfftfreq(NFFT)
    for ax, (name, wfn) in zip(axes, WINDOWS.items()):
        w   = wfn(frame_length)
        sdb = 20 * np.log10(np.abs(np.fft.rfft(w, NFFT)) / np.sum(w) + 1e-12)
        ax.plot(freqs, sdb, linewidth=0.8)
        ax.set_title(f"{name} Window"); ax.set_xlabel("Norm. Freq")
        ax.set_ylabel("dB"); ax.set_ylim(-100, 5); ax.grid(alpha=0.3)
    plt.suptitle("Spectral Leakage Comparison")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"[leakage_snr] Saved → {save_path}")

def print_table(results):
    h = f"{'Window':14s} | {'Leakage Ratio':14s} | {'SNR (dB)':10s}"
    print("\n" + "="*len(h)); print(h); print("="*len(h))
    for name, v in results.items():
        print(f"{name:14s} | {v['Leakage Ratio']:14.6f} | {v['SNR (dB)']:10.2f}")
    print("="*len(h))

if __name__ == "__main__":
    audio_file = sys.argv[1] if len(sys.argv) > 1 else "data/sample.wav"
    if not os.path.exists(audio_file):
        print(f"[leakage_snr] File not found: {audio_file}"); sys.exit(1)
    results = analyse_windows(audio_file)
    print_table(results)
    plot_window_spectra(save_path="leakage_snr_plot.png")
