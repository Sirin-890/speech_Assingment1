"""
mfcc_manual.py  —  Manual MFCC / Cepstrum pipeline (no librosa.feature.mfcc)
"""
import numpy as np
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from audio_utils import load_audio


def pre_emphasis(sig, coeff=0.97):
    return np.append(sig[0], sig[1:] - coeff * sig[:-1])

def frame_signal(sig, sr, frame_size=0.025, frame_stride=0.010):
    fl  = int(round(frame_size   * sr))
    fs  = int(round(frame_stride * sr))
    n   = 1 + (len(sig) - fl) // fs
    idx = (np.tile(np.arange(fl), (n, 1))
           + np.tile(np.arange(n) * fs, (fl, 1)).T)
    idx = np.minimum(idx, len(sig) - 1)
    return sig[idx], fl

def apply_window(frames, wtype="hamming"):
    N = frames.shape[1]
    w = {"hamming": np.hamming, "hanning": np.hanning,
         "rectangular": np.ones}[wtype](N)
    return frames * w

def power_spectrum(frames, NFFT=512):
    mag = np.absolute(np.fft.rfft(frames, NFFT))
    return (1.0 / NFFT) * (mag ** 2)

def hz_to_mel(hz): return 2595 * np.log10(1 + hz / 700)
def mel_to_hz(mel): return 700 * (10 ** (mel / 2595) - 1)

def mel_filterbank(sr, NFFT=512, num_filters=40, low_freq=0, high_freq=None):
    if high_freq is None: high_freq = sr / 2
    mel_pts = np.linspace(hz_to_mel(low_freq), hz_to_mel(high_freq), num_filters + 2)
    hz_pts  = mel_to_hz(mel_pts)
    bins    = np.floor((NFFT + 1) * hz_pts / sr).astype(int)
    fbank   = np.zeros((num_filters, NFFT // 2 + 1))
    for m in range(1, num_filters + 1):
        for k in range(bins[m-1], bins[m]):
            fbank[m-1, k] = (k - bins[m-1]) / (bins[m] - bins[m-1] + 1e-8)
        for k in range(bins[m], bins[m+1]):
            fbank[m-1, k] = (bins[m+1] - k) / (bins[m+1] - bins[m] + 1e-8)
    return fbank

def log_mel_energies(pow_frames, fbank):
    fb = np.dot(pow_frames, fbank.T)
    fb = np.where(fb == 0, np.finfo(float).eps, fb)
    return 20 * np.log10(fb)

def dct_manual(x, num_ceps=13):
    N = x.shape[1]
    n = np.arange(N)
    k = np.arange(num_ceps).reshape(-1, 1)
    return np.dot(x, np.cos(np.pi * k * (2 * n + 1) / (2 * N)).T)

def compute_cepstrum(frame, NFFT=512):
    spec = np.fft.rfft(frame, NFFT)
    return np.fft.irfft(np.log(np.abs(spec) + np.finfo(float).eps))

def extract_mfcc(audio_path, num_ceps=13, num_filters=40,
                 frame_size=0.025, frame_stride=0.010,
                 pre_emph_coeff=0.97, window_type="hamming", NFFT=512):
    sr, data    = load_audio(audio_path)
    emphasized  = pre_emphasis(data, pre_emph_coeff)
    frames, _   = frame_signal(emphasized, sr, frame_size, frame_stride)
    windowed    = apply_window(frames, window_type)
    pow_frames  = power_spectrum(windowed, NFFT)
    fbank       = mel_filterbank(sr, NFFT, num_filters)
    log_mel     = log_mel_energies(pow_frames, fbank)
    mfcc        = dct_manual(log_mel, num_ceps)
    cepstrum_frames = np.array([compute_cepstrum(f, NFFT) for f in windowed])
    return {"mfcc": mfcc, "log_mel": log_mel,
            "cepstrum_frames": cepstrum_frames, "sample_rate": sr,
            "num_frames": frames.shape[0],
            "frame_size": frame_size, "frame_stride": frame_stride}

def plot_mfcc(result, save_path="mfcc_plot.png"):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    im0 = axes[0].imshow(result["log_mel"].T, aspect="auto", origin="lower", cmap="magma")
    axes[0].set_title("Log-Mel Filterbank Energies")
    axes[0].set_xlabel("Frame"); axes[0].set_ylabel("Mel Filter")
    plt.colorbar(im0, ax=axes[0])
    im1 = axes[1].imshow(result["mfcc"].T, aspect="auto", origin="lower", cmap="coolwarm")
    axes[1].set_title("Manual MFCC Coefficients")
    axes[1].set_xlabel("Frame"); axes[1].set_ylabel("MFCC Coefficient")
    plt.colorbar(im1, ax=axes[1])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[mfcc] Saved → {save_path}")

if __name__ == "__main__":
    audio_file = sys.argv[1] if len(sys.argv) > 1 else "data/sample.wav"
    if not os.path.exists(audio_file):
        print(f"[mfcc] File not found: {audio_file}"); sys.exit(1)
    result = extract_mfcc(audio_file)
    print(f"[mfcc] MFCC shape: {result['mfcc'].shape}")
    plot_mfcc(result)
