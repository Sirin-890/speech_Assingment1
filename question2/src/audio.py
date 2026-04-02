from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torchaudio


@dataclass(frozen=True)
class AugmentChoice:
    name: str
    same_group: str


class WaveAugmenter:
    """Lightweight on-the-fly augmentation for LibriSpeech environment simulation."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self.choices = [
            AugmentChoice("clean", "clean"),
            AugmentChoice("gaussian_low", "noise"),
            AugmentChoice("gaussian_high", "noise"),
            AugmentChoice("lowpass", "channel"),
            AugmentChoice("reverb_short", "reverb"),
            AugmentChoice("reverb_long", "reverb"),
        ]

    def random_same_and_different(self) -> tuple[AugmentChoice, AugmentChoice]:
        anchor = random.choice(self.choices)
        different_pool = [choice for choice in self.choices if choice.same_group != anchor.same_group]
        negative = random.choice(different_pool)
        return anchor, negative

    def apply(self, waveform: torch.Tensor, choice: AugmentChoice) -> torch.Tensor:
        if choice.name == "clean":
            return waveform
        if choice.name == "gaussian_low":
            return self._add_noise(waveform, snr_db=18.0)
        if choice.name == "gaussian_high":
            return self._add_noise(waveform, snr_db=8.0)
        if choice.name == "lowpass":
            return self._lowpass(waveform, cutoff_hz=2800.0)
        if choice.name == "reverb_short":
            return self._reverb(waveform, decay=0.35, delay_ms=22.0)
        if choice.name == "reverb_long":
            return self._reverb(waveform, decay=0.55, delay_ms=38.0)
        raise ValueError(f"Unsupported augmentation: {choice.name}")

    def _add_noise(self, waveform: torch.Tensor, snr_db: float) -> torch.Tensor:
        power = waveform.pow(2).mean().clamp_min(1e-8)
        noise_power = power / (10 ** (snr_db / 10.0))
        noise = torch.randn_like(waveform) * noise_power.sqrt()
        return torch.clamp(waveform + noise, -1.0, 1.0)

    def _lowpass(self, waveform: torch.Tensor, cutoff_hz: float) -> torch.Tensor:
        filtered = torchaudio.functional.lowpass_biquad(waveform, self.sample_rate, cutoff_hz)
        return torch.clamp(filtered, -1.0, 1.0)

    def _reverb(self, waveform: torch.Tensor, decay: float, delay_ms: float) -> torch.Tensor:
        delay = max(1, int(self.sample_rate * delay_ms / 1000.0))
        rir = torch.zeros(delay * 4, dtype=waveform.dtype)
        rir[0] = 1.0
        for idx in range(1, 4):
            rir[idx * delay] = decay**idx
        rir = rir / rir.norm(p=2).clamp_min(1e-8)
        reverbed = torchaudio.functional.fftconvolve(waveform, rir.unsqueeze(0))
        reverbed = reverbed[..., : waveform.size(-1)]
        return torch.clamp(reverbed, -1.0, 1.0)


def load_waveform(path: str, sample_rate: int) -> torch.Tensor:
    waveform, original_sr = torchaudio.load(path)
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if original_sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, original_sr, sample_rate)
    return waveform


def random_crop_or_pad(waveform: torch.Tensor, num_samples: int) -> torch.Tensor:
    length = waveform.size(-1)
    if length == num_samples:
        return waveform
    if length < num_samples:
        repeat = (num_samples + length - 1) // length
        waveform = waveform.repeat(1, repeat)[..., :num_samples]
        return waveform
    start = random.randint(0, length - num_samples)
    return waveform[..., start : start + num_samples]
