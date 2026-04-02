from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.autograd import Function


class GradReverse(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float) -> torch.Tensor:
    return GradReverse.apply(x, alpha)


class StatsPooling(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1)
        std = x.std(dim=-1).clamp_min(1e-4)
        return torch.cat([mean, std], dim=1)


class TDNNSpeakerEncoder(nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        embedding_dim: int = 192,
        channels: int = 256,
    ) -> None:
        super().__init__()
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=512,
            win_length=400,
            hop_length=160,
            n_mels=n_mels,
        )
        self.db = torchaudio.transforms.AmplitudeToDB()
        self.frame_layers = nn.Sequential(
            nn.Conv1d(n_mels, channels, kernel_size=5, dilation=1, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=3, dilation=2, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=3, dilation=3, padding=3),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.pool = StatsPooling()
        self.proj = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, embedding_dim),
        )
        self.embedding_dim = embedding_dim

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        feats = self.melspec(waveform) + 1e-6
        feats = self.db(feats).transpose(1, 2).transpose(1, 2)
        frames = self.frame_layers(feats)
        pooled = self.pool(frames)
        embedding = self.proj(pooled)
        return F.normalize(embedding, dim=-1)


class AutoEncoderDisentangler(nn.Module):
    def __init__(self, input_dim: int, speaker_dim: int, environment_dim: int) -> None:
        super().__init__()
        code_dim = speaker_dim + environment_dim
        self.encoder = nn.Sequential(nn.BatchNorm1d(input_dim), nn.Linear(input_dim, code_dim))
        self.decoder = nn.Sequential(nn.BatchNorm1d(code_dim), nn.Linear(code_dim, input_dim))
        self.speaker_dim = speaker_dim
        self.environment_dim = environment_dim

    def forward(self, embeddings: torch.Tensor, swap_speaker_codes: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, triplet_size, dim = embeddings.shape
        code = self.encoder(embeddings.reshape(-1, dim))
        speaker_code = code[:, : self.speaker_dim].reshape(batch_size, triplet_size, -1)
        environment_code = code[:, self.speaker_dim :].reshape(batch_size, triplet_size, -1)
        if swap_speaker_codes:
            speaker_code = speaker_code[:, [2, 0, 1], :]
        recon_input = torch.cat([speaker_code, environment_code], dim=-1).reshape(batch_size * triplet_size, -1)
        reconstructed = self.decoder(recon_input).reshape(batch_size, triplet_size, dim)
        return reconstructed, speaker_code, environment_code


class EnvironmentProjector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.ELU(inplace=True),
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, triplet_size, dim = x.shape
        y = self.net(x.reshape(-1, dim)).reshape(batch_size, triplet_size, -1)
        return F.normalize(y, dim=-1)


class SpeakerClassifier(nn.Module):
    def __init__(self, input_dim: int, num_speakers: int) -> None:
        super().__init__()
        self.fc = nn.Linear(input_dim, num_speakers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class EnvironmentClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BaselineSpeakerSystem(nn.Module):
    def __init__(self, encoder: TDNNSpeakerEncoder, num_speakers: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.classifier = SpeakerClassifier(encoder.embedding_dim, num_speakers)

    def forward(self, waveforms: torch.Tensor) -> dict[str, torch.Tensor]:
        batch_size, triplet_size, num_samples = waveforms.shape
        embeddings = self.encoder(waveforms.reshape(batch_size * triplet_size, num_samples))
        logits = self.classifier(embeddings)
        return {
            "embeddings": embeddings.reshape(batch_size, triplet_size, -1),
            "logits": logits.reshape(batch_size, triplet_size, -1),
        }

    def extract_verification_embedding(self, waveforms: torch.Tensor) -> torch.Tensor:
        return self.encoder(waveforms)


class DisentangledSpeakerSystem(nn.Module):
    def __init__(
        self,
        encoder: TDNNSpeakerEncoder,
        num_speakers: int,
        speaker_dim: int,
        environment_dim: int,
        discriminator_dim: int = 128,
        grl_alpha: float = 1.0,
        num_env_classes: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.disentangler = AutoEncoderDisentangler(
            input_dim=encoder.embedding_dim,
            speaker_dim=speaker_dim,
            environment_dim=environment_dim,
        )
        self.speaker_classifier = SpeakerClassifier(speaker_dim, num_speakers)
        self.environment_head = EnvironmentProjector(environment_dim, hidden_dim=discriminator_dim, output_dim=discriminator_dim)
        self.adv_environment_head = EnvironmentProjector(speaker_dim, hidden_dim=discriminator_dim, output_dim=discriminator_dim)
        self.environment_classifier = (
            EnvironmentClassifier(environment_dim, hidden_dim=discriminator_dim, num_classes=num_env_classes)
            if num_env_classes > 0
            else None
        )
        self.adv_environment_classifier = (
            EnvironmentClassifier(speaker_dim, hidden_dim=discriminator_dim, num_classes=num_env_classes)
            if num_env_classes > 0
            else None
        )
        self.grl_alpha = grl_alpha

    def forward(self, waveforms: torch.Tensor) -> dict[str, torch.Tensor]:
        batch_size, triplet_size, num_samples = waveforms.shape
        embeddings = self.encoder(waveforms.reshape(batch_size * triplet_size, num_samples)).reshape(batch_size, triplet_size, -1)
        reconstructed, speaker_code, environment_code = self.disentangler(embeddings, swap_speaker_codes=True)
        speaker_logits = self.speaker_classifier(speaker_code.reshape(-1, speaker_code.size(-1))).reshape(batch_size, triplet_size, -1)
        env_triplet = self.environment_head(environment_code)
        adv_triplet = self.adv_environment_head(grad_reverse(speaker_code, self.grl_alpha))
        outputs = {
            "embeddings": embeddings,
            "reconstructed": reconstructed,
            "speaker_code": speaker_code,
            "environment_code": environment_code,
            "speaker_logits": speaker_logits,
            "env_triplet": env_triplet,
            "adv_triplet": adv_triplet,
        }
        if self.environment_classifier is not None and self.adv_environment_classifier is not None:
            outputs["environment_logits"] = self.environment_classifier(
                environment_code.reshape(-1, environment_code.size(-1))
            ).reshape(batch_size, triplet_size, -1)
            outputs["adv_environment_logits"] = self.adv_environment_classifier(
                grad_reverse(speaker_code, self.grl_alpha).reshape(-1, speaker_code.size(-1))
            ).reshape(batch_size, triplet_size, -1)
        return outputs

    def extract_verification_embedding(self, waveforms: torch.Tensor) -> torch.Tensor:
        embeddings = self.encoder(waveforms)
        code = self.disentangler.encoder(embeddings)
        speaker_code = code[:, : self.disentangler.speaker_dim]
        return F.normalize(speaker_code, dim=-1)
