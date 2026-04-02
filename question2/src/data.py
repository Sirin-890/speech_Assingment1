from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset
from datasets import Audio, load_dataset

from .audio import WaveAugmenter, load_waveform, random_crop_or_pad


@dataclass(frozen=True)
class Utterance:
    row_index: int
    speaker_id: str
    chapter_id: str
    utterance_id: str
    path: str
    duration_seconds: float
    split: str


def read_manifest(path: str | Path) -> list[Utterance]:
    with open(path, "r", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        Utterance(
            row_index=int(row.get("row_index", 0)),
            speaker_id=row["speaker_id"],
            chapter_id=row["chapter_id"],
            utterance_id=row.get("utterance_id", row.get("id", "")),
            path=row.get("path", row.get("file", "")),
            duration_seconds=float(row["duration_seconds"]),
            split=row["split"],
        )
        for row in rows
    ]


def speaker_index_map(items: list[Utterance]) -> dict[str, int]:
    speakers = sorted({item.speaker_id for item in items})
    return {speaker_id: index for index, speaker_id in enumerate(speakers)}


class LibriSpeechTripletDataset(Dataset):
    """Triplets of same-speaker utterances with synthetic same/different environments."""

    def __init__(
        self,
        manifest_path: str | Path,
        sample_rate: int,
        segment_seconds: float,
        hf_cache_dir: str | None = None,
        hf_dataset_name: str = "openslr/librispeech_asr",
        hf_dataset_config: str = "clean",
        epoch_size: int | None = None,
    ) -> None:
        self.items = read_manifest(manifest_path)
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_seconds * sample_rate)
        self.augmenter = WaveAugmenter(sample_rate=sample_rate)
        self.hf_cache_dir = hf_cache_dir
        self.hf_dataset_name = hf_dataset_name
        self.hf_dataset_config = hf_dataset_config
        self.hf_datasets: dict[str, object] = {}
        self.by_speaker: dict[str, list[Utterance]] = {}
        self.env_label_map = {choice.name: index for index, choice in enumerate(self.augmenter.choices)}
        for item in self.items:
            self.by_speaker.setdefault(item.speaker_id, []).append(item)
        self.speakers = sorted(self.by_speaker)
        self.speaker_to_index = speaker_index_map(self.items)
        self.eligible_items = [item for item in self.items if len(self.by_speaker[item.speaker_id]) >= 2]
        if not self.eligible_items:
            raise ValueError("Need at least two utterances per speaker to construct triplets.")
        self.epoch_size = epoch_size or len(self.eligible_items)

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        anchor_item = self.eligible_items[index % len(self.eligible_items)]
        speaker_id = anchor_item.speaker_id
        pool = self.by_speaker[speaker_id]
        positive_candidates = [item for item in pool if item.utterance_id != anchor_item.utterance_id]
        positive_item = random.choice(positive_candidates) if positive_candidates else anchor_item
        negative_candidates = [
            item for item in pool if item.utterance_id not in {anchor_item.utterance_id, positive_item.utterance_id}
        ]
        negative_item = random.choice(negative_candidates) if negative_candidates else positive_item
        chosen = [anchor_item, positive_item, negative_item]
        same_aug, different_aug = self.augmenter.random_same_and_different()
        choices = [same_aug, same_aug, different_aug]
        env_labels = torch.tensor([self.env_label_map[choice.name] for choice in choices], dtype=torch.long)

        waveforms = []
        for item, aug in zip(chosen, choices):
            waveform = self._load_item_waveform(item)
            waveform = random_crop_or_pad(waveform, self.segment_samples)
            waveform = self.augmenter.apply(waveform, aug)
            waveforms.append(waveform.squeeze(0))

        return {
            "waveforms": torch.stack(waveforms, dim=0),
            "speaker_index": self.speaker_to_index[speaker_id],
            "environment_labels": env_labels,
        }

    def _load_item_waveform(self, item: Utterance) -> torch.Tensor:
        if item.path and Path(item.path).exists():
            return load_waveform(item.path, self.sample_rate)
        dataset = self._get_hf_split(item.split)
        audio = dataset[item.row_index]["audio"]["array"]
        waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        return waveform

    def _get_hf_split(self, split_name: str):
        if split_name not in self.hf_datasets:
            ds = load_dataset(
                self.hf_dataset_name,
                self.hf_dataset_config,
                split=split_name,
                cache_dir=self.hf_cache_dir,
            )
            ds = ds.cast_column("audio", Audio(sampling_rate=self.sample_rate))
            self.hf_datasets[split_name] = ds
        return self.hf_datasets[split_name]


class LibriSpeechEvalDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        sample_rate: int,
        hf_cache_dir: str | None = None,
        hf_dataset_name: str = "openslr/librispeech_asr",
        hf_dataset_config: str = "clean",
    ) -> None:
        self.items = read_manifest(manifest_path)
        self.sample_rate = sample_rate
        self.hf_cache_dir = hf_cache_dir
        self.hf_dataset_name = hf_dataset_name
        self.hf_dataset_config = hf_dataset_config
        self.hf_datasets: dict[str, object] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, str | torch.Tensor]:
        item = self.items[index]
        waveform = self._load_item_waveform(item)
        return {
            "utterance_id": item.utterance_id,
            "speaker_id": item.speaker_id,
            "waveform": waveform.squeeze(0),
        }

    def _load_item_waveform(self, item: Utterance) -> torch.Tensor:
        if item.path and Path(item.path).exists():
            return load_waveform(item.path, self.sample_rate)
        dataset = self._get_hf_split(item.split)
        audio = dataset[item.row_index]["audio"]["array"]
        waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        return waveform

    def _get_hf_split(self, split_name: str):
        if split_name not in self.hf_datasets:
            ds = load_dataset(
                self.hf_dataset_name,
                self.hf_dataset_config,
                split=split_name,
                cache_dir=self.hf_cache_dir,
            )
            ds = ds.cast_column("audio", Audio(sampling_rate=self.sample_rate))
            self.hf_datasets[split_name] = ds
        return self.hf_datasets[split_name]


def collate_triplets(batch: list[dict[str, torch.Tensor | int]]) -> dict[str, torch.Tensor]:
    waveforms = torch.stack([item["waveforms"] for item in batch], dim=0)
    speaker_index = torch.tensor([item["speaker_index"] for item in batch], dtype=torch.long)
    environment_labels = torch.stack([item["environment_labels"] for item in batch], dim=0)
    return {"waveforms": waveforms, "speaker_index": speaker_index, "environment_labels": environment_labels}
