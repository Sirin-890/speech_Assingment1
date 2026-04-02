from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import LibriSpeechEvalDataset, read_manifest, speaker_index_map
from src.io_utils import ensure_dir, load_yaml, save_json
from src.metrics import compute_eer, compute_min_dcf, save_score_histogram, write_result_table
from src.models import BaselineSpeakerSystem, DisentangledSpeakerSystem, TDNNSpeakerEncoder



def initialize_system(cfg: dict, n_speakers: int):
    encoder = TDNNSpeakerEncoder(
        sample_rate=cfg["sample_rate"],
        n_mels=cfg["n_mels"],
        embedding_dim=cfg["embedding_dim"],
        channels=cfg["channels"],
    )

    if cfg["model_type"] == "baseline":
        return BaselineSpeakerSystem(encoder, n_speakers)

    return DisentangledSpeakerSystem(
        encoder=encoder,
        num_speakers=n_speakers,
        speaker_dim=cfg["speaker_dim"],
        environment_dim=cfg["environment_dim"],
        discriminator_dim=cfg["discriminator_dim"],
        grl_alpha=cfg["grl_alpha"],
        num_env_classes=cfg.get("num_env_classes", 0),
    )


def generate_pairs(items, pos_limit=8, neg_limit=1000):
    speaker_groups = {}

    for sample in items:
        speaker_groups.setdefault(sample.speaker_id, []).append(sample)

    pos_pairs = []
    for spk, samples in speaker_groups.items():
        if len(samples) < 2:
            continue

        all_pairs = [(a, b) for i, a in enumerate(samples) for b in samples[i + 1:]]
        random.shuffle(all_pairs)

        for a, b in all_pairs[:pos_limit]:
            pos_pairs.append((1, a.utterance_id, b.utterance_id))

    neg_pairs = []
    speakers = list(speaker_groups.keys())

    for _ in range(neg_limit):
        spk_a, spk_b = random.sample(speakers, 2)
        utt_a = random.choice(speaker_groups[spk_a])
        utt_b = random.choice(speaker_groups[spk_b])

        neg_pairs.append((0, utt_a.utterance_id, utt_b.utterance_id))

    return pos_pairs + neg_pairs



def extract_embeddings(model, dataloader, device):
    embeddings = {}

    with torch.no_grad():
        for batch in dataloader:
            uid = batch["utterance_id"][0]
            waveform = batch["waveform"].to(device)

            vector = model.extract_verification_embedding(waveform)
            embeddings[uid] = vector.squeeze().cpu()

    return embeddings


def evaluate_system(model, dataset, cfg, device):
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.get("num_workers", 2),
    )

    embeddings = extract_embeddings(model, loader, device)

    trials = generate_pairs(
        dataset.items,
        pos_limit=cfg.get("eval_positive_per_speaker", 8),
        neg_limit=cfg.get("eval_negative_trials", 1000),
    )

    labels, scores, records = [], [], []

    for label, u1, u2 in trials:
        sim = torch.nn.functional.cosine_similarity(
            embeddings[u1], embeddings[u2], dim=0
        ).item()

        labels.append(label)
        scores.append(sim)

        records.append({
            "label": label,
            "utt_a": u1,
            "utt_b": u2,
            "score": sim
        })

    return np.array(labels), np.array(scores), records



def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    seed = cfg.get("eval_seed", cfg.get("seed", 7))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = "cuda" if torch.cuda.is_available() and cfg.get("device", "auto") != "cpu" else "cpu"

    train_items = read_manifest(cfg["train_manifest"])
    n_speakers = len(speaker_index_map(train_items))

    model = initialize_system(cfg, n_speakers).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dataset = LibriSpeechEvalDataset(
        cfg["eval_manifest"],
        sample_rate=cfg["sample_rate"],
        hf_cache_dir=cfg.get("hf_cache_dir"),
        hf_dataset_name=cfg.get("hf_dataset_name", "openslr/librispeech_asr"),
        hf_dataset_config=cfg.get("hf_dataset_config", "clean"),
    )

    labels, scores, rows = evaluate_system(model, dataset, cfg, device)

    eer = compute_eer(labels, scores)
    min_dcf = compute_min_dcf(labels, scores)

    out_dir = ensure_dir(Path(args.output_dir))

    save_score_histogram(labels, scores,  "histo.png")

 

    save_json(
        {
            "eer": eer,
            "eer_percent": eer * 100,
            "min_dcf": min_dcf,
            "num_trials": len(rows),
        },
        out_dir / "res.json"
    )


if __name__ == "__main__":
    run()