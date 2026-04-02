from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data import LibriSpeechTripletDataset, collate_triplets, read_manifest, speaker_index_map
from src.io_utils import ensure_dir, load_yaml, save_json
from src.models import BaselineSpeakerSystem, DisentangledSpeakerSystem, TDNNSpeakerEncoder
from src.objectives import (
    environment_cross_entropy,
    mapc_loss,
    speaker_cross_entropy,
    triplet_environment_loss,
)



def choose_device(cfg):
    return cfg["device"] if cfg.get("device") != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



def create_model(cfg, n_speakers):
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



class Trainer:
    def __init__(self, model, loader, optimizer, cfg, device):
        self.model = model
        self.loader = loader
        self.optimizer = optimizer
        self.cfg = cfg
        self.device = device

    def _compute_losses(self, outputs, labels, env_labels):
        cfg = self.cfg

        if cfg["model_type"] == "baseline":
            spk_loss = speaker_cross_entropy(outputs["logits"], labels)
            return {
                "total": spk_loss,
                "speaker": spk_loss,
                "recon": torch.tensor(0.0, device=self.device),
                "env": torch.tensor(0.0, device=self.device),
                "corr": torch.tensor(0.0, device=self.device),
                "env_cls": torch.tensor(0.0, device=self.device),
            }

        
        spk_loss = speaker_cross_entropy(outputs["speaker_logits"], labels)

        recon_loss = torch.nn.functional.l1_loss(
            outputs["reconstructed"], outputs["embeddings"].detach()
        )

        env_loss = triplet_environment_loss(outputs["env_triplet"], margin=cfg["margin"])
        env_loss += cfg["adv_weight"] * triplet_environment_loss(
            outputs["adv_triplet"], margin=cfg["margin"]
        )

        corr_loss = mapc_loss(outputs["speaker_code"], outputs["environment_code"])

        if "environment_logits" in outputs:
            env_cls = environment_cross_entropy(outputs["environment_logits"], env_labels)
            env_cls += cfg.get("adv_class_weight", 0.5) * environment_cross_entropy(
                outputs["adv_environment_logits"], env_labels
            )
        else:
            env_cls = torch.tensor(0.0, device=self.device)

        total = (
            cfg["speaker_weight"] * spk_loss
            + cfg["recon_weight"] * recon_loss
            + cfg["env_weight"] * env_loss
            + cfg["corr_weight"] * corr_loss
            + cfg.get("env_class_weight", 0.0) * env_cls
        )

        return {
            "total": total,
            "speaker": spk_loss,
            "recon": recon_loss,
            "env": env_loss,
            "corr": corr_loss,
            "env_cls": env_cls,
        }

    def run_epoch(self, epoch_idx):
        self.model.train()

        stats = {k: 0.0 for k in ["total", "speaker", "recon", "env", "corr", "env_cls"]}
        steps = 0

        progress = tqdm(self.loader, desc=f"[Epoch {epoch_idx}]", leave=False)

        for batch in progress:
            wave = batch["waveforms"].to(self.device)
            labels = batch["speaker_index"].to(self.device)
            env_labels = batch["environment_labels"].to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(wave)

            losses = self._compute_losses(outputs, labels, env_labels)
            losses["total"].backward()
            self.optimizer.step()

            for k in stats:
                stats[k] += losses[k].item()

            steps += 1

            if steps % self.cfg.get("log_interval", 100) == 0:
                progress.set_postfix({
                    "loss": f"{stats['total']/steps:.4f}",
                    "spk": f"{stats['speaker']/steps:.4f}",
                })

        return {k: v / max(steps, 1) for k, v in stats.items()}



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    out_dir = ensure_dir(Path(args.output_dir))

    seed_all(cfg.get("seed", 7))
    device = choose_device(cfg)

    dataset = LibriSpeechTripletDataset(
        manifest_path=cfg["train_manifest"],
        sample_rate=cfg["sample_rate"],
        segment_seconds=cfg["segment_seconds"],
        hf_cache_dir=cfg.get("hf_cache_dir"),
        hf_dataset_name=cfg.get("hf_dataset_name", "openslr/librispeech_asr"),
        hf_dataset_config=cfg.get("hf_dataset_config", "clean"),
        epoch_size=cfg.get("epoch_size"),
    )

    n_speakers = len(speaker_index_map(read_manifest(cfg["train_manifest"])))

    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg.get("num_workers", 4),
        collate_fn=collate_triplets,
        drop_last=True,
    )

    model = create_model(cfg, n_speakers).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg.get("weight_decay", 0.0),
    )

    trainer = Trainer(model, loader, optimizer, cfg, device)

    history = []
    best_loss = float("inf")

    for epoch in range(1, cfg["epochs"] + 1):
        start = time.time()

        metrics = trainer.run_epoch(epoch)
        metrics["epoch"] = epoch
        metrics["time"] = time.time() - start

        history.append(metrics)

        if metrics["total"] < best_loss:
            best_loss = metrics["total"]
            torch.save({"model": model.state_dict()}, out_dir / "best.pt")

        torch.save({"model": model.state_dict()}, out_dir / "last.pt")

        print(f"[Epoch {epoch}] Loss: {metrics['total']:.4f}")

    save_json({"history": history}, out_dir / "train_log.json")


if __name__ == "__main__":
    main()