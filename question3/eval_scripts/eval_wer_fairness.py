# """
# eval_wer_fairness.py
# ────────────────────
# Evaluates a saved Wav2Vec2 model on a metadata CSV and reports:
#   - Overall WER / CER
#   - Per-group WER / CER  (gender or any demographic column)
#   - Max−Min WER gap (fairness metric)
#   - Saves a bar-chart: evaluation_scripts/wer_fairness_plot.png

# Usage:
#     python evaluation_scripts/eval_wer_fairness.py \
#         --model_dir checkpoints/fair_wav2vec2 \
#         --csv_path  cache/audit_subset/metadata.csv \
#         --group_col gender
# """

# import os
# import argparse
# import torch
# import torchaudio
# import pandas as pd
# from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
# from tqdm import tqdm
# import jiwer
# import matplotlib.pyplot as plt

# # ──────────────────────────────────────────
# # Helpers
# # ──────────────────────────────────────────
# def load_audio(path, target_sr=16000):
#     waveform, sr = torchaudio.load(path)
#     if waveform.shape[0] > 1:
#         waveform = waveform.mean(dim=0, keepdim=True)
#     if sr != target_sr:
#         waveform = torchaudio.functional.resample(waveform, sr, target_sr)
#     return waveform.squeeze().numpy()


# def transcribe_batch(model, processor, waveforms, device):
#     inputs = processor(
#         waveforms,
#         sampling_rate=16000,
#         return_tensors="pt",
#         padding=True
#     ).to(device)
#     with torch.no_grad():
#         logits = model(**inputs).logits
#     pred_ids = torch.argmax(logits, dim=-1)
#     return processor.batch_decode(pred_ids)


# def compute_wer_cer(references, hypotheses):
#     transform = jiwer.Compose([
#         jiwer.ToLowerCase(),
#         jiwer.RemovePunctuation(),
#         jiwer.Strip(),
#         jiwer.RemoveMultipleSpaces(),
#     ])

#     wer = jiwer.wer(
#         references,
#         hypotheses,
#         reference_transform=transform,
#         hypothesis_transform=transform
#     )

#     cer = jiwer.cer(
#         references,
#         hypotheses,
#         reference_transform=transform,
#         hypothesis_transform=transform
#     )

#     return round(wer * 100, 2), round(cer * 100, 2)

# # ──────────────────────────────────────────
# # Plot
# # ──────────────────────────────────────────
# def plot_group_wer(group_results: dict, save_path: str):
#     groups = list(group_results.keys())
#     wers  = [group_results[g]["WER"] for g in groups]
#     cers  = [group_results[g]["CER"] for g in groups]

#     x = range(len(groups))
#     width = 0.35

#     fig, axes = plt.subplots(1, 2, figsize=(12, 5))
#     fig.suptitle("Per-Group WER / CER (Fairness Evaluation)", fontsize=14, fontweight="bold")

#     # WER
#     bars = axes[0].bar([i - width/2 for i in x], wers, width, label="WER (%)", color="steelblue", edgecolor="black")
#     axes[0].set_title("Word Error Rate by Group")
#     axes[0].set_ylabel("WER (%)")
#     axes[0].set_xticks(list(x))
#     axes[0].set_xticklabels(groups)
#     axes[0].axhline(y=sum(wers)/len(wers), color="red", linestyle="--", label="Overall avg")
#     for bar, v in zip(bars, wers):
#         axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f"{v:.1f}%",
#                      ha="center", va="bottom", fontsize=9)
#     axes[0].legend()
#     axes[0].grid(axis="y", linestyle="--", alpha=0.5)

#     # CER
#     bars2 = axes[1].bar([i + width/2 for i in x], cers, width, label="CER (%)", color="tomato", edgecolor="black")
#     axes[1].set_title("Character Error Rate by Group")
#     axes[1].set_ylabel("CER (%)")
#     axes[1].set_xticks(list(x))
#     axes[1].set_xticklabels(groups)
#     axes[1].axhline(y=sum(cers)/len(cers), color="navy", linestyle="--", label="Overall avg")
#     for bar, v in zip(bars2, cers):
#         axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f"{v:.1f}%",
#                      ha="center", va="bottom", fontsize=9)
#     axes[1].legend()
#     axes[1].grid(axis="y", linestyle="--", alpha=0.5)

#     plt.tight_layout()
#     plt.savefig(save_path, dpi=150, bbox_inches="tight")
#     plt.close()
#     print(f"Plot saved: {save_path}")


# # ──────────────────────────────────────────
# # Main
# # ──────────────────────────────────────────
# def evaluate(model_dir, csv_path, group_col="gender", batch_size=8, audio_base="cache/audit_subset"):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Device: {device}")

#     processor = Wav2Vec2Processor.from_pretrained(model_dir)
#     model     = Wav2Vec2ForCTC.from_pretrained(model_dir).to(device)
#     model.eval()

#     df = pd.read_csv(csv_path)
#     print(f"Loaded {len(df)} samples from {csv_path}")

#     all_refs, all_hyps, all_groups = [], [], []

#     # Process in batches
#     for start in tqdm(range(0, len(df), batch_size), desc="Transcribing"):
#         batch_df = df.iloc[start : start + batch_size]
#         waveforms, refs, groups = [], [], []

#         for _, row in batch_df.iterrows():
#             audio_path = os.path.join(audio_base, row["audio_path"])
#             waveforms.append(load_audio(audio_path))
#             refs.append(row["sentence"])
#             groups.append(str(row[group_col]))

#         hyps = transcribe_batch(model, processor, waveforms, device)

#         all_refs.extend(refs)
#         all_hyps.extend(hyps)
#         all_groups.extend(groups)

#     # ── Overall metrics ──
#     overall_wer, overall_cer = compute_wer_cer(all_refs, all_hyps)
#     print(f"\n{'='*45}")
#     print(f"  Overall WER : {overall_wer:.2f}%")
#     print(f"  Overall CER : {overall_cer:.2f}%")
#     print(f"{'='*45}")

#     # ── Per-group metrics ──
#     group_results = {}
#     unique_groups = sorted(set(all_groups))

#     print(f"\nPer-Group Results (column: '{group_col}'):")
#     print(f"  {'Group':<15} {'WER (%)':>8}  {'CER (%)':>8}  {'Samples':>8}")
#     print(f"  {'-'*45}")

#     for group in unique_groups:
#         idx   = [i for i, g in enumerate(all_groups) if g == group]
#         refs  = [all_refs[i]  for i in idx]
#         hyps  = [all_hyps[i]  for i in idx]
#         wer, cer = compute_wer_cer(refs, hyps)
#         group_results[group] = {"WER": wer, "CER": cer, "n": len(idx)}
#         print(f"  {group:<15} {wer:>8.2f}  {cer:>8.2f}  {len(idx):>8}")

#     # ── Fairness gap ──
#     wer_values = [v["WER"] for v in group_results.values()]
#     gap = max(wer_values) - min(wer_values)
#     print(f"\n  Max−Min WER Gap (fairness): {gap:.2f}%")
#     print(f"  (Ideal = 0.00%  |  Lower is fairer)\n")

#     # ── Save results CSV ──
#     out_dir = os.path.dirname(os.path.abspath(__file__))
#     results_df = pd.DataFrame([
#         {"group": g, **v} for g, v in group_results.items()
#     ])
#     results_df.loc[len(results_df)] = {"group": "OVERALL", "WER": overall_wer, "CER": overall_cer, "n": len(df)}
#     csv_out = os.path.join(out_dir, "eval_results.csv")
#     results_df.to_csv(csv_out, index=False)
#     print(f"Results saved: {csv_out}")

#     # ── Plot ──
#     plot_path = os.path.join(out_dir, "wer_fairness_plot.png")
#     plot_group_wer(group_results, save_path=plot_path)

#     return group_results, overall_wer, overall_cer


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--model_dir",  default="checkpoints/fair_wav2vec2")
#     parser.add_argument("--csv_path",   default="cache/audit_subset/metadata.csv")
#     parser.add_argument("--group_col",  default="gender")
#     parser.add_argument("--batch_size", type=int, default=8)
#     parser.add_argument("--audio_base", default="cache/audit_subset")
#     args = parser.parse_args()

#     evaluate(
#         model_dir  = args.model_dir,
#         csv_path   = args.csv_path,
#         group_col  = args.group_col,
#         batch_size = args.batch_size,
#         audio_base = args.audio_base,
#     )



"""
eval_wer_fairness.py
────────────────────
Evaluates a saved Wav2Vec2 model on a metadata CSV and reports:
  - Overall WER / CER
  - Per-group WER / CER  (gender or any demographic column)
  - Max−Min WER gap (fairness metric)
  - Saves a bar-chart: evaluation_scripts/wer_fairness_plot.png
"""

import os
import argparse
import torch
import torchaudio
import pandas as pd
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from tqdm import tqdm
import jiwer
import matplotlib.pyplot as plt

# ──────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────
def load_audio(path, target_sr=16000):
    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    return waveform.squeeze().numpy()


def transcribe_batch(model, processor, waveforms, device):
    inputs = processor(
        waveforms,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    pred_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(pred_ids)


# ✅ FIXED FUNCTION (VERSION SAFE)
def compute_wer_cer(references, hypotheses):
    transform = jiwer.Compose([
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.Strip(),
        jiwer.RemoveMultipleSpaces(),
    ])

    # Apply transforms manually (robust across versions)
    references = [transform(r) for r in references]
    hypotheses = [transform(h) for h in hypotheses]

    wer = jiwer.wer(references, hypotheses)
    cer = jiwer.cer(references, hypotheses)

    return round(wer * 100, 2), round(cer * 100, 2)


# ──────────────────────────────────────────
# Plot
# ──────────────────────────────────────────
def plot_group_wer(group_results: dict, save_path: str):
    groups = list(group_results.keys())
    wers  = [group_results[g]["WER"] for g in groups]
    cers  = [group_results[g]["CER"] for g in groups]

    x = range(len(groups))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Per-Group WER / CER (Fairness Evaluation)", fontsize=14, fontweight="bold")

    # WER
    bars = axes[0].bar([i - width/2 for i in x], wers, width,
                       label="WER (%)", color="steelblue", edgecolor="black")
    axes[0].set_title("Word Error Rate by Group")
    axes[0].set_ylabel("WER (%)")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(groups)
    axes[0].axhline(y=sum(wers)/len(wers), color="red", linestyle="--", label="Overall avg")

    for bar, v in zip(bars, wers):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.3,
                     f"{v:.1f}%", ha="center", fontsize=9)

    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # CER
    bars2 = axes[1].bar([i + width/2 for i in x], cers, width,
                        label="CER (%)", color="tomato", edgecolor="black")
    axes[1].set_title("Character Error Rate by Group")
    axes[1].set_ylabel("CER (%)")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(groups)
    axes[1].axhline(y=sum(cers)/len(cers), color="navy", linestyle="--", label="Overall avg")

    for bar, v in zip(bars2, cers):
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.3,
                     f"{v:.1f}%", ha="center", fontsize=9)

    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {save_path}")


# ──────────────────────────────────────────
# Main
# ──────────────────────────────────────────
def evaluate(model_dir, csv_path, group_col="gender", batch_size=8, audio_base="cache/audit_subset"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    processor = Wav2Vec2Processor.from_pretrained(model_dir)
    model     = Wav2Vec2ForCTC.from_pretrained(model_dir).to(device)
    model.eval()

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} samples from {csv_path}")

    all_refs, all_hyps, all_groups = [], [], []

    for start in tqdm(range(0, len(df), batch_size), desc="Transcribing"):
        batch_df = df.iloc[start : start + batch_size]

        waveforms, refs, groups = [], [], []

        for _, row in batch_df.iterrows():
            audio_path = os.path.join(audio_base, row["audio_path"])
            waveforms.append(load_audio(audio_path))
            refs.append(row["sentence"])
            groups.append(str(row[group_col]))

        hyps = transcribe_batch(model, processor, waveforms, device)

        all_refs.extend(refs)
        all_hyps.extend(hyps)
        all_groups.extend(groups)

    # Overall
    overall_wer, overall_cer = compute_wer_cer(all_refs, all_hyps)

    print(f"\n{'='*45}")
    print(f"  Overall WER : {overall_wer:.2f}%")
    print(f"  Overall CER : {overall_cer:.2f}%")
    print(f"{'='*45}")

    # Per-group
    group_results = {}
    unique_groups = sorted(set(all_groups))

    print(f"\nPer-Group Results (column: '{group_col}'):")
    print(f"  {'Group':<15} {'WER (%)':>8}  {'CER (%)':>8}  {'Samples':>8}")
    print(f"  {'-'*45}")

    for group in unique_groups:
        idx = [i for i, g in enumerate(all_groups) if g == group]

        refs = [all_refs[i] for i in idx]
        hyps = [all_hyps[i] for i in idx]

        wer, cer = compute_wer_cer(refs, hyps)

        group_results[group] = {"WER": wer, "CER": cer, "n": len(idx)}

        print(f"  {group:<15} {wer:>8.2f}  {cer:>8.2f}  {len(idx):>8}")

    # Fairness gap
    wer_values = [v["WER"] for v in group_results.values()]
    gap = max(wer_values) - min(wer_values)

    print(f"\n  Max−Min WER Gap (fairness): {gap:.2f}%")
    print(f"  (Ideal = 0.00% | Lower is fairer)\n")

    # Save CSV
    out_dir = os.path.dirname(os.path.abspath(__file__))
    results_df = pd.DataFrame([
        {"group": g, **v} for g, v in group_results.items()
    ])

    results_df.loc[len(results_df)] = {
        "group": "OVERALL",
        "WER": overall_wer,
        "CER": overall_cer,
        "n": len(df)
    }

    csv_out = os.path.join(out_dir, "eval_results.csv")
    results_df.to_csv(csv_out, index=False)
    print(f"Results saved: {csv_out}")

    # Plot
    plot_path = os.path.join(out_dir, "wer_fairness_plot.png")
    plot_group_wer(group_results, save_path=plot_path)

    return group_results, overall_wer, overall_cer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir",  default="checkpoints/fair_wav2vec2")
    parser.add_argument("--csv_path",   default="cache/audit_subset/metadata.csv")
    parser.add_argument("--group_col",  default="gender")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--audio_base", default="cache/audit_subset")

    args = parser.parse_args()

    evaluate(
        model_dir  = args.model_dir,
        csv_path   = args.csv_path,
        group_col  = args.group_col,
        batch_size = args.batch_size,
        audio_base = args.audio_base,
    )