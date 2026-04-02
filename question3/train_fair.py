# # import os
# # import torch
# # import torchaudio
# # import pandas as pd
# # import torch.nn as nn
# # from torch.optim import AdamW
# # from torch.utils.data import Dataset, DataLoader
# # from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
# # from tqdm import tqdm

# # # ==========================================
# # # 1. Dataset
# # # ==========================================
# # class CommonVoiceFairDataset(Dataset):
# #     def __init__(self, csv_path, processor, target_sr=16000):
# #         self.data = pd.read_csv(csv_path)
# #         self.processor = processor
# #         self.target_sr = target_sr

# #     def __len__(self):
# #         return len(self.data)

# #     def __getitem__(self, idx):
# #         row = self.data.iloc[idx]

# #         audio_path = os.path.join("cache/audit_subset", row["audio_path"])
# #         waveform, sr = torchaudio.load(audio_path)

# #         # Mono
# #         if waveform.shape[0] > 1:
# #             waveform = waveform.mean(dim=0, keepdim=True)

# #         # Resample
# #         if sr != self.target_sr:
# #             waveform = torchaudio.functional.resample(waveform, sr, self.target_sr)

# #         # Audio → input_values
# #         input_values = self.processor(
# #             waveform.squeeze().numpy(),
# #             sampling_rate=self.target_sr
# #         ).input_values[0]

# #         # Text → labels
# #         # with self.processor.as_target_processor():
# #         labels = self.processor.tokenizer(row["sentence"]).input_ids

# #         return {
# #             "input_values": input_values,
# #             "labels": labels,
# #             "group": row["gender"]
# #         }

# # # ==========================================
# # # 2. Collate Function (FIXED)
# # # ==========================================
# # def collate_fn(batch, processor):
# #     input_features = [{"input_values": item["input_values"]} for item in batch]
# #     label_features = [{"input_ids": item["labels"]} for item in batch]
# #     groups = [item["group"] for item in batch]

# #     batch_inputs = processor.feature_extractor.pad(
# #         input_features,
# #         padding=True,
# #         return_attention_mask=True,
# #         return_tensors="pt"
# #     )

# #     batch_labels = processor.tokenizer.pad(
# #         label_features,
# #         padding=True,
# #         return_tensors="pt"
# #     )

# #     labels = batch_labels["input_ids"].masked_fill(
# #         batch_labels["attention_mask"] == 0, -100
# #     )

# #     input_lengths = torch.tensor([len(item["input_values"]) for item in batch])
# #     target_lengths = torch.sum(batch_labels["attention_mask"], dim=-1)

# #     return {
# #         "input_values": batch_inputs["input_values"],
# #         "attention_mask": batch_inputs["attention_mask"],
# #         "labels": labels,
# #         "input_lengths": input_lengths,
# #         "target_lengths": target_lengths,
# #         "groups": groups
# #     }

# # # ==========================================
# # # 3. Fairness Loss
# # # ==========================================
# # class GroupFairnessLoss(nn.Module):
# #     def __init__(self, lambda_fair=0.5):
# #         super().__init__()
# #         self.lambda_fair = lambda_fair

# #     def forward(self, item_losses, groups):
# #         group_loss_dict = {}

# #         for loss, group in zip(item_losses, groups):
# #             group_loss_dict.setdefault(group, []).append(loss)

# #         avg_group_losses = [
# #             torch.stack(losses).mean()
# #             for losses in group_loss_dict.values()
# #             if len(losses) > 0
# #         ]

# #         if len(avg_group_losses) > 1:
# #             fairness_penalty = torch.var(torch.stack(avg_group_losses))
# #         else:
# #             fairness_penalty = torch.tensor(0.0, device=item_losses.device)

# #         return self.lambda_fair * fairness_penalty

# # # ==========================================
# # # 4. Training
# # # ==========================================
# # def train_with_fairness(
# #     csv_metadata_path="cache/audit_subset/metadata.csv",
# #     epochs=3,
# #     batch_size=4
# # ):
# #     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# #     print(f"Using device: {device}")

# #     model_id = "facebook/wav2vec2-base-960h"

# #     processor = Wav2Vec2Processor.from_pretrained(model_id)
# #     model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device)

# #     model.freeze_feature_encoder()

# #     optimizer = AdamW(model.parameters(), lr=1e-6)

# #     pad_token_id = processor.tokenizer.pad_token_id
# #     ctc_loss_fn = nn.CTCLoss(blank=pad_token_id, reduction="none")
# #     fairness_loss_fn = GroupFairnessLoss(lambda_fair=1.0)

# #     dataset = CommonVoiceFairDataset(csv_metadata_path, processor)

# #     dataloader = DataLoader(
# #         dataset,
# #         batch_size=batch_size,
# #         shuffle=True,
# #         collate_fn=lambda batch: collate_fn(batch, processor)
# #     )

# #     model.train()

# #     for epoch in range(epochs):
# #         epoch_task_loss = 0.0
# #         epoch_fairness_loss = 0.0

# #         progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")

# #         for batch in progress_bar:
# #             optimizer.zero_grad()

# #             input_values = batch["input_values"].to(device)
# #             attention_mask = batch["attention_mask"].to(device)
# #             labels = batch["labels"].to(device)
# #             input_lengths = batch["input_lengths"].to(device)
# #             target_lengths = batch["target_lengths"].to(device)
# #             groups = batch["groups"]

# #             outputs = model(input_values, attention_mask=attention_mask)
# #             logits = outputs.logits

# #             log_probs = nn.functional.log_softmax(logits, dim=-1).transpose(0, 1)

# #             # Downsampled lengths
# #             downsampled_lengths = model._get_feat_extract_output_lengths(input_lengths)

# #             # Remove -100 before passing to CTC
# #             labels_for_ctc = labels.clone()
# #             labels_for_ctc[labels_for_ctc == -100] = pad_token_id

# #             item_losses = ctc_loss_fn(
# #                 log_probs,
# #                 labels_for_ctc,
# #                 downsampled_lengths,
# #                 target_lengths
# #             )

# #             fairness_penalty = fairness_loss_fn(item_losses, groups)
# #             mean_task_loss = item_losses.mean()

# #             total_loss = mean_task_loss + fairness_penalty
# #             total_loss.backward()
# #             optimizer.step()

# #             epoch_task_loss += mean_task_loss.item()
# #             epoch_fairness_loss += fairness_penalty.item()

# #             progress_bar.set_postfix({
# #                 "Task Loss": f"{mean_task_loss.item():.3f}",
# #                 "Fair": f"{fairness_penalty.item():.4f}"
# #             })

# #         print(f"\n--- Epoch {epoch+1} ---")
# #         print(f"Avg Task Loss: {epoch_task_loss / len(dataloader):.4f}")
# #         print(f"Avg Fairness: {epoch_fairness_loss / len(dataloader):.4f}\n")

# # # ==========================================
# # # Run
# # # ==========================================
# # if __name__ == "__main__":
# #     train_with_fairness("cache/audit_subset/metadata.csv")



# import os
# import torch
# import torchaudio
# import pandas as pd
# import torch.nn as nn
# from torch.optim import AdamW
# from torch.utils.data import Dataset, DataLoader
# from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
# from tqdm import tqdm
# import matplotlib.pyplot as plt
# import matplotlib.gridspec as gridspec

# # ==========================================
# # 1. Dataset
# # ==========================================
# class CommonVoiceFairDataset(Dataset):
#     def __init__(self, csv_path, processor, target_sr=16000):
#         self.data = pd.read_csv(csv_path)
#         self.processor = processor
#         self.target_sr = target_sr

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         row = self.data.iloc[idx]

#         audio_path = os.path.join("cache/audit_subset", row["audio_path"])
#         waveform, sr = torchaudio.load(audio_path)

#         # Mono
#         if waveform.shape[0] > 1:
#             waveform = waveform.mean(dim=0, keepdim=True)

#         # Resample
#         if sr != self.target_sr:
#             waveform = torchaudio.functional.resample(waveform, sr, self.target_sr)

#         # Audio → input_values
#         input_values = self.processor(
#             waveform.squeeze().numpy(),
#             sampling_rate=self.target_sr
#         ).input_values[0]

#         # Text → labels
#         labels = self.processor.tokenizer(row["sentence"]).input_ids

#         return {
#             "input_values": input_values,
#             "labels": labels,
#             "group": row["gender"]
#         }

# # ==========================================
# # 2. Collate Function
# # ==========================================
# def collate_fn(batch, processor):
#     input_features = [{"input_values": item["input_values"]} for item in batch]
#     label_features = [{"input_ids": item["labels"]} for item in batch]
#     groups = [item["group"] for item in batch]

#     batch_inputs = processor.feature_extractor.pad(
#         input_features,
#         padding=True,
#         return_attention_mask=True,
#         return_tensors="pt"
#     )

#     batch_labels = processor.tokenizer.pad(
#         label_features,
#         padding=True,
#         return_tensors="pt"
#     )

#     labels = batch_labels["input_ids"].masked_fill(
#         batch_labels["attention_mask"] == 0, -100
#     )

#     input_lengths = torch.tensor([len(item["input_values"]) for item in batch])
#     target_lengths = torch.sum(batch_labels["attention_mask"], dim=-1)

#     return {
#         "input_values": batch_inputs["input_values"],
#         "attention_mask": batch_inputs["attention_mask"],
#         "labels": labels,
#         "input_lengths": input_lengths,
#         "target_lengths": target_lengths,
#         "groups": groups
#     }

# # ==========================================
# # 3. Fairness Loss
# # ==========================================
# class GroupFairnessLoss(nn.Module):
#     def __init__(self, lambda_fair=0.5):
#         super().__init__()
#         self.lambda_fair = lambda_fair

#     def forward(self, item_losses, groups):
#         group_loss_dict = {}

#         for loss, group in zip(item_losses, groups):
#             group_loss_dict.setdefault(group, []).append(loss)

#         avg_group_losses = [
#             torch.stack(losses).mean()
#             for losses in group_loss_dict.values()
#             if len(losses) > 0
#         ]

#         if len(avg_group_losses) > 1:
#             fairness_penalty = torch.var(torch.stack(avg_group_losses))
#         else:
#             fairness_penalty = torch.tensor(0.0, device=item_losses.device)

#         return self.lambda_fair * fairness_penalty

# # ==========================================
# # 4. Plotting
# # ==========================================
# def plot_training_metrics(history: dict, save_path: str = "fairness_training_plots.png"):
#     """
#     Plots 4 panels:
#       1. Task loss per epoch
#       2. Fairness penalty per epoch
#       3. Per-group loss per epoch
#       4. Loss gap (max - min group loss) per epoch
#     """
#     epochs = list(range(1, len(history["task_loss"]) + 1))
#     groups = [g for g in history["group_losses"].keys()]
#     colors = plt.cm.Set1.colors

#     fig = plt.figure(figsize=(16, 10))
#     fig.suptitle("Fairness-Aware Training Metrics", fontsize=16, fontweight="bold", y=1.01)
#     gs = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)

#     # --- Panel 1: Task Loss ---
#     ax1 = fig.add_subplot(gs[0, 0])
#     ax1.plot(epochs, history["task_loss"], marker="o", color="steelblue", linewidth=2, label="Avg Task Loss")
#     ax1.set_title("Task Loss (CTC) per Epoch")
#     ax1.set_xlabel("Epoch")
#     ax1.set_ylabel("Loss")
#     ax1.set_xticks(epochs)
#     ax1.legend()
#     ax1.grid(True, linestyle="--", alpha=0.5)

#     # --- Panel 2: Fairness Penalty ---
#     ax2 = fig.add_subplot(gs[0, 1])
#     ax2.plot(epochs, history["fairness_loss"], marker="s", color="tomato", linewidth=2, label="Fairness Penalty")
#     ax2.set_title("Fairness Penalty (Group Loss Variance) per Epoch")
#     ax2.set_xlabel("Epoch")
#     ax2.set_ylabel("Penalty")
#     ax2.set_xticks(epochs)
#     ax2.legend()
#     ax2.grid(True, linestyle="--", alpha=0.5)

#     # --- Panel 3: Per-Group Loss ---
#     ax3 = fig.add_subplot(gs[1, 0])
#     for i, group in enumerate(groups):
#         ax3.plot(
#             epochs,
#             history["group_losses"][group],
#             marker="^",
#             color=colors[i % len(colors)],
#             linewidth=2,
#             label=f"Group: {group}"
#         )
#     ax3.set_title("Per-Group Avg CTC Loss per Epoch")
#     ax3.set_xlabel("Epoch")
#     ax3.set_ylabel("Loss")
#     ax3.set_xticks(epochs)
#     ax3.legend()
#     ax3.grid(True, linestyle="--", alpha=0.5)

#     # --- Panel 4: Loss Gap Between Groups ---
#     ax4 = fig.add_subplot(gs[1, 1])
#     group_loss_matrix = [history["group_losses"][g] for g in groups]  # shape: (n_groups, n_epochs)
#     loss_gap = [
#         max(group_loss_matrix[g][e] for g in range(len(groups))) -
#         min(group_loss_matrix[g][e] for g in range(len(groups)))
#         for e in range(len(epochs))
#     ]
#     ax4.bar(epochs, loss_gap, color="mediumpurple", alpha=0.8, edgecolor="black")
#     ax4.set_title("Max−Min Group Loss Gap per Epoch\n(Lower = Fairer)")
#     ax4.set_xlabel("Epoch")
#     ax4.set_ylabel("Loss Gap")
#     ax4.set_xticks(epochs)
#     ax4.grid(True, linestyle="--", alpha=0.5, axis="y")

#     plt.savefig(save_path, bbox_inches="tight", dpi=150)
#     plt.close()
#     print(f"\nPlots saved to: {save_path}")

# # ==========================================
# # 5. Training
# # ==========================================
# def train_with_fairness(
#     csv_metadata_path="cache/audit_subset/metadata.csv",
#     epochs=3,
#     batch_size=4,
#     plot_path="fairness_training_plots.png"
# ):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Using device: {device}")

#     model_id = "facebook/wav2vec2-base-960h"

#     processor = Wav2Vec2Processor.from_pretrained(model_id)
#     model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device)

#     model.freeze_feature_encoder()

#     optimizer = AdamW(model.parameters(), lr=1e-6)

#     pad_token_id = processor.tokenizer.pad_token_id
#     ctc_loss_fn = nn.CTCLoss(blank=pad_token_id, reduction="none")
#     fairness_loss_fn = GroupFairnessLoss(lambda_fair=1.0)

#     dataset = CommonVoiceFairDataset(csv_metadata_path, processor)

#     dataloader = DataLoader(
#         dataset,
#         batch_size=batch_size,
#         shuffle=True,
#         collate_fn=lambda batch: collate_fn(batch, processor)
#     )

#     # History dict for plotting
#     history = {
#         "task_loss": [],
#         "fairness_loss": [],
#         "group_losses": {}   # populated dynamically once groups are seen
#     }

#     model.train()

#     for epoch in range(epochs):
#         epoch_task_loss = 0.0
#         epoch_fairness_loss = 0.0
#         epoch_group_loss_sum = {}   # group -> sum of per-item losses
#         epoch_group_count = {}      # group -> count

#         progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")

#         for batch in progress_bar:
#             optimizer.zero_grad()

#             input_values = batch["input_values"].to(device)
#             attention_mask = batch["attention_mask"].to(device)
#             labels = batch["labels"].to(device)
#             input_lengths = batch["input_lengths"].to(device)
#             target_lengths = batch["target_lengths"].to(device)
#             groups = batch["groups"]

#             outputs = model(input_values, attention_mask=attention_mask)
#             logits = outputs.logits

#             log_probs = nn.functional.log_softmax(logits, dim=-1).transpose(0, 1)

#             downsampled_lengths = model._get_feat_extract_output_lengths(input_lengths)

#             labels_for_ctc = labels.clone()
#             labels_for_ctc[labels_for_ctc == -100] = pad_token_id

#             item_losses = ctc_loss_fn(
#                 log_probs,
#                 labels_for_ctc,
#                 downsampled_lengths,
#                 target_lengths
#             )

#             fairness_penalty = fairness_loss_fn(item_losses, groups)
#             mean_task_loss = item_losses.mean()

#             total_loss = mean_task_loss + fairness_penalty
#             total_loss.backward()
#             optimizer.step()

#             epoch_task_loss += mean_task_loss.item()
#             epoch_fairness_loss += fairness_penalty.item()

#             # Accumulate per-group losses (detached, CPU)
#             for loss_val, group in zip(item_losses.detach().cpu().tolist(), groups):
#                 epoch_group_loss_sum[group] = epoch_group_loss_sum.get(group, 0.0) + loss_val
#                 epoch_group_count[group] = epoch_group_count.get(group, 0) + 1

#             progress_bar.set_postfix({
#                 "Task Loss": f"{mean_task_loss.item():.3f}",
#                 "Fair": f"{fairness_penalty.item():.4f}"
#             })

#         # --- End of epoch: record metrics ---
#         avg_task = epoch_task_loss / len(dataloader)
#         avg_fair = epoch_fairness_loss / len(dataloader)
#         history["task_loss"].append(avg_task)
#         history["fairness_loss"].append(avg_fair)

#         print(f"\n--- Epoch {epoch+1} ---")
#         print(f"Avg Task Loss: {avg_task:.4f}")
#         print(f"Avg Fairness: {avg_fair:.4f}")
#         print("Per-Group Avg Loss:")
#         for group in sorted(epoch_group_loss_sum.keys()):
#             avg_group = epoch_group_loss_sum[group] / epoch_group_count[group]
#             history["group_losses"].setdefault(group, []).append(avg_group)
#             print(f"  {group}: {avg_group:.4f}")
#         print()

#     # --- Plot after all epochs ---
#     plot_training_metrics(history, save_path=plot_path)

# # ==========================================
# # Run
# # ==========================================
# if __name__ == "__main__":
#     train_with_fairness(
#         csv_metadata_path="cache/audit_subset/metadata.csv",
#         plot_path="fairness_training_plots.png"
#     )




import os
import torch
import torchaudio
import pandas as pd
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ==========================================
# 1. Dataset
# ==========================================
class CommonVoiceFairDataset(Dataset):
    def __init__(self, csv_path, processor, target_sr=16000):
        self.data = pd.read_csv(csv_path)
        self.processor = processor
        self.target_sr = target_sr

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        audio_path = os.path.join("cache/audit_subset", row["audio_path"])
        waveform, sr = torchaudio.load(audio_path)

        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample
        if sr != self.target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, self.target_sr)

        # Audio → input_values
        input_values = self.processor(
            waveform.squeeze().numpy(),
            sampling_rate=self.target_sr
        ).input_values[0]

        # Text → labels
        labels = self.processor.tokenizer(row["sentence"]).input_ids

        return {
            "input_values": input_values,
            "labels": labels,
            "group": row["gender"]
        }

# ==========================================
# 2. Collate Function
# ==========================================
def collate_fn(batch, processor):
    input_features = [{"input_values": item["input_values"]} for item in batch]
    label_features = [{"input_ids": item["labels"]} for item in batch]
    groups = [item["group"] for item in batch]

    batch_inputs = processor.feature_extractor.pad(
        input_features,
        padding=True,
        return_attention_mask=True,
        return_tensors="pt"
    )

    batch_labels = processor.tokenizer.pad(
        label_features,
        padding=True,
        return_tensors="pt"
    )

    labels = batch_labels["input_ids"].masked_fill(
        batch_labels["attention_mask"] == 0, -100
    )

    input_lengths = torch.tensor([len(item["input_values"]) for item in batch])
    target_lengths = torch.sum(batch_labels["attention_mask"], dim=-1)

    return {
        "input_values": batch_inputs["input_values"],
        "attention_mask": batch_inputs["attention_mask"],
        "labels": labels,
        "input_lengths": input_lengths,
        "target_lengths": target_lengths,
        "groups": groups
    }

# ==========================================
# 3. Fairness Loss
# ==========================================
class GroupFairnessLoss(nn.Module):
    def __init__(self, lambda_fair=0.5):
        super().__init__()
        self.lambda_fair = lambda_fair

    def forward(self, item_losses, groups):
        group_loss_dict = {}

        for loss, group in zip(item_losses, groups):
            group_loss_dict.setdefault(group, []).append(loss)

        avg_group_losses = [
            torch.stack(losses).mean()
            for losses in group_loss_dict.values()
            if len(losses) > 0
        ]

        if len(avg_group_losses) > 1:
            fairness_penalty = torch.var(torch.stack(avg_group_losses))
        else:
            fairness_penalty = torch.tensor(0.0, device=item_losses.device)

        return self.lambda_fair * fairness_penalty*0.01

# ==========================================
# 4. Plotting
# ==========================================
def plot_training_metrics(history: dict, save_path: str = "fairness_training_plots.png"):
    """
    Plots 4 panels:
      1. Task loss per epoch
      2. Fairness penalty per epoch
      3. Per-group loss per epoch
      4. Loss gap (max - min group loss) per epoch
    """
    epochs = list(range(1, len(history["task_loss"]) + 1))
    groups = [g for g in history["group_losses"].keys()]
    colors = plt.cm.Set1.colors

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Fairness-Aware Training Metrics", fontsize=16, fontweight="bold", y=1.01)
    gs = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)

    # --- Panel 1: Task Loss ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(epochs, history["task_loss"], marker="o", color="steelblue", linewidth=2, label="Avg Task Loss")
    ax1.set_title("Task Loss (CTC) per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_xticks(epochs)
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    # --- Panel 2: Fairness Penalty ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, history["fairness_loss"], marker="s", color="tomato", linewidth=2, label="Fairness Penalty")
    ax2.set_title("Fairness Penalty (Group Loss Variance) per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Penalty")
    ax2.set_xticks(epochs)
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    # --- Panel 3: Per-Group Loss ---
    ax3 = fig.add_subplot(gs[1, 0])
    for i, group in enumerate(groups):
        ax3.plot(
            epochs,
            history["group_losses"][group],
            marker="^",
            color=colors[i % len(colors)],
            linewidth=2,
            label=f"Group: {group}"
        )
    ax3.set_title("Per-Group Avg CTC Loss per Epoch")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Loss")
    ax3.set_xticks(epochs)
    ax3.legend()
    ax3.grid(True, linestyle="--", alpha=0.5)

    # --- Panel 4: Loss Gap Between Groups ---
    ax4 = fig.add_subplot(gs[1, 1])
    group_loss_matrix = [history["group_losses"][g] for g in groups]  # shape: (n_groups, n_epochs)
    loss_gap = [
        max(group_loss_matrix[g][e] for g in range(len(groups))) -
        min(group_loss_matrix[g][e] for g in range(len(groups)))
        for e in range(len(epochs))
    ]
    ax4.bar(epochs, loss_gap, color="mediumpurple", alpha=0.8, edgecolor="black")
    ax4.set_title("Max−Min Group Loss Gap per Epoch\n(Lower = Fairer)")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Loss Gap")
    ax4.set_xticks(epochs)
    ax4.grid(True, linestyle="--", alpha=0.5, axis="y")

    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\nPlots saved to: {save_path}")

# ==========================================
# 5. Training
# ==========================================
def train_with_fairness(
    csv_metadata_path="cache/audit_subset/metadata.csv",
    epochs=3,
    batch_size=4,
    plot_path="fairness_training_plots.png",
    save_dir="checkpoints/fair_wav2vec2"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_id = "facebook/wav2vec2-base-960h"

    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device)

    model.freeze_feature_encoder()

    optimizer = AdamW(model.parameters(), lr=1e-6)

    pad_token_id = processor.tokenizer.pad_token_id
    ctc_loss_fn = nn.CTCLoss(blank=pad_token_id, reduction="none")
    fairness_loss_fn = GroupFairnessLoss(lambda_fair=1.0)

    dataset = CommonVoiceFairDataset(csv_metadata_path, processor)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, processor)
    )

    # History dict for plotting
    history = {
        "task_loss": [],
        "fairness_loss": [],
        "group_losses": {}   # populated dynamically once groups are seen
    }

    model.train()

    for epoch in range(epochs):
        epoch_task_loss = 0.0
        epoch_fairness_loss = 0.0
        epoch_group_loss_sum = {}   # group -> sum of per-item losses
        epoch_group_count = {}      # group -> count

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")

        for batch in progress_bar:
            optimizer.zero_grad()

            input_values = batch["input_values"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            groups = batch["groups"]

            outputs = model(input_values, attention_mask=attention_mask)
            logits = outputs.logits

            log_probs = nn.functional.log_softmax(logits, dim=-1).transpose(0, 1)

            downsampled_lengths = model._get_feat_extract_output_lengths(input_lengths)

            labels_for_ctc = labels.clone()
            labels_for_ctc[labels_for_ctc == -100] = pad_token_id

            item_losses = ctc_loss_fn(
                log_probs,
                labels_for_ctc,
                downsampled_lengths,
                target_lengths
            )

            fairness_penalty = fairness_loss_fn(item_losses, groups)
            mean_task_loss = item_losses.mean()

            total_loss = mean_task_loss + fairness_penalty
            total_loss.backward()
            optimizer.step()

            epoch_task_loss += mean_task_loss.item()
            epoch_fairness_loss += fairness_penalty.item()

            # Accumulate per-group losses (detached, CPU)
            for loss_val, group in zip(item_losses.detach().cpu().tolist(), groups):
                epoch_group_loss_sum[group] = epoch_group_loss_sum.get(group, 0.0) + loss_val
                epoch_group_count[group] = epoch_group_count.get(group, 0) + 1

            progress_bar.set_postfix({
                "Task Loss": f"{mean_task_loss.item():.3f}",
                "Fair": f"{fairness_penalty.item():.4f}"
            })

        # --- End of epoch: record metrics ---
        avg_task = epoch_task_loss / len(dataloader)
        avg_fair = epoch_fairness_loss / len(dataloader)
        history["task_loss"].append(avg_task)
        history["fairness_loss"].append(avg_fair)

        print(f"\n--- Epoch {epoch+1} ---")
        print(f"Avg Task Loss: {avg_task:.4f}")
        print(f"Avg Fairness: {avg_fair:.4f}")
        print("Per-Group Avg Loss:")
        for group in sorted(epoch_group_loss_sum.keys()):
            avg_group = epoch_group_loss_sum[group] / epoch_group_count[group]
            history["group_losses"].setdefault(group, []).append(avg_group)
            print(f"  {group}: {avg_group:.4f}")
        print()

    # --- Save model and processor ---
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    print(f"Model and processor saved to: {save_dir}/")

    # --- Plot after all epochs ---
    plot_training_metrics(history, save_path=plot_path)

# ==========================================
# Run
# ==========================================
if __name__ == "__main__":
    train_with_fairness(
        csv_metadata_path="cache/audit_subset/metadata.csv",
        plot_path="fairness_training_plots.png",
        save_dir="checkpoints/fair_wav2vec2"
    )