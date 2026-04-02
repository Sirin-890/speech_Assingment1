# Q2: Speaker Verification Experiments — Reproducibility Guide



---

## Improvment

Instead of directly replicating the baseline method, this work proposes an alternative multi-objective learning approach for speaker verification. By combining multiple loss functions and explicitly controlling feature separation, the model aims to achieve improved robustness and better generalization compared to the baseline.



## Overview

This document explains how to reproduce the experiments for the speaker verification systems implemented in this project.

Two model variants are supported:
- **Baseline Speaker System**
- **Disentangled Speaker System** (separates speaker and environment features)

The full pipeline includes:
 
->  Model training  
->  Eval (EER, MINDCF)



Final res
eer=4.2040
mindcf=0.002533
---

## Environment Setup

### 1. Create Virtual Environment

```bash
python3.10 -m venv venv
source venv/bin/activate

pip install -r requirements.txt 


Download LibriSpeech 
Create a manifest file containing:
utterance_id
speaker_id
audio_path
Update dataset paths in the config file



python train.py \
    --config configs/train.yaml \
    --output-dir outputs/run1




  python eval.py \
    --config configs/train.yaml \
    --checkpoint outputs/run1/best.pt \
    --output-dir outputs/eval1