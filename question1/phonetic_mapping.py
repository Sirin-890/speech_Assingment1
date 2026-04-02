"""
phonetic_mapping.py
Wav2Vec2 forced alignment + RMSE vs manual cepstrum boundaries.
Uses soundfile/librosa for audio loading (avoids torchcodec issues).
Outputs: phonetic_mapping_results.json  +  rmse_row.csv
"""
import numpy as np
import torch
import os, sys, json

sys.path.insert(0, os.path.dirname(__file__))
from audio_utils import load_audio
from voiced_unvoiced import detect_boundaries

TARGET_SR = 16000
MODEL_ID  = "facebook/wav2vec2-base-960h"


# ── load audio as torch tensor at 16kHz ──────────────────────────────────────
def load_as_tensor(path):
    sr, data = load_audio(path)
    data = data.astype(np.float32)
    wav  = torch.from_numpy(data).unsqueeze(0)          # [1, T]
    if sr != TARGET_SR:
        import torchaudio.functional as F_audio
        wav = F_audio.resample(wav, sr, TARGET_SR)
    return wav.squeeze(0)                                # [T]


# ── model ─────────────────────────────────────────────────────────────────────
def load_model():
    from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
    model     = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model


# ── transcription ─────────────────────────────────────────────────────────────
def transcribe(wav_tensor, processor, model):
    inputs = processor(wav_tensor.numpy(), sampling_rate=TARGET_SR,
                       return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    ids        = torch.argmax(logits, dim=-1)
    transcript = processor.decode(ids[0])
    spf        = 320 / TARGET_SR                        # seconds per CTC frame
    return transcript, logits, spf


# ── forced alignment ──────────────────────────────────────────────────────────
def _build_trellis(emission, tokens):
    T, _ = emission.shape; N = len(tokens)
    trellis = np.full((T+1, N+1), -np.inf)
    trellis[0, 0] = 0
    for t in range(T):
        trellis[t+1, 1:] = np.maximum(
            trellis[t, 1:] + emission[t, tokens],
            trellis[t, :-1] + emission[t, tokens])
    return trellis

def _backtrack(trellis, tokens):
    j = len(tokens); path = []
    for t in range(len(trellis)-1, 0, -1):
        if trellis[t, j] > trellis[t-1, j]: path.append((t-1, j-1))
        else: j = max(j-1, 1); path.append((t-1, j-1))
    return path[::-1]

def _merge_path(path, labels, sr, frame_size=320):
    segs, prev, start = [], None, 0
    for t, j in path:
        lbl = labels[j] if j < len(labels) else "|"
        if lbl != prev:
            if prev is not None:
                segs.append({"phone": prev,
                             "start_sec": start*frame_size/sr,
                             "end_sec":   t    *frame_size/sr})
            prev, start = lbl, t
    return segs

def _greedy_fallback(transcript, logits, spf):
    chars = [c for c in transcript if c != " "]
    T     = logits.shape[1]
    dur   = (T * spf) / max(len(chars), 1)
    return [{"phone": c, "start_sec": i*dur, "end_sec": (i+1)*dur}
            for i, c in enumerate(chars)]

def forced_align(path, wav_tensor, transcript, processor, model):
    # try torchaudio pipeline first
    try:
        import torchaudio
        from torchaudio.pipelines import WAV2VEC2_ASR_BASE_960H
        bundle    = WAV2VEC2_ASR_BASE_960H
        fa_model  = bundle.get_model()
        fa_labels = bundle.get_labels()

        wav_16k = wav_tensor.unsqueeze(0)
        with torch.inference_mode():
            emission, _ = fa_model(wav_16k)

        tokens = [fa_labels.index(c.upper())
                  for c in transcript if c.upper() in fa_labels]
        if not tokens:
            raise ValueError("empty token list")

        trellis = _build_trellis(emission[0].numpy(), tokens)
        bpath   = _backtrack(trellis, tokens)
        return  _merge_path(bpath, fa_labels, bundle.sample_rate)

    except Exception as e:
        print(f"  [phonetic] torchaudio pipeline failed ({type(e).__name__}: {e})")
        print(f"  [phonetic] using greedy fallback …")
        # re-run transcription to get logits for fallback
        _, logits, spf = transcribe(wav_tensor, processor, model)
        return _greedy_fallback(transcript, logits, spf)


# ── RMSE ──────────────────────────────────────────────────────────────────────
def compute_rmse(manual_segs, model_segs):
    ms = np.array([s[0]           for s in manual_segs])
    ws = np.array([s["start_sec"] for s in model_segs])
    n  = min(len(ms), len(ws))
    if n == 0: return float("nan")
    return float(np.sqrt(np.mean((ms[:n] - ws[:n])**2)))


# ── entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    audio_file = sys.argv[1] if len(sys.argv) > 1 else "data/sample.wav"
    if not os.path.exists(audio_file):
        print(f"[phonetic] File not found: {audio_file}"); sys.exit(1)

    audio_name = os.path.splitext(os.path.basename(audio_file))[0]

    print("[phonetic] Loading model …")
    processor, model = load_model()

    print("[phonetic] Loading audio …")
    wav_tensor = load_as_tensor(audio_file)

    print("[phonetic] Transcribing …")
    transcript, logits, spf = transcribe(wav_tensor, processor, model)
    print(f"  Transcript: {transcript}")

    print("[phonetic] Forced alignment …")
    model_segs = forced_align(audio_file, wav_tensor, transcript, processor, model)

    print("[phonetic] Manual boundary detection …")
    manual_segs = detect_boundaries(audio_file)["segments"]

    rmse = compute_rmse(manual_segs, model_segs)
    print(f"  RMSE: {rmse:.4f} s")

    # ── save JSON ──────────────────────────────────────────────────────────
    result = {"audio_name": audio_name, "transcript": transcript,
              "num_manual_segs": len(manual_segs),
              "num_model_segs":  len(model_segs),
              "rmse_seconds":    rmse,
              "manual_segments": [(s[0], s[1], s[2]) for s in manual_segs],
              "model_segments":  model_segs}
    with open("phonetic_mapping_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print("[phonetic] Saved → phonetic_mapping_results.json")

    # ── save rmse_row.csv for run_q1.py ───────────────────────────────────
    safe_tx = transcript.replace('"', "'")
    with open("rmse_row.csv", "w") as f:
        f.write("audio_name,transcript,num_manual_segs,num_model_segs,rmse_seconds\n")
        f.write(f'{audio_name},"{safe_tx}",{len(manual_segs)},{len(model_segs)},{rmse:.6f}\n')
    print("[phonetic] Saved → rmse_row.csv")

    print("\nFirst 10 model phone segments:")
    for seg in model_segs[:10]:
        print(f"  [{seg['phone']}]  {seg['start_sec']:.3f}s – {seg['end_sec']:.3f}s")
