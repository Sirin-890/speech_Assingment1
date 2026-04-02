import os
import torch
import torchaudio
from privacymodule import PrivacyPreservingModule

def run_demo():
    # Setup directories
    os.makedirs("examples", exist_ok=True)
    
    # Initialize module
    target_sr = 16000
    privacy_module = PrivacyPreservingModule(sample_rate=target_sr)
    
    # We need a sample audio file to test. 
    # For demonstration, let's create a dummy tone, but in practice, 
    # you would load a file from your materialized dataset.
    print("Generating demo audio pairs...")
    
    # Try loading a file from the cache if it exists, otherwise generate noise
    cache_audio_dir = "cache/audit_subset/audio"
    sample_files = [f for f in os.listdir(cache_audio_dir) if f.endswith('.wav')] if os.path.exists(cache_audio_dir) else []
    
    if sample_files:
        sample_path = os.path.join(cache_audio_dir, sample_files[0])
        waveform, sr = torchaudio.load(sample_path)
        if sr != target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    else:
        print("No audio found in cache. Generating a synthetic sine wave for demo.")
        waveform = torch.sin(2 * torch.pi * 440 * torch.arange(0, target_sr * 2) / target_sr).unsqueeze(0)

    # Save original
    torchaudio.save("examples/01_original_male.wav", waveform, target_sr)
    
    # Apply Transformation (Male to Female)
    anonymized_f = privacy_module(waveform, transformation_type="male_to_female")
    torchaudio.save("examples/01_obfuscated_female.wav", anonymized_f, target_sr)

    # Apply Transformation (Female to Male)
    anonymized_m = privacy_module(waveform, transformation_type="female_to_male")
    torchaudio.save("examples/02_obfuscated_male.wav", anonymized_m, target_sr)

    print("Demo complete. Check the 'examples/' directory for audio pairs.")

if __name__ == "__main__":
    run_demo()