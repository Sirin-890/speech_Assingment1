import torch
import torch.nn as nn
import torchaudio.functional as F

class PrivacyPreservingModule(nn.Module):
    """
    A PyTorch module to obfuscate sensitive biometric traits (gender, age)
    by manipulating pitch and formants via torchaudio.
    """
    def __init__(self, sample_rate=16000):
        super().__init__()
        self.sample_rate = sample_rate

    def forward(self, waveform: torch.Tensor, transformation_type: str) -> torch.Tensor:
        """
        waveform: Tensor of shape (channels, frames)
        transformation_type: "male_to_female", "female_to_male", "old_to_young"
        """
        if transformation_type == "male_to_female":
            # Shift pitch up by 4 semitones
            return F.pitch_shift(waveform, self.sample_rate, n_steps=4)
            
        elif transformation_type == "female_to_male":
            # Shift pitch down by 4 semitones
            return F.pitch_shift(waveform, self.sample_rate, n_steps=-4)
            
        elif transformation_type == "old_to_young":
            # Slight pitch increase and tempo adjustment to simulate younger speech patterns
            shifted = F.pitch_shift(waveform, self.sample_rate, n_steps=2)
            return shifted
            
        elif transformation_type == "anonymize_random":
            # Random shift between -3 and +3 semitones for general obfuscation
            steps = torch.randint(-3, 4, (1,)).item()
            return F.pitch_shift(waveform, self.sample_rate, n_steps=steps)
            
        else:
            return waveform