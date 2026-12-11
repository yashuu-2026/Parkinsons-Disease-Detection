
import librosa
import numpy as np

# Load an audio recording
audio_file = "sample.wav"

audio, sr = librosa.load(audio_file, sr=16000)

# Extract MFCC features
mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sr,
    n_mfcc=13
)

# Extract pitch using PYIN
f0, voiced_flag, voiced_probs = librosa.pyin(
    audio,
    fmin=75,
    fmax=500,
    sr=sr
)

# Calculate average pitch
average_pitch = np.nanmean(f0)

print("Audio loaded successfully")
print("Sampling rate:", sr)
print("MFCC shape:", mfcc.shape)
print("Average pitch:", average_pitch)
