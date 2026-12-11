
import librosa
import numpy as np

def extract_speech_features(audio_path):

    # Load audio recording
    audio, sr = librosa.load(audio_path, sr=16000)

    # Extract 13 MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )

    # Extract pitch using PYIN
    pitch, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=65,
        fmax=500,
        sr=sr
    )

    # Match pitch length with MFCC frames
    pitch = np.nan_to_num(pitch, nan=0.0)

    # Combine MFCC and pitch features
    features = np.vstack([mfcc, pitch])

    # Convert to time-step format
    features = features.T

    print("Audio loaded successfully!")
    print("Sample rate:", sr)
    print("Feature shape:", features.shape)
    print("MFCC features: 13")
    print("Pitch features: 1")

    return features
