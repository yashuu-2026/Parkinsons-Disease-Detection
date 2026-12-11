import sys
import joblib
import librosa
import numpy as np
import torch

from audio_feature_extraction import (
    DEFAULT_HOP_LENGTH,
    DEFAULT_SR,
    chunk_features,
    extract_speech_features,
)
from transformer_model import ParkinsonTransformer


def load_transformer_artifacts(
    model_path="models/transformer_model.pth",
    scaler_path="models/transformer_scaler.joblib",
    device="cpu",
):
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint["model_config"]
    window_frames = checkpoint.get("window_frames", 150)

    model = ParkinsonTransformer(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scaler = joblib.load(scaler_path)
    return model, scaler, window_frames


@torch.no_grad()
def predict_audio_file(
    audio_path,
    model_path="models/transformer_model.pth",
    scaler_path="models/transformer_scaler.joblib",
    device="cpu",
    threshold=0.5,
):
    model, scaler, window_frames = load_transformer_artifacts(
        model_path=model_path, scaler_path=scaler_path, device=device
    )

    raw_duration = float(librosa.get_duration(path=audio_path))
    features = extract_speech_features(audio_path)
    active_duration = float(len(features) * DEFAULT_HOP_LENGTH / DEFAULT_SR)

    # Feature indices: 0-38 MFCCs/deltas, 39 pitch, 40 voiced_flag, 41 voiced_probs, 42 rms, 43 zcr
    voiced_mask = features[:, 40] > 0.5
    mean_pitch_hz = float(np.mean(features[voiced_mask, 39])) if np.any(voiced_mask) else 0.0
    voiced_pct = float(np.mean(voiced_mask) * 100.0)
    mean_rms = float(np.mean(features[:, 42]))

    windows, masks = chunk_features(
        features,
        window_frames=window_frames,
        stride_frames=max(window_frames // 2, 1),
    )

    n_win, seq_len, n_dim = windows.shape
    scaled = scaler.transform(windows.reshape(-1, n_dim)).reshape(n_win, seq_len, n_dim)
    scaled[masks] = 0.0

    x_tensor = torch.tensor(scaled, dtype=torch.float32, device=device)
    mask_tensor = torch.tensor(masks, dtype=torch.bool, device=device)

    logits = model(x_tensor, padding_mask=mask_tensor)
    probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

    mean_prob = float(np.mean(probs))
    label = "Parkinson's Disease" if mean_prob >= threshold else "Healthy"
    return {
        "prediction": label,
        "parkinsons_probability": round(mean_prob, 4),
        "healthy_probability": round(1.0 - mean_prob, 4),
        "windows_analyzed": int(n_win),
        "window_probabilities": [round(float(p), 4) for p in probs],
        "raw_duration_sec": round(raw_duration, 2),
        "active_speech_sec": round(active_duration, 2),
        "mean_pitch_hz": round(mean_pitch_hz, 1),
        "voiced_pct": round(voiced_pct, 1),
        "mean_rms": round(mean_rms, 4),
        "feature_frames": int(len(features)),
        "feature_dim": int(n_dim),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_audio.py <path_to_wav>")
        sys.exit(1)

    result = predict_audio_file(sys.argv[1])
    print("AUDIO PREDICTION RESULT")
    for key, value in result.items():
        if key != "window_probabilities":
            print(f"  {key}: {value}")
