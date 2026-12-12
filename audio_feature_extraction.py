import librosa
import numpy as np


DEFAULT_SR = 16000
DEFAULT_HOP_LENGTH = 256
DEFAULT_N_FFT = 512


def _match_length(arr, target_len):
    """Pad or truncate a 1D array to match target_len frames."""
    if len(arr) == target_len:
        return arr
    if len(arr) > target_len:
        return arr[:target_len]
    return np.pad(arr, (0, target_len - len(arr)), mode="edge")


def extract_speech_features(
    audio_path,
    sr=DEFAULT_SR,
    hop_length=DEFAULT_HOP_LENGTH,
    n_fft=DEFAULT_N_FFT,
    remove_silence=True,
    verbose=False,
):
    """Extract frame-level MFCC, delta MFCC, pitch, voicing, energy, and ZCR features."""
    audio, sr = librosa.load(audio_path, sr=sr, mono=True)
    if audio.size == 0:
        raise ValueError(f"Empty audio file: {audio_path}")

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    if remove_silence:
        intervals = librosa.effects.split(audio, top_db=25)
        if len(intervals) > 0:
            audio = np.concatenate([audio[start:end] for start, end in intervals])

    if len(audio) < n_fft:
        audio = np.pad(audio, (0, n_fft - len(audio)))

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    delta_mfcc = librosa.feature.delta(mfcc)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)

    pitch, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=65,
        fmax=500,
        sr=sr,
        frame_length=max(n_fft, 1024),
        hop_length=hop_length,
    )

    n_frames = mfcc.shape[1]
    pitch = _match_length(np.nan_to_num(pitch, nan=0.0), n_frames)
    voiced = _match_length(voiced_flag.astype(np.float32), n_frames)
    voiced_probs = _match_length(np.nan_to_num(voiced_probs, nan=0.0), n_frames)

    rms = librosa.feature.rms(y=audio, frame_length=n_fft, hop_length=hop_length)[0]
    padded_audio = np.pad(audio, n_fft // 2, mode="edge")
    frames = librosa.util.frame(padded_audio, frame_length=n_fft, hop_length=hop_length)
    zcr = np.mean(np.abs(np.diff(frames >= 0, axis=0)), axis=0).astype(np.float32)
    rms = _match_length(rms, n_frames)
    zcr = _match_length(zcr, n_frames)

    # Shape: (n_frames, 44) -> 13 MFCC + 13 dMFCC + 13 ddMFCC + pitch + voiced + voiced_prob + rms + zcr
    features = np.vstack(
        [mfcc, delta_mfcc, delta2_mfcc, pitch, voiced, voiced_probs, rms, zcr]
    ).T.astype(np.float32)

    if verbose:
        print("Audio loaded successfully!")
        print("Sample rate:", sr)
        print("Feature shape:", features.shape)

    return features


def chunk_features(features, window_frames=150, stride_frames=75, min_valid_frames=30):
    """Split frame-level features into fixed-length windows and boolean padding masks.

    Mask convention matches PyTorch `src_key_padding_mask` (True = padded/ignored).
    """
    n_frames, n_dims = features.shape
    windows = []
    masks = []

    if n_frames <= window_frames:
        pad_len = window_frames - n_frames
        padded = np.pad(features, ((0, pad_len), (0, 0)), mode="constant")
        mask = np.zeros(window_frames, dtype=bool)
        if pad_len > 0:
            mask[n_frames:] = True
        windows.append(padded)
        masks.append(mask)
    else:
        for start in range(0, n_frames, stride_frames):
            chunk = features[start : start + window_frames]
            if len(chunk) < min_valid_frames:
                break
            pad_len = window_frames - len(chunk)
            mask = np.zeros(window_frames, dtype=bool)
            if pad_len > 0:
                mask[len(chunk) :] = True
                chunk = np.pad(chunk, ((0, pad_len), (0, 0)), mode="constant")
            windows.append(chunk)
            masks.append(mask)
            if start + window_frames >= n_frames:
                break

    return np.asarray(windows, dtype=np.float32), np.asarray(masks, dtype=bool)
