from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import numpy as np

from audio_feature_extraction import chunk_features, extract_speech_features

DATASET_ROOT = Path("dataset/mdvr_kcl")
OUTPUT_DIR = Path("data_processed")
WINDOW_FRAMES = 150
STRIDE_FRAMES = 75
FILENAME_PATTERN = re.compile(r"^(ID\d+)_?(hc|pd)_", re.IGNORECASE)


def parse_recording_metadata(wav_path):
    """Extract participant ID, binary label (0=HC, 1=PD), and speech task from path."""
    match = FILENAME_PATTERN.match(wav_path.name)
    if match:
        participant_id = match.group(1).upper()
        label = 1 if match.group(2).lower() == "pd" else 0
    else:
        parent_label = wav_path.parent.name.lower()
        if parent_label not in {"hc", "pd"}:
            raise ValueError(f"Cannot infer label from path: {wav_path}")
        participant_id = wav_path.stem.split("_")[0].upper()
        label = 1 if parent_label == "pd" else 0

    task = wav_path.parent.parent.name
    return participant_id, label, task


def _process_single_file(args):
    wav_path_str, window_frames, stride_frames = args
    wav_path = Path(wav_path_str)
    participant_id, label, task = parse_recording_metadata(wav_path)
    features = extract_speech_features(str(wav_path))
    windows, masks = chunk_features(
        features, window_frames=window_frames, stride_frames=stride_frames
    )
    n_win = len(windows)
    return (
        windows,
        masks,
        np.full(n_win, label, dtype=np.int64),
        np.full(n_win, participant_id),
        np.full(n_win, task),
        str(wav_path),
        n_win,
    )


def build_dataset(
    dataset_root=DATASET_ROOT,
    output_dir=OUTPUT_DIR,
    window_frames=WINDOW_FRAMES,
    stride_frames=STRIDE_FRAMES,
    max_workers=None,
):
    """Extract windowed speech features across all .wav files and save numpy arrays."""
    wav_files = sorted(Path(dataset_root).rglob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under {dataset_root}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(str(p), window_frames, stride_frames) for p in wav_files]
    workers = max_workers or min(os.cpu_count() or 4, 4)

    all_X, all_masks, all_y, all_groups, all_tasks = [], [], [], [], []

    print(f"Found {len(wav_files)} audio files. Extracting features using {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_process_single_file, t) for t in tasks]
        for idx, future in enumerate(as_completed(futures), start=1):
            windows, masks, labels, groups, task_names, path_str, n_win = future.result()
            all_X.append(windows)
            all_masks.append(masks)
            all_y.append(labels)
            all_groups.append(groups)
            all_tasks.append(task_names)
            if idx % 10 == 0 or idx == len(wav_files):
                print(f"Processed {idx}/{len(wav_files)} files (last: {Path(path_str).name}, {n_win} windows)")

    X = np.concatenate(all_X, axis=0)
    masks = np.concatenate(all_masks, axis=0)
    y = np.concatenate(all_y, axis=0)
    groups = np.concatenate(all_groups, axis=0)
    task_arr = np.concatenate(all_tasks, axis=0)

    np.save(output_dir / "X.npy", X)
    np.save(output_dir / "masks.npy", masks)
    np.save(output_dir / "y.npy", y)
    np.save(output_dir / "groups.npy", groups)
    np.save(output_dir / "tasks.npy", task_arr)

    metadata = {
        "n_files": len(wav_files),
        "n_windows": int(len(X)),
        "window_frames": int(window_frames),
        "stride_frames": int(stride_frames),
        "feature_dim": int(X.shape[-1]),
        "n_participants": int(len(np.unique(groups))),
        "n_hc_windows": int((y == 0).sum()),
        "n_pd_windows": int((y == 1).sum()),
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nFeature extraction complete!")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    build_dataset()
