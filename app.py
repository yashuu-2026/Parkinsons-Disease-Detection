import json
import os
from pathlib import Path
import tempfile

from flask import Flask, jsonify, render_template, request
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

from feature_extraction import parse_recording_metadata
from predict_audio import predict_audio_file

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MDVR_DIR = BASE_DIR / "dataset" / "mdvr_kcl"
TRAIN_TXT = BASE_DIR / "dataset" / "dataset" / "train_data.txt"
METRICS_JSON = BASE_DIR / "models" / "transformer_metrics.json"

# Load trained SVM model
svm_model = joblib.load(BASE_DIR / "models" / "best_model.joblib")


def list_sample_wavs():
    """List available .wav recordings under dataset/mdvr_kcl with metadata."""
    samples = []
    if not MDVR_DIR.exists():
        return samples

    for wav_path in sorted(MDVR_DIR.rglob("*.wav")):
        pid, label, task = parse_recording_metadata(wav_path)
        rel_path = wav_path.relative_to(BASE_DIR).as_posix()
        samples.append(
            {
                "path": rel_path,
                "name": wav_path.name,
                "participant": pid,
                "label": "Parkinson's Disease" if label == 1 else "Healthy",
                "label_int": label,
                "task": task,
            }
        )
    return samples


def load_sample_tabular_rows():
    """Load one Healthy and one Parkinson's 26-feature sample row from train_data.txt."""
    if not TRAIN_TXT.exists():
        return {"healthy": [], "parkinsons": []}

    df = pd.read_csv(TRAIN_TXT, header=None)
    hc_row = df[df[28] == 0].iloc[0, 1:27].round(6).tolist()
    pd_row = df[df[28] == 1].iloc[0, 1:27].round(6).tolist()
    return {"healthy": hc_row, "parkinsons": pd_row}


def load_transformer_metrics():
    if not METRICS_JSON.exists():
        return {}
    with open(METRICS_JSON, "r") as f:
        return json.load(f)


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    audio_result = None

    if request.method == "POST":
        if "audio_file" in request.files and request.files["audio_file"].filename:
            uploaded = request.files["audio_file"]
            suffix = os.path.splitext(uploaded.filename)[1] or ".wav"
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    uploaded.save(tmp.name)
                    tmp_path = tmp.name
                audio_result = predict_audio_file(tmp_path)
            except Exception as exc:
                result = f"Audio analysis failed: {exc}"
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            try:
                features = [float(request.form[f"feature{i+1}"]) for i in range(26)]
                prediction = int(svm_model.predict([features])[0])
                result = "Parkinson's Disease" if prediction == 1 else "Healthy"
            except (KeyError, ValueError):
                result = "Please enter valid numerical values."

    return render_template(
        "index.html",
        result=result,
        audio_result=audio_result,
        sample_wavs=list_sample_wavs(),
        sample_rows=load_sample_tabular_rows(),
        transformer_metrics=load_transformer_metrics(),
    )


@app.route("/api/predict-audio", methods=["POST"])
def api_predict_audio():
    threshold = float(request.form.get("threshold", 0.5))

    if "audio_file" in request.files and request.files["audio_file"].filename:
        uploaded = request.files["audio_file"]
        suffix = os.path.splitext(uploaded.filename)[1] or ".wav"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                uploaded.save(tmp.name)
                tmp_path = tmp.name
            res = predict_audio_file(tmp_path, threshold=threshold)
            res["source_name"] = uploaded.filename
            return jsonify({"ok": True, "result": res})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    sample_rel = request.form.get("sample_path", "").strip()
    if sample_rel:
        target = (BASE_DIR / sample_rel).resolve()
        if not target.is_file() or MDVR_DIR.resolve() not in target.parents:
            return jsonify({"ok": False, "error": "Invalid sample path."}), 400
        try:
            res = predict_audio_file(str(target), threshold=threshold)
            _, true_label, task = parse_recording_metadata(target)
            res["source_name"] = target.name
            res["true_label"] = "Parkinson's Disease" if true_label == 1 else "Healthy"
            res["task"] = task
            return jsonify({"ok": True, "result": res})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    return jsonify({"ok": False, "error": "No audio file or sample selected."}), 400


@app.route("/api/predict-features", methods=["POST"])
def api_predict_features():
    payload = request.get_json(silent=True) or {}
    raw_features = payload.get("features")
    if not raw_features or len(raw_features) != 26:
        return jsonify({"ok": False, "error": "Expected 26 numerical features."}), 400

    try:
        features = [float(v) for v in raw_features]
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "All 26 features must be numeric."}), 400

    pred = int(svm_model.predict([features])[0])
    label = "Parkinson's Disease" if pred == 1 else "Healthy"
    resp = {"prediction": label, "class_id": pred}
    if hasattr(svm_model, "predict_proba"):
        probs = svm_model.predict_proba([features])[0]
        resp["parkinsons_probability"] = round(float(probs[1]), 4)
        resp["healthy_probability"] = round(float(probs[0]), 4)
    return jsonify({"ok": True, "result": resp})


@app.route("/api/evaluate-svm", methods=["POST"])
def api_evaluate_svm():
    if not TRAIN_TXT.exists():
        return jsonify({"ok": False, "error": "train_data.txt not found."}), 404

    df = pd.read_csv(TRAIN_TXT, header=None)
    X = df.iloc[:, 1:27]
    y = df.iloc[:, 28]
    groups = df.iloc[:, 0]

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        svm_model,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
        n_jobs=-1,
    )
    return jsonify(
        {
            "ok": True,
            "participants": int(groups.nunique()),
            "records": int(len(df)),
            "metrics": {
                "accuracy": round(float(np.mean(scores["test_accuracy"])), 4),
                "precision": round(float(np.mean(scores["test_precision"])), 4),
                "recall": round(float(np.mean(scores["test_recall"])), 4),
                "f1": round(float(np.mean(scores["test_f1"])), 4),
                "roc_auc": round(float(np.mean(scores["test_roc_auc"])), 4),
            },
        }
    )


@app.route("/api/evaluate-audio", methods=["POST"])
def api_evaluate_audio():
    payload = request.get_json(silent=True) or {}
    threshold = float(payload.get("threshold", 0.5))

    samples = list_sample_wavs()
    hc = [s for s in samples if s["label_int"] == 0][:3]
    pd_s = [s for s in samples if s["label_int"] == 1][:3]
    chosen = hc + pd_s
    if not chosen:
        return jsonify({"ok": False, "error": "No MDVR-KCL .wav files found."}), 404

    rows = []
    correct = 0
    for s in chosen:
        res = predict_audio_file(str(BASE_DIR / s["path"]), threshold=threshold)
        is_correct = res["prediction"] == s["label"]
        if is_correct:
            correct += 1
        rows.append(
            {
                "name": s["name"],
                "participant": s["participant"],
                "task": s["task"],
                "true_label": s["label"],
                "predicted": res["prediction"],
                "parkinsons_probability": res["parkinsons_probability"],
                "windows": res["windows_analyzed"],
                "correct": is_correct,
            }
        )

    return jsonify(
        {
            "ok": True,
            "threshold": threshold,
            "total": len(rows),
            "correct": correct,
            "accuracy": round(correct / len(rows), 4),
            "rows": rows,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
