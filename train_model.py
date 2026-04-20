import os
import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

X = []
y = []

DATASET_PATH = "Tensor/dataset"


def extract_features(file):
    y, sr = librosa.load(file)

    y, _ = librosa.effects.trim(y)

    # ENERGY (normalized)
    rms = librosa.feature.rms(y=y)[0]
    energy = float(np.mean(rms))
    energy = energy / (np.max(rms) + 1e-6)

    # PITCH + VARIATION
    pitch_vals = librosa.yin(y, fmin=80, fmax=300)

    pitch = float(np.nanmean(pitch_vals))
    pitch_std = float(np.nanstd(pitch_vals))

    if np.isnan(pitch):
        pitch = 0
    if np.isnan(pitch_std):
        pitch_std = 0

    # TEMPO
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(tempo.item() if hasattr(tempo, "item") else tempo)
    tempo = max(60, min(tempo, 180))  # clamp

    # WPM
    wpm = tempo * 1.1

    return [energy, pitch, pitch_std, tempo, wpm]


for file in os.listdir(DATASET_PATH):

    if not file.endswith(".wav"):
        continue

    parts = file.split("-")
    if len(parts) < 3:
        continue

    file_path = os.path.join(DATASET_PATH, file)

    features = extract_features(file_path)

    emotion_code = parts[2]

    mapping = {
        "01": "neutral",
        "02": "calm",
        "03": "happy",
        "04": "sad",
        "05": "angry"
    }

    if emotion_code in mapping:
        X.append(features)
        y.append(mapping[emotion_code])


model = RandomForestClassifier(class_weight="balanced", n_estimators=200)
model.fit(X, y)

joblib.dump(model, "emotion_model.pkl")

print("Model trained successfully!")