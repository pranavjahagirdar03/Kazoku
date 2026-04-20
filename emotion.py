import librosa
import numpy as np
import joblib
import os

BASE_DIR = os.path.dirname(__file__)
model = joblib.load(os.path.join(BASE_DIR, "emotion_model.pkl"))

def extract_voice_features(audio_path):
    y, sr = librosa.load(audio_path)
    y, _ = librosa.effects.trim(y)

    # ENERGY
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
    tempo = max(60, min(tempo, 180))

    # WPM
    wpm = tempo * 1.1

    return energy, pitch, pitch_std, tempo, wpm


def detect_emotion(audio_path):

    if not audio_path.endswith(".wav"):
        print("Please use WAV file only")
        return

    energy, pitch, pitch_std, tempo, wpm = extract_voice_features(audio_path)

    features = [[energy, pitch, pitch_std, tempo, wpm]]

    emotion = model.predict(features)[0]

    print("\nDetected Emotion:", emotion.upper())

    print("\n--- Voice Features ---")
    print("Energy:", round(energy, 4))
    print("Pitch:", round(pitch, 2))
    print("Pitch Variation:", round(pitch_std, 2))
    print("Tempo:", round(tempo, 2))
    print("WPM:", round(wpm, 2))