import streamlit as st
import librosa
import numpy as np
import joblib
import tempfile
import matplotlib.pyplot as plt
import sounddevice as sd
from scipy.io.wavfile import write
import speech_recognition as sr
# LOAD MODEL
import os
def speech_to_text(audio_path):
    recognizer = sr.Recognizer()

    try:
        with sr.AudioFile(audio_path) as source:
            audio = recognizer.record(source)

        text = recognizer.recognize_google(audio)
    except:
        text = "Could not understand audio"

    return text
BASE_DIR = os.path.dirname(__file__)
model_path = os.path.join(BASE_DIR, "emotion_model.pkl")

model = joblib.load(model_path)

# ---------------- FEATURE EXTRACTION ---------------- #

def extract_features(audio_path):
    y, sr = librosa.load(audio_path)

    y, _ = librosa.effects.trim(y)

    rms = librosa.feature.rms(y=y)[0]
    energy = float(np.mean(rms))
    energy = energy / (np.max(rms) + 1e-6)

    pitch_vals = librosa.yin(y, fmin=80, fmax=300)

    pitch = float(np.nanmean(pitch_vals))
    pitch_std = float(np.nanstd(pitch_vals))

    if np.isnan(pitch):
        pitch = 0
    if np.isnan(pitch_std):
        pitch_std = 0

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(tempo.item() if hasattr(tempo, "item") else tempo)
    tempo = max(60, min(tempo, 180))

    wpm = tempo * 1.1

    return energy, pitch, pitch_std, tempo, wpm, y


def predict_emotion(audio_path):
    energy, pitch, pitch_std, tempo, wpm, y = extract_features(audio_path)

    features = [[energy, pitch, pitch_std, tempo, wpm]]

    emotion = model.predict(features)[0]
    probs = model.predict_proba(features)[0]

    confidence = np.max(probs) * 100

    return emotion, confidence, energy, tempo, pitch, wpm, y


# ---------------- AUDIO RECORD ---------------- #

def record_audio(duration=5, fs=22050):
    st.info("Recording... Speak now!")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    write(temp_file.name, fs, audio)

    return temp_file.name


# ---------------- UI ---------------- #

st.set_page_config(page_title="Emotion Detector", layout="centered")

st.title("🎤 Real-Time Speech Emotion Detection")
st.write("Upload or record audio to detect emotion")

mode = st.radio("Choose Input Method", ["Upload Audio", "Record Audio"])

audio_path = None

# ---------------- UPLOAD ---------------- #

if mode == "Upload Audio":
    uploaded_file = st.file_uploader("Upload WAV File", type=["wav"])

    if uploaded_file is not None:
        st.audio(uploaded_file)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(uploaded_file.read())
            audio_path = tmp.name

# ---------------- RECORD ---------------- #

if mode == "Record Audio":
    if st.button("🎤 Record 5 seconds"):
        audio_path = record_audio()
        st.success("Recording complete!")
        st.audio(audio_path)


# ---------------- ANALYSIS ---------------- #

if audio_path and st.button("🔍 Analyze Emotion"):

    emotion, confidence, energy, tempo, pitch, wpm, y = predict_emotion(audio_path)
    text = speech_to_text(audio_path)

    # 🎨 COLOR
    color_map = {
        "happy": "green",
        "sad": "blue",
        "angry": "red",
        "neutral": "gray",
        "calm": "purple"
    }

    st.markdown(
        f"<h1 style='text-align:center; color:{color_map.get(emotion,'black')};'>"
        f"{emotion.upper()}</h1>",
        unsafe_allow_html=True
    )

    st.markdown(f"### 🎯 Confidence: {confidence:.2f}%")

    st.markdown("---")
    # 📝 SPEECH TO TEXT (ADD THIS)
    st.subheader("📝 Transcribed Text")
    st.write(text)

    st.markdown("---")

    # 📊 FEATURES
    st.subheader("📊 Voice Features")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Energy", round(energy, 4))
        st.metric("Tempo", round(tempo, 2))

    with col2:
        st.metric("Pitch (Hz)", round(pitch, 2))
        st.metric("WPM", round(wpm, 2))

    st.markdown("---")

    # 📈 GRAPH
    st.subheader("📈 Audio Waveform")

    fig, ax = plt.subplots()
    ax.plot(y)
    ax.set_title("Waveform")
    ax.set_xlabel("Time")
    ax.set_ylabel("Amplitude")

    st.pyplot(fig)

    st.markdown("---")

    # 🧾 EXPLANATION
    if energy > 0.08 and tempo > 120:
        reason = "Fast speaking rate and high energy indicate excitement."
        cause = "Likely due to enthusiasm or a positive emotional state."
    elif energy < 0.02 and tempo < 90:
        reason = "Low energy and slow speech indicate sadness."
        cause = "Possible fatigue or low mood."
    elif pitch > 180:
        reason = "High pitch indicates tension or strong emotion."
        cause = "Possible anger or excitement."
    else:
        reason = "Balanced speech characteristics."
        cause = "Likely neutral or calm emotional state."

    st.subheader("🧾 Explanation")
    st.write("Reason:", reason)
    st.write("Possible Cause:", cause)