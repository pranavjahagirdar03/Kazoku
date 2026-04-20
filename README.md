# 🎤 Speech Emotion Detection

This project detects emotions from speech using simple machine learning and audio features.

It takes an audio file as input and classifies it into:
Neutral, Calm, Happy, Sad, or Angry.

---

## 🧠 How it works

- Audio is loaded and silence is removed  
- Features are extracted (energy, pitch, pitch variation, tempo, WPM)  
- A Random Forest model predicts the emotion  
- Speech is also converted into text for better understanding  

---

## ⚙️ Tech Used
- Python  
- Librosa  
- NumPy  
- Scikit-learn  
- Streamlit  
- SpeechRecognition  

---

## ▶️ How to Run

Run these commands one by one:

pip install -r requirements.txt  
python Tensor/train_model.py  
streamlit run Tensor/app.py  

Then:
- Upload a WAV file  
- Click **Analyze Emotion**

---

## 📁 Files
- Tensor/app.py → UI  
- Tensor/emotion.py → feature extraction + prediction  
- Tensor/train_model.py → model training  
- Tensor/test_emotion.py → testing  
- Tensor/emotion_model.pkl → trained model  

---

## 📌 Note
Built as a hackathon project focusing on simple, fast, and explainable speech emotion detection.
