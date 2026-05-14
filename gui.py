import tkinter as tk
from tkinter import messagebox

import joblib

import pickle
import numpy as np
import re
import nltk

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

# ===== NLTK =====
from nltk.corpus import stopwords
nltk.download('stopwords')

# ===== Load ML models =====
lr = joblib.load("logistic.pkl")
nb = joblib.load("naivebayes.pkl")
vectorizer = joblib.load("tfidf.pkl")


# ===== Load tokenizer =====
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# ===== Load DL models =====
cnn = load_model("cnn_model.h5")
gru = load_model("gru_model.h5")
bilstm = load_model("bilstm_model.h5")

max_len = 100



#  SAME PREPROCESS AS COLAB

def preprocess(text):
    stop_words = set(stopwords.words('english'))
    important_words = {"not", "no", "nor", "never", "but", "however"}
    stop_words = stop_words - important_words

    text = str(text).lower()

    # IMPORTANT: same as training
    text = re.sub(r'[^\w\s!?]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text)

    words = text.split()
    words = [w for w in words if w not in stop_words]

    return " ".join(words)



# Convert function

def convert(x):
    return "Real" if x == 1 else "Fake"


# Prediction

def predict_all(text):

    clean = preprocess(text)

    # ===== ML =====
    vec = vectorizer.transform([clean])

    lr_p = lr.predict(vec)[0]
    nb_p = nb.predict(vec)[0]
   
    # ===== DL =====
    seq = tokenizer.texts_to_sequences([clean])
    pad = pad_sequences(seq, maxlen=max_len)

    threshold = 0.5

    cnn_p = cnn.predict(pad)[0][0] > threshold
    gru_p = gru.predict(pad)[0][0] > threshold
    bilstm_p = bilstm.predict(pad)[0][0] > threshold

    return {
        "Logistic Regression": convert(lr_p),
        "Naive Bayes": convert(nb_p),
        "CNN": "Real" if cnn_p else "Fake",
        "GRU": "Real" if gru_p else "Fake",
        "BiLSTM": "Real" if bilstm_p else "Fake",
    }



# GUI

root = tk.Tk()
root.title("Fake Review Detection System")
root.geometry("650x520")

tk.Label(root, text="Enter Review Text:", font=("Arial", 12)).pack()

text_box = tk.Text(root, height=6, width=65)
text_box.pack(pady=10)

result_labels = {}
models = ["Logistic Regression", "Naive Bayes", "CNN", "GRU", "BiLSTM"]

for m in models:
    frame = tk.Frame(root)
    frame.pack(anchor="w", padx=20)

    tk.Label(frame, text=m + ":", width=20, anchor="w").pack(side="left")

    lbl = tk.Label(frame, text="---", fg="blue")
    lbl.pack(side="left")

    result_labels[m] = lbl


# Process Button

def process():
    text = text_box.get("1.0", tk.END).strip()

    if not text:
        messagebox.showwarning("Warning", "Please enter text first!")
        return

    results = predict_all(text)

    for model, value in results.items():
        color = "green" if value == "Real" else "red"
        result_labels[model].config(text=value, fg=color)



# Paste Button

def paste_text():
    try:
        clip = root.clipboard_get()
        text_box.delete("1.0", tk.END)
        text_box.insert("1.0", clip)
    except:
        messagebox.showwarning("Warning", "Clipboard is empty!")



# Buttons

tk.Button(root, text="Process", command=process, bg="green", fg="white").pack(pady=10)
tk.Button(root, text="Paste", command=paste_text, bg="blue", fg="white").pack(pady=5)

root.mainloop()
