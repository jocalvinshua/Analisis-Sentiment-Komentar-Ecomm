"""
inference.py
Memuat LSTM, IndoBERT, dan CNN-BiLSTM, lalu menghasilkan probabilitas per kelas.

Struktur checkpoint (folder induk bisa diganti lewat env CKPT_DIR):
    checkpoints/tokenizer.pkl
    checkpoints/lstm_<varian>_seed42/best_model.keras
    checkpoints/cnn_bilstm_<varian>_seed42/best_model.keras
    checkpoints/indobert_<varian>_seed42/best_model/
Varian: "teks_saja" (rating kosong) atau "teks_rating" (rating diisi).
"""

from ast import Raise
import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import build_text_with_rating, preprocess_text

CKPT_DIR = Path(os.getenv("CKPT_DIR", Path(__file__).resolve().parent / "checkpoints"))
SEED = 42
BERT_NAME = "indobenchmark/indobert-base-p1"   # cadangan bila tokenizer tidak tersimpan
BERT_MAX_LENGTH = 24
LABELS = ["Negatif", "Netral", "Positif"]       # urutan id 0, 1, 2 di notebook
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def folder(prefix):
    path = CKPT_DIR / f"{prefix}"
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {path}")
    return path


@lru_cache(maxsize=1)
def load_tokenizer():
    with open(CKPT_DIR / "tokenizer.pkl", "rb") as file:
        return pickle.load(file)


@lru_cache(maxsize=None)
def load_keras(prefix):
    return load_model(folder(prefix) / "best_model.keras")


@lru_cache(maxsize=None)
def load_bert():
    path = folder("indobert") / "best_model"
    try:
        tokenizer = AutoTokenizer.from_pretrained(path)
    except Exception:
        # tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)
        raise FileNotFoundError(f"Tokenizer IndoBERT tidak ditemukan: {path}")
    model = AutoModelForSequenceClassification.from_pretrained(path).to(DEVICE).eval()
    return tokenizer, model


def predict_keras(prefix, text, rating):
    model = load_keras(prefix)
    sequence = load_tokenizer().texts_to_sequences([text])
    inputs = {"teks": pad_sequences(sequence, maxlen=int(model.inputs[0].shape[1]))}
    if rating is not None:
        inputs["rating"] = np.array([[rating]], dtype="int32")
    return model.predict(inputs, verbose=0)[0]


def predict_bert(variant, text):
    tokenizer, model = load_bert(variant)
    encoding = tokenizer(text, padding="max_length", truncation=True,
                         max_length=BERT_MAX_LENGTH, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = model(**encoding).logits
    return torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()


def to_dict(probs):
    return {label: float(prob) for label, prob in zip(LABELS, probs)}


def predict_all(text, rating=None):
    """
    text   : komentar mentah
    rating : opsional (1-5); None memakai varian teks saja
    Return : {"LSTM": {...}, "IndoBERT": {...}, "CNN-BiLSTM": {...}}
    """
    clean = preprocess_text(text) if text else ""
    if not clean:
        raise ValueError("Teks tidak boleh kosong.")

    if rating is None:
        variant, bert_text = "teks_saja", clean
    else:
        rating = int(rating)
        if not 1 <= rating <= 5:
            raise ValueError("Rating harus bernilai 1 sampai 5.")
        variant, bert_text = "teks_rating", build_text_with_rating(text, rating)

    return {
        "LSTM": to_dict(predict_keras("lstm", clean, rating)),
        "IndoBERT": to_dict(predict_bert(variant, bert_text)),
        "CNN-BiLSTM": to_dict(predict_keras("cnn_bilstm", clean, rating)),
    }


def warmup():
    """Muat semua model di awal agar klik pertama tidak lambat."""
    predict_all("bagus")


if __name__ == "__main__":
    for name, result in predict_all("Barang bagus banget, pengiriman cepat 😊").items():
        print(name, {label: round(prob, 3) for label, prob in result.items()})