
"""
inference.py
Memuat LSTM, IndoBERT, dan CNN-BiLSTM.
Menghasilkan prediksi kelas sentimen dan confidence score.
"""

import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import preprocess_text


CKPT_DIR = Path(
    os.getenv("CKPT_DIR", Path(__file__).resolve().parent / "checkpoints")
)

LABELS = ["Negatif", "Netral", "Positif"]
BERT_MAX_LENGTH = 24

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def folder(name):
    path = CKPT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {path}")
    return path


@lru_cache(maxsize=1)
def load_tokenizer():
    with open(CKPT_DIR / "tokenizer.pkl", "rb") as file:
        return pickle.load(file)


@lru_cache(maxsize=None)
def load_keras(name):
    return load_model(folder(name) / "best_model.keras")


@lru_cache(maxsize=1)
def load_bert():
    path = folder("indobert") / "best_model"

    tokenizer = AutoTokenizer.from_pretrained(path)

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(path)
        .to(DEVICE)
        .eval()
    )

    return tokenizer, model


def predict_keras(name, text):
    model = load_keras(name)

    sequence = load_tokenizer().texts_to_sequences([text])

    inputs = {
        "teks": pad_sequences(
            sequence,
            maxlen=int(model.inputs[0].shape[1])
        )
    }

    probabilities = model.predict(inputs, verbose=0)[0]

    return probabilities


def predict_bert(text):
    tokenizer, model = load_bert()

    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=BERT_MAX_LENGTH,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(**encoding).logits

    probabilities = torch.softmax(
        logits.float(), dim=-1
    )[0].cpu().numpy()

    return probabilities


def to_result(probabilities):
    predicted_index = int(np.argmax(probabilities))

    return {
        LABELS[predicted_index]: float(probabilities[predicted_index])
    }


def predict_all(text):
    """
    Input:
        text: komentar mentah

    Output:
        lstm_result, indobert_result, cnn_result

    Contoh:
        (
            {"Positif": 0.94},
            {"Netral": 0.01},
            {"Negatif": 0.01}
        )
    """

    clean = preprocess_text(text) if text else ""

    if not clean:
        raise ValueError("Teks tidak boleh kosong.")

    lstm_result = to_result(
        predict_keras("lstm", clean)
    )

    indobert_result = to_result(
        predict_bert(clean)
    )

    cnn_result = to_result(
        predict_keras("cnn-bilstm", clean)
    )

    return lstm_result, indobert_result, cnn_result


def warmup():
    """Memuat ketiga model sebelum pengguna melakukan prediksi."""
    predict_all("bagus")


# if __name__ == "__main__":
#     results = predict_all(
#         "Barang bagus banget, pengiriman cepat 😊"
#     )

#     for name, result in zip(
#         ["LSTM", "IndoBERT", "CNN-BiLSTM"],
#         results
#     ):
#         label, confidence = next(iter(result.items()))

#         print(f"{name}: {label} ({confidence:.2%})")
