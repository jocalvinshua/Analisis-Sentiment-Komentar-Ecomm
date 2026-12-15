"""
preprocessing.py
================
Preprocessing teks untuk inferensi (Gradio). Aturannya sama persis dengan notebook
training, supaya teks yang masuk ke model saat inferensi identik dengan teks saat latih.

Urutan proses (sesuai Log Keputusan di notebook):
    1. lowercase, buang URL dan mention
    2. huruf berulang >= 3 jadi 1 huruf      (zonkkk  -> zonk)
    3. tanda baca sama berulang jadi 1 tanda (zonk!!! -> zonk!)
    4. emoji -> deskripsi bahasa Indonesia   (kamus dibaca dari emoji_id.txt)
    5. normalisasi kata informal             (24 aturan aktif dari data latih)
Stopword tidak dihapus, tanpa stemming, angka dipertahankan.
"""

import re
from functools import lru_cache
from pathlib import Path

import emoji

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
EMOJI_FILE = Path(__file__).resolve().parent / "emoji_id.txt"
RATING_PHRASE = "ratingnya"

# ---------------------------------------------------------------------------
# Pola regex (sama dengan notebook)
# ---------------------------------------------------------------------------
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
ELONGATION_PATTERN = re.compile(r"([^\W\d_])\1{2,}")
PUNCT_REPEAT_PATTERN = re.compile(r"([!-/:-@\[-`{-~])\1+")
WORD_ONLY_PATTERN = re.compile(r"[^\W_]+")
SKIN_TONE_PATTERN = re.compile("[\U0001F3FB-\U0001F3FF]")
RATING_PATTERN = re.compile(r"(?i)\bratingnya\s+(\d+)\b")

# 24 aturan informal yang aktif di notebook (frekuensi >= 3 pada data latih)
INFORMAL_MAPPING = {
    "ga": "tidak", "gk": "tidak", "gak": "tidak", "engga": "tidak",
    "aja": "saja", "aj": "saja",
    "gw": "saya",
    "emang": "memang",
    "bgt": "banget",
    "mayan": "lumayan",
    "mantul": "mantap", "markotop": "mantap", "mantep": "mantap",
    "ok": "oke", "okay": "oke",
    "udah": "sudah", "dah": "sudah",
    "kayak": "seperti",
    "bgus": "bagus",
    "sm": "sama",
    "yg": "yang",
    "cepet": "cepat",
    "thanks": "terima kasih",
    "gmn": "bagaimana",
}


# ---------------------------------------------------------------------------
# Kamus emoji (dibaca dari txt, hanya saat dibutuhkan)
# ---------------------------------------------------------------------------
def normalize_emoji(emoji_symbol):
    """Buang variation selector (U+FE0F) dan pemodifikasi warna kulit."""
    return SKIN_TONE_PATTERN.sub("", emoji_symbol.replace("\ufe0f", ""))


@lru_cache(maxsize=1)
def load_emoji_dictionary(path=EMOJI_FILE):
    """
    Baca emoji_id.txt (format: <emoji><TAB><deskripsi>, satu entri per baris).
    Hasilnya di-cache, jadi berkas hanya dibaca sekali, dan baru dibaca ketika
    ada teks yang memang mengandung emoji.
    """
    mapping = {}
    with open(path, encoding="utf-8") as file:
        for line in file:
            line = line.rstrip("\n")
            if not line:
                continue
            symbol, _, description = line.partition("\t")
            if symbol and description:
                mapping[normalize_emoji(symbol)] = description
    return mapping


def emoji_to_indonesian(emoji_symbol):
    key = normalize_emoji(emoji_symbol)
    if not key:  # pemodifikasi warna kulit yang berdiri sendiri
        return ""
    dictionary = load_emoji_dictionary()
    if key in dictionary:
        return dictionary[key]
    # cadangan untuk emoji baru yang belum ada di kamus
    try:
        name = emoji.demojize(emoji_symbol, language="id", delimiters=("", ""))
    except Exception:
        name = emoji.demojize(emoji_symbol, delimiters=("", ""))
    return " ".join(re.sub(r"[^\w\s]", " ", name.replace("_", " ")).lower().split())


def convert_emoji_to_text(text):
    """'bagus 😊' -> 'bagus wajah tersenyum'. Kamus tidak dimuat jika tidak ada emoji."""
    found = emoji.emoji_list(text)
    if not found:
        return text
    pieces, cursor = [], 0
    for item in found:
        pieces.append(text[cursor:item["match_start"]])
        pieces.append(f" {emoji_to_indonesian(item['emoji'])} ")
        cursor = item["match_end"]
    pieces.append(text[cursor:])
    return " ".join("".join(pieces).split())


# ---------------------------------------------------------------------------
# Tahap pembersihan
# ---------------------------------------------------------------------------
def basic_clean(text):
    text = str(text).lower()
    text = URL_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = ELONGATION_PATTERN.sub(r"\1", text)      # zonkkk -> zonk
    text = PUNCT_REPEAT_PATTERN.sub(r"\1", text)    # zonk!!! -> zonk!
    return " ".join(text.split())


def apply_informal_mapping(text, informal_mapping=INFORMAL_MAPPING):
    if not informal_mapping:
        return text
    return WORD_ONLY_PATTERN.sub(
        lambda match: informal_mapping.get(match.group(0), match.group(0)), text
    )


def preprocess_text(text):
    """Pipeline utama: dipakai oleh LSTM, IndoBERT, dan CNN-BiLSTM."""
    text = basic_clean(text)
    text = convert_emoji_to_text(text)
    text = " ".join(text.split())
    return apply_informal_mapping(text)


# ---------------------------------------------------------------------------
# Penanganan rating
# ---------------------------------------------------------------------------
def build_text_with_rating(text, rating):
    """Komentar + 'ratingnya N' (format varian B). Preprocessing dijalankan pada keduanya."""
    return preprocess_text(f"{text} {RATING_PHRASE} {int(rating)}")


def split_rating(text_with_rating):
    """
    'sangat bagus ratingnya 5' -> ('sangat bagus', 5)
    Dipakai model LSTM/CNN-BiLSTM varian B, yang menerima rating sebagai input terpisah.
    """
    match = RATING_PATTERN.search(text_with_rating)
    if match is None:
        raise ValueError("Pola 'ratingnya N' tidak ditemukan.")
    text_clean = RATING_PATTERN.sub(" ", text_with_rating)
    return " ".join(text_clean.split()), int(match.group(1))


# if __name__ == "__main__":
#     contoh = [
#         "Bagusssss bgt!!",
#         "Gak nyesel, mantul 😊",
#         "cek https://x.co/a ok",
#         "harga 1000 murah @toko",
#     ]
#     for kalimat in contoh:
#         print(f"{kalimat!r:35} -> {preprocess_text(kalimat)!r}")
#     print(build_text_with_rating("barang ga sesuai", 2))