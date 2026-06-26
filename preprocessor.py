import os
import re
import pickle
import logging

import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from config import (
    MAX_VOCAB_SIZE, MAX_SEQUENCE_LENGTH,
    TOKENIZER_SAVE_PATH, LABEL_ENCODER_SAVE_PATH,
)

logger = logging.getLogger(__name__)


# ── Text cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Lowercase, strip HTML/URLs/emails/punctuation, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)               # HTML tags
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # URLs
    text = re.sub(r"\S+@\S+", " ", text)                # emails
    text = re.sub(r"[^a-z\s]", " ", text)               # keep only letters
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Text tokenizer / padder ───────────────────────────────────────────────────

class TextPreprocessor:
    """Wraps Keras Tokenizer + padding into a sklearn-like interface."""

    def __init__(self):
        self.tokenizer = Tokenizer(
            num_words=MAX_VOCAB_SIZE,
            oov_token="<OOV>",
            lower=True,
        )
        self._fitted = False

    # ── fit / transform ───────────────────────────────────────────────────────

    def fit(self, texts):
        cleaned = [clean_text(t) for t in texts]
        self.tokenizer.fit_on_texts(cleaned)
        self._fitted = True
        actual_vocab = len(self.tokenizer.word_index) + 1
        logger.info("Vocabulary: %d unique tokens (capped at %d)", actual_vocab, MAX_VOCAB_SIZE)
        return self

    def transform(self, texts) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TextPreprocessor must be fitted before transform.")
        cleaned = [clean_text(t) for t in texts]
        seqs = self.tokenizer.texts_to_sequences(cleaned)
        return pad_sequences(seqs, maxlen=MAX_SEQUENCE_LENGTH, padding="post", truncating="post")

    def fit_transform(self, texts) -> np.ndarray:
        return self.fit(texts).transform(texts)

    # ── persist ───────────────────────────────────────────────────────────────

    def save(self, path: str = TOKENIZER_SAVE_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.tokenizer, f)
        logger.info("Tokenizer saved → %s", path)

    def load(self, path: str = TOKENIZER_SAVE_PATH):
        with open(path, "rb") as f:
            self.tokenizer = pickle.load(f)
        self._fitted = True
        logger.info("Tokenizer loaded ← %s", path)
        return self

    @property
    def vocab_size(self) -> int:
        return min(len(self.tokenizer.word_index) + 1, MAX_VOCAB_SIZE)


# ── Label encoder ─────────────────────────────────────────────────────────────

class LabelPreprocessor:
    """Wraps sklearn LabelEncoder with save/load helpers."""

    def __init__(self):
        self.encoder = LabelEncoder()
        self._fitted = False

    def fit(self, labels):
        self.encoder.fit(labels)
        self._fitted = True
        logger.info("Classes (%d): %s", len(self.encoder.classes_), self.encoder.classes_.tolist())
        return self

    def transform(self, labels) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LabelPreprocessor must be fitted before transform.")
        return self.encoder.transform(labels)

    def fit_transform(self, labels) -> np.ndarray:
        return self.fit(labels).transform(labels)

    def inverse_transform(self, encoded) -> np.ndarray:
        return self.encoder.inverse_transform(encoded)

    def save(self, path: str = LABEL_ENCODER_SAVE_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.encoder, f)
        logger.info("Label encoder saved → %s", path)

    def load(self, path: str = LABEL_ENCODER_SAVE_PATH):
        with open(path, "rb") as f:
            self.encoder = pickle.load(f)
        self._fitted = True
        logger.info("Label encoder loaded ← %s", path)
        return self

    @property
    def num_classes(self) -> int:
        return len(self.encoder.classes_)

    @property
    def classes(self) -> list:
        return self.encoder.classes_.tolist()
