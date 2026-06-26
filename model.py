import os
import logging

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Embedding, LSTM, Dense, Dropout,
    Bidirectional, SpatialDropout1D,
)
from tensorflow.keras.optimizers import Adam

from config import (
    MAX_VOCAB_SIZE, MAX_SEQUENCE_LENGTH, EMBEDDING_DIM,
    LSTM_UNITS, DENSE_UNITS, DROPOUT_RATE, RECURRENT_DROPOUT,
    LEARNING_RATE, MODEL_SAVE_PATH, SAVED_MODEL_DIR,
)

logger = logging.getLogger(__name__)


def build_lstm_model(vocab_size: int, num_classes: int):
    """
    Many-to-One Bidirectional LSTM for sequence classification.

    Input sequence  →  Embedding  →  SpatialDropout
      →  BiLSTM (return_sequences=True)
      →  LSTM (return_sequences=False)  ← collapses sequence to single vector
      →  Dense(relu)  →  Dropout
      →  Softmax output
    """
    effective_vocab = min(vocab_size, MAX_VOCAB_SIZE)

    model = Sequential(
        [
            Embedding(
                input_dim=effective_vocab,
                output_dim=EMBEDDING_DIM,
                input_length=MAX_SEQUENCE_LENGTH,
                name="embedding",
            ),
            SpatialDropout1D(0.2, name="spatial_dropout"),
            Bidirectional(
                LSTM(
                    LSTM_UNITS,
                    return_sequences=True,
                    recurrent_dropout=RECURRENT_DROPOUT,
                ),
                name="bilstm",
            ),
            # Many-to-One: last LSTM returns only the final hidden state
            LSTM(LSTM_UNITS // 2, return_sequences=False, name="lstm_final"),
            Dropout(DROPOUT_RATE, name="dropout_1"),
            Dense(DENSE_UNITS, activation="relu", name="dense_hidden"),
            Dropout(DROPOUT_RATE / 2, name="dropout_2"),
            Dense(num_classes, activation="softmax", name="output"),
        ]
    )

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()
    return model


def save_model(model, path: str = MODEL_SAVE_PATH) -> None:
    os.makedirs(SAVED_MODEL_DIR, exist_ok=True)
    model.save(path)
    logger.info("Model saved → %s", path)


def load_saved_model(path: str = MODEL_SAVE_PATH):
    model = load_model(path)
    logger.info("Model loaded ← %s", path)
    return model
