import os

# ── Text & Sequence ──────────────────────────────────────────────────────────
MAX_VOCAB_SIZE = 20000
MAX_SEQUENCE_LENGTH = 200
EMBEDDING_DIM = 128

# ── LSTM Architecture ────────────────────────────────────────────────────────
LSTM_UNITS = 128
DENSE_UNITS = 64
DROPOUT_RATE = 0.3
RECURRENT_DROPOUT = 0.2

# ── Training ─────────────────────────────────────────────────────────────────
BATCH_SIZE = 32
EPOCHS = 15
TEST_SIZE = 0.2
VAL_SIZE = 0.1
RANDOM_STATE = 42
LEARNING_RATE = 0.001
MIN_CLASS_SAMPLES = 2        # drop queue labels with fewer than this many samples

# ── Paths ─────────────────────────────────────────────────────────────────────
SAVED_MODEL_DIR = "saved_model"
MODEL_SAVE_PATH = os.path.join(SAVED_MODEL_DIR, "ticket_classifier.keras")
TOKENIZER_SAVE_PATH = os.path.join(SAVED_MODEL_DIR, "tokenizer.pkl")
LABEL_ENCODER_SAVE_PATH = os.path.join(SAVED_MODEL_DIR, "label_encoder.pkl")
PLOTS_DIR = "plots"

# ── Gemini ────────────────────────────────────────────────────────────────────
GEMINI_MODEL = "gemini-2.5-pro"
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"

# ── Dataset ───────────────────────────────────────────────────────────────────
DATASET_NAME = "Tobi-Bueck/customer-support-tickets"
TEXT_COLUMN = "body"
LABEL_COLUMN = "queue"
