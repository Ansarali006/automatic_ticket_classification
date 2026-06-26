import logging

import numpy as np

from config import MODEL_SAVE_PATH, TOKENIZER_SAVE_PATH, LABEL_ENCODER_SAVE_PATH
from data_loader import load_data, prepare_data, split_data
from evaluator import evaluate_model, plot_training_history
from gemini_responder import generate_response
from model import build_lstm_model, load_saved_model, save_model
from preprocessor import LabelPreprocessor, TextPreprocessor
from trainer import train_model

logger = logging.getLogger(__name__)


class TicketClassificationPipeline:
    """End-to-end pipeline: data → LSTM training → Gemini-powered replies."""

    def __init__(self):
        self.text_prep  = TextPreprocessor()
        self.label_prep = LabelPreprocessor()
        self.model      = None
        self._ready     = False

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self) -> dict:
        """Run the full training pipeline and return evaluation metrics."""
        logger.info("─── Step 1 / 7 : Load dataset ───")
        df = prepare_data(load_data())

        logger.info("─── Step 2 / 7 : Split data ───")
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

        logger.info("─── Step 3 / 7 : Preprocess text & labels ───")
        X_tr  = self.text_prep.fit_transform(X_train)
        X_v   = self.text_prep.transform(X_val)
        X_te  = self.text_prep.transform(X_test)

        y_tr  = self.label_prep.fit_transform(y_train)
        y_v   = self.label_prep.transform(y_val)
        y_te  = self.label_prep.transform(y_test)

        logger.info("─── Step 4 / 7 : Build model ───")
        self.model = build_lstm_model(
            vocab_size=self.text_prep.vocab_size,
            num_classes=self.label_prep.num_classes,
        )

        logger.info("─── Step 5 / 7 : Train ───")
        history = train_model(self.model, X_tr, y_tr, X_v, y_v)

        logger.info("─── Step 6 / 7 : Evaluate ───")
        metrics = evaluate_model(self.model, X_te, y_te, self.label_prep)
        plot_training_history(history)

        logger.info("─── Step 7 / 7 : Save artefacts ───")
        save_model(self.model)
        self.text_prep.save()
        self.label_prep.save()

        self._ready = True
        logger.info("Training pipeline complete.")
        return metrics

    # ── Loading ───────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load a previously trained model and preprocessors from disk."""
        self.model = load_saved_model(MODEL_SAVE_PATH)
        self.text_prep.load(TOKENIZER_SAVE_PATH)
        self.label_prep.load(LABEL_ENCODER_SAVE_PATH)
        self._ready = True
        logger.info("Pipeline loaded and ready.")

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, ticket_text: str) -> tuple[str, float]:
        """
        Predict the queue for a single ticket.

        Returns:
            (predicted_queue, confidence)
        """
        self._check_ready()
        X = self.text_prep.transform([ticket_text])
        probs = self.model.predict(X, verbose=0)[0]
        idx   = int(np.argmax(probs))
        queue = self.label_prep.inverse_transform([idx])[0]
        return queue, float(probs[idx])

    def classify_and_respond(self, ticket_text: str, gemini_api_key: str | None = None) -> dict:
        """
        Classify the ticket then generate a Gemini reply.

        Returns dict with keys: ticket_text, predicted_queue, confidence, gemini_response.
        """
        queue, confidence = self.predict(ticket_text)
        logger.info("Predicted queue: %s  (%.1f%%)", queue, confidence * 100)

        reply = generate_response(ticket_text, queue, api_key=gemini_api_key)

        return {
            "ticket_text":      ticket_text,
            "predicted_queue":  queue,
            "confidence":       confidence,
            "gemini_response":  reply,
        }

    # ── helpers ───────────────────────────────────────────────────────────────

    def _check_ready(self) -> None:
        if not self._ready:
            raise RuntimeError("Pipeline is not ready. Call .train() or .load() first.")
