import os
import logging

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau,
)

from config import EPOCHS, BATCH_SIZE, MODEL_SAVE_PATH, SAVED_MODEL_DIR

logger = logging.getLogger(__name__)


def _class_weights(y_train: np.ndarray) -> dict:
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return dict(zip(classes.tolist(), weights.tolist()))


def get_callbacks():
    os.makedirs(SAVED_MODEL_DIR, exist_ok=True)
    return [
        EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def train_model(model, X_train, y_train, X_val, y_val):
    """Train the model and return the Keras History object."""
    logger.info(
        "Training  train=%d  val=%d  epochs=%d  batch=%d",
        len(X_train), len(X_val), EPOCHS, BATCH_SIZE,
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=get_callbacks(),
        class_weight=_class_weights(y_train),
        verbose=1,
    )

    logger.info("Training complete.")
    return history
