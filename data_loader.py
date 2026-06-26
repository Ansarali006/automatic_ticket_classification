import logging
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from config import (
    DATASET_NAME, TEXT_COLUMN, LABEL_COLUMN,
    TEST_SIZE, VAL_SIZE, RANDOM_STATE, MIN_CLASS_SAMPLES,
)

logger = logging.getLogger(__name__)


def load_data() -> pd.DataFrame:
    """Load the HuggingFace customer-support-tickets dataset."""
    logger.info("Loading dataset: %s", DATASET_NAME)
    ds = load_dataset(DATASET_NAME)

    # Prefer 'train' split; fall back to whatever is available
    split = "train" if "train" in ds else list(ds.keys())[0]
    df = ds[split].to_pandas()

    logger.info("Loaded split '%s'  shape=%s  columns=%s", split, df.shape, df.columns.tolist())
    return df


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, drop nulls/empties, and filter rare classes."""
    for col in (TEXT_COLUMN, LABEL_COLUMN):
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in dataset. "
                f"Available columns: {df.columns.tolist()}"
            )

    df = df[[TEXT_COLUMN, LABEL_COLUMN]].copy()

    before = len(df)
    df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN], inplace=True)
    df = df[df[TEXT_COLUMN].str.strip() != ""]
    df = df[df[LABEL_COLUMN].str.strip() != ""]
    logger.info("Dropped %d rows (null / empty).  Remaining: %d", before - len(df), len(df))

    # Remove queue labels that appear fewer than MIN_CLASS_SAMPLES times
    # (stratified split requires at least 2 samples per class)
    counts = df[LABEL_COLUMN].value_counts()
    valid_labels = counts[counts >= MIN_CLASS_SAMPLES].index
    before = len(df)
    df = df[df[LABEL_COLUMN].isin(valid_labels)]
    logger.info(
        "Dropped %d rows with rare labels (<% d samples).  "
        "Unique queues: %d",
        before - len(df), MIN_CLASS_SAMPLES, df[LABEL_COLUMN].nunique(),
    )

    logger.info("Queue distribution:\n%s", df[LABEL_COLUMN].value_counts().to_string())
    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame):
    """Return (X_train, X_val, X_test, y_train, y_val, y_test) arrays."""
    X = df[TEXT_COLUMN].values
    y = df[LABEL_COLUMN].values

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    val_ratio = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_ratio, random_state=RANDOM_STATE, stratify=y_tv
    )

    logger.info(
        "Split  train=%d  val=%d  test=%d", len(X_train), len(X_val), len(X_test)
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
