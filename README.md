# Automatic Ticket Classification using Many-to-One RNN + LLM Reply

**Domain:** Natural Language Processing · Generative AI  
**Stack:** Python · TensorFlow/Keras · Google Gemini 2.5 Pro · HuggingFace Datasets

---

## Problem Statement

Organizations receive thousands of customer support tickets daily. Manual categorization is slow, error-prone, and costly. This project builds a **Many-to-One Bidirectional LSTM** that automatically classifies tickets into their correct department queue, then uses **Google Gemini 2.5 Pro** to draft a polite, empathetic reply to the customer.

---

## Project Structure

```
final_project/
├── config.py              # All hyperparameters and file paths
├── data_loader.py         # HuggingFace dataset loading & train/val/test split
├── preprocessor.py        # Text cleaning, tokenization, padding, label encoding
├── model.py               # Bidirectional LSTM model definition (Keras)
├── trainer.py             # Training loop with callbacks and class-weight balancing
├── evaluator.py           # Metrics, confusion matrix, training history plots
├── gemini_responder.py    # Gemini API integration for auto-reply generation
├── pipeline.py            # End-to-end orchestration class
├── main.py                # CLI entry point (train / demo / predict)
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variable template
└── README.md              # This file
```

---

## Model Architecture

### Overview

```
Customer Ticket Text (raw string)
        │
        ▼
┌───────────────────────┐
│   Text Cleaning       │  lowercase · strip HTML/URLs/emails · remove punctuation
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│   Keras Tokenizer     │  vocab size = 20,000  ·  OOV token = <OOV>
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│   Padding / Truncation│  max sequence length = 200 tokens
└───────────────────────┘
        │
        ▼  shape: (batch, 200)
┌───────────────────────┐
│   Embedding Layer     │  20,000 → 128-dim dense vectors
└───────────────────────┘
        │
        ▼  shape: (batch, 200, 128)
┌───────────────────────┐
│   SpatialDropout1D    │  dropout rate = 0.2
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│  Bidirectional LSTM   │  128 units · return_sequences=True
│  (forward + backward) │  recurrent_dropout = 0.2
└───────────────────────┘
        │
        ▼  shape: (batch, 200, 256)   ← 128×2 from both directions
┌───────────────────────┐
│   LSTM (final)        │  64 units · return_sequences=False   ← Many-to-One
└───────────────────────┘
        │
        ▼  shape: (batch, 64)         ← single context vector per ticket
┌───────────────────────┐
│   Dropout (0.3)       │
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│   Dense (64, ReLU)    │
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│   Dropout (0.15)      │
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│  Dense (N, Softmax)   │  N = number of unique queue labels
└───────────────────────┘
        │
        ▼
   Predicted Queue
```

### Why Many-to-One?

The second LSTM sets `return_sequences=False`, so the entire input sequence (200 tokens) is compressed into **one fixed-size vector** before the classifier head. This is the classic *many-to-one* RNN pattern — many timesteps in, one prediction out.

### Gemini Reply Generation

```
Predicted Queue  +  Original Ticket Text
            │
            ▼
  ┌─────────────────────────┐
  │  Prompt Engineering     │  crafts a structured instruction
  └─────────────────────────┘
            │
            ▼
  ┌─────────────────────────┐
  │  Gemini 2.5 Pro API     │  google-generativeai SDK
  └─────────────────────────┘
            │
            ▼
  Polite, Empathetic Customer Reply
```

---

## Dataset

| Property | Value |
|---|---|
| Source | [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) |
| Input column | `body` — raw ticket text |
| Target column | `queue` — department / resolution category |
| Optional columns | `priority`, `tags`, `subject` (not used) |

---

## Setup

### 1. Clone / navigate to the project

```bash
cd final_project
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key

```bash
# Copy the template
cp .env.example .env
```

Open `.env` and set your key:

```
GEMINI_API_KEY=AIzaSy...your_key_here
```

> Get a free key at [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)

---

## How to Run

### Train the model

Downloads the dataset, preprocesses text, trains the LSTM, evaluates on the test set, and saves all artefacts.

```bash
python main.py --mode train
```

Expected output:
- Console: per-epoch accuracy/loss, final classification report
- `saved_model/ticket_classifier.keras` — trained model
- `saved_model/tokenizer.pkl` — fitted tokenizer
- `saved_model/label_encoder.pkl` — fitted label encoder
- `plots/training_history.png` — accuracy & loss curves
- `plots/confusion_matrix.png` — per-class confusion matrix

---

### Demo mode (sample tickets + Gemini replies)

Runs 5 built-in sample tickets through the classifier and generates Gemini replies.

```bash
# With Gemini replies
python main.py --mode demo --api-key YOUR_GEMINI_KEY

# Classification only (no Gemini)
python main.py --mode demo
```

---

### Interactive prediction

Type any ticket text and get the predicted queue (and optional Gemini reply) instantly.

```bash
python main.py --mode predict --api-key YOUR_GEMINI_KEY
```

```
Enter ticket text: I was charged twice for my subscription this month.

Predicted queue : Billing  (confidence: 94.2%)

Generated reply:
Thank you for reaching out to us. We understand how frustrating it can be
to see an unexpected charge, and we sincerely apologise for the inconvenience.
Your ticket has been forwarded to our Billing team, who will investigate
and process a refund if applicable within 24–48 business hours.
We appreciate your patience.

Warm regards,
Customer Support Team
```

Type `quit` to exit.

---

## Hyperparameters

All values are in [config.py](config.py) and can be tuned without touching other files.

| Parameter | Default | Description |
|---|---|---|
| `MAX_VOCAB_SIZE` | 20,000 | Maximum tokenizer vocabulary |
| `MAX_SEQUENCE_LENGTH` | 200 | Tokens per ticket (pad / truncate) |
| `EMBEDDING_DIM` | 128 | Word embedding dimension |
| `LSTM_UNITS` | 128 | Units in the BiLSTM layer |
| `DENSE_UNITS` | 64 | Units in the hidden Dense layer |
| `DROPOUT_RATE` | 0.3 | Dropout after LSTM |
| `RECURRENT_DROPOUT` | 0.2 | Dropout inside LSTM cells |
| `BATCH_SIZE` | 32 | Training batch size |
| `EPOCHS` | 15 | Max epochs (EarlyStopping active) |
| `LEARNING_RATE` | 0.001 | Adam optimizer LR |

---

## Evaluation Metrics

| Metric | Scope |
|---|---|
| Accuracy | Overall correct predictions |
| Precision | Per-class + weighted average |
| Recall | Per-class + weighted average |
| F1-Score | Per-class + weighted average |
| Confusion Matrix | Heatmap saved to `plots/` |

---

## Training Callbacks

| Callback | Config |
|---|---|
| `EarlyStopping` | monitors `val_accuracy`, patience = 4, restores best weights |
| `ModelCheckpoint` | saves best model by `val_accuracy` |
| `ReduceLROnPlateau` | halves LR when `val_loss` stalls for 2 epochs |

Class imbalance is handled automatically via **balanced class weights** computed from the training labels.

---

## Tech Stack

| Component | Library / Service |
|---|---|
| Deep Learning | TensorFlow / Keras |
| NLP Preprocessing | Keras Tokenizer, scikit-learn LabelEncoder |
| Dataset | HuggingFace `datasets` |
| LLM Reply | Google Gemini 2.5 Pro (`google-generativeai`) |
| Metrics & Plots | scikit-learn, matplotlib, seaborn |
| Config / Secrets | python-dotenv |
