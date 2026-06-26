#!/usr/bin/env python3
"""
Automatic Ticket Classification using Many-to-One RNN (LSTM)
+ Auto-Reply Generation via Google Gemini API

Usage
-----
  python main.py --mode train          # train from scratch
  python main.py --mode demo           # run on built-in sample tickets
  python main.py --mode predict        # interactive single-ticket prediction
  python main.py --mode demo --api-key YOUR_KEY
"""

import argparse
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # read .env if present

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Sample tickets for demo mode ─────────────────────────────────────────────
SAMPLE_TICKETS = [
    (
        "I was charged twice for my last invoice. The amount of $89.99 was debited "
        "on both the 12th and 13th of this month. Please refund the duplicate charge."
    ),
    (
        "My internet connection drops every few hours. I have restarted the router "
        "multiple times but the problem persists. Speeds are also well below the advertised plan."
    ),
    (
        "I cannot log in to my account. When I enter my password it says invalid credentials, "
        "but I have not changed it recently. Please help me regain access."
    ),
    (
        "I would like to cancel my subscription and receive a full refund for the current billing "
        "cycle. I have not used the service at all this month."
    ),
    (
        "The mobile app crashes every time I try to open the Settings page. "
        "I am using an iPhone 14 running iOS 17.3."
    ),
]


# ── Modes ─────────────────────────────────────────────────────────────────────

def run_train() -> None:
    from pipeline import TicketClassificationPipeline

    print("\n" + "=" * 60)
    print("  TRAINING PIPELINE")
    print("=" * 60)

    pipeline = TicketClassificationPipeline()
    metrics  = pipeline.train()

    print(f"\nFinal test accuracy : {metrics['accuracy'] * 100:.2f}%")
    print(f"F1-score (weighted) : {metrics['f1_score']:.4f}")
    print("\nPlots saved in:  ./plots/")
    print("Model saved in:  ./saved_model/")
    print("\nRun  python main.py --mode demo  to test on sample tickets.")


def run_demo(api_key: str | None) -> None:
    from pipeline import TicketClassificationPipeline

    print("\n" + "=" * 60)
    print("  DEMO — TICKET CLASSIFICATION + GEMINI REPLY")
    print("=" * 60)

    pipeline = TicketClassificationPipeline()
    try:
        pipeline.load()
    except FileNotFoundError:
        sys.exit("No trained model found. Run:  python main.py --mode train")

    for i, ticket in enumerate(SAMPLE_TICKETS, 1):
        print(f"\n{'─' * 60}")
        print(f"  TICKET #{i}")
        print(f"{'─' * 60}")
        print(f"Customer message:\n  {ticket}\n")

        if api_key:
            result = pipeline.classify_and_respond(ticket, gemini_api_key=api_key)
            print(f"Predicted queue : {result['predicted_queue']}  "
                  f"(confidence: {result['confidence']:.1%})")
            print(f"\nGemini-generated reply:\n{result['gemini_response']}")
        else:
            queue, conf = pipeline.predict(ticket)
            print(f"Predicted queue : {queue}  (confidence: {conf:.1%})")
            print("  (set GEMINI_API_KEY to generate auto-replies)")


def run_predict(api_key: str | None) -> None:
    from pipeline import TicketClassificationPipeline

    pipeline = TicketClassificationPipeline()
    try:
        pipeline.load()
    except FileNotFoundError:
        sys.exit("No trained model found. Run:  python main.py --mode train")

    print("\nInteractive Ticket Classifier  (type 'quit' to exit)\n")

    while True:
        print("─" * 50)
        ticket = input("Enter ticket text: ").strip()

        if ticket.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        if not ticket:
            print("Please enter some text.")
            continue

        if api_key:
            result = pipeline.classify_and_respond(ticket, gemini_api_key=api_key)
            print(f"\nPredicted queue : {result['predicted_queue']}  "
                  f"(confidence: {result['confidence']:.1%})")
            print(f"\nGenerated reply:\n{result['gemini_response']}\n")
        else:
            queue, conf = pipeline.predict(ticket)
            print(f"\nPredicted queue : {queue}  (confidence: {conf:.1%})\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ticket Classification with LSTM + Google Gemini"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "demo", "predict"],
        default="demo",
        help="train | demo | predict  (default: demo)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Google Gemini API key (overrides GEMINI_API_KEY env var)",
    )
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("GEMINI_API_KEY")

    if args.mode == "train":
        run_train()
    elif args.mode == "demo":
        run_demo(api_key)
    elif args.mode == "predict":
        run_predict(api_key)


if __name__ == "__main__":
    main()
