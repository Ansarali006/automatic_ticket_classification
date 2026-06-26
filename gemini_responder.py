import os
import logging

import google.generativeai as genai

from config import GEMINI_MODEL, GEMINI_API_KEY_ENV

logger = logging.getLogger(__name__)

_CONFIGURED = False


def _configure(api_key: str | None = None) -> None:
    global _CONFIGURED
    key = api_key or os.getenv(GEMINI_API_KEY_ENV)
    if not key:
        raise ValueError(
            f"Gemini API key not found. "
            f"Set the '{GEMINI_API_KEY_ENV}' environment variable or pass it via --api-key."
        )
    genai.configure(api_key=key)
    _CONFIGURED = True


def generate_response(ticket_text: str, predicted_queue: str, api_key: str | None = None) -> str:
    """
    Call Gemini to draft a polite, empathetic acknowledgment reply.

    Args:
        ticket_text:      Raw customer ticket body.
        predicted_queue:  Department / queue predicted by the LSTM model.
        api_key:          Optional override; falls back to GEMINI_API_KEY env var.

    Returns:
        Generated reply as a plain string.
    """
    _configure(api_key)

    prompt = f"""You are a professional customer support agent.

A customer submitted the following support ticket, which has been automatically
routed to the **{predicted_queue}** department:

---
{ticket_text}
---

Write a polite, empathetic acknowledgment reply that:
1. Greets the customer warmly.
2. Briefly acknowledges their specific issue.
3. Confirms the ticket is now with the {predicted_queue} team.
4. Assures them of prompt assistance within 24–48 business hours.
5. Ends with a professional sign-off (no placeholder names or ticket IDs).

Keep the reply concise (3–5 sentences). Output only the email body — no subject line, no preamble."""

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as exc:
        logger.warning("Gemini API error (%s). Using fallback response.", exc)
        return (
            f"Thank you for contacting us. We have received your support request and it has been "
            f"forwarded to our {predicted_queue} team. A specialist will review your case and reach "
            f"out within 24–48 business hours. We appreciate your patience and apologise for any "
            f"inconvenience caused.\n\nWarm regards,\nCustomer Support Team"
        )
