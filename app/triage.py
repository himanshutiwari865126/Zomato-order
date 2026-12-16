"""Ticket triage: build the prompt, generate, parse and validate."""
import json
import re

from app import llm

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]


def parse_label(raw: str):
    """Return a valid label, or None if the output is unparsable or not allowed."""
    match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        label = json.loads(match.group(0)).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in LABELS else None


def classify_ticket(text: str, prompt: str):
    """`prompt` is a template containing {ticket}."""
    filled = prompt.replace("{ticket}", text)
    raw = llm.hf_generate(filled, 30) if llm.USE_HF else llm.stub_triage(text)
    return parse_label(raw)
