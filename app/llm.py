"""Model backends.

Default: deterministic, offline stand-ins (the brief's fallback). Set USE_HF=1 to load local
open-source models instead (needs transformers and sentence-transformers). The reports in this
repository were produced with the default stand-ins only.
"""
import json
import os
import re
from functools import lru_cache

USE_HF = os.environ.get("USE_HF") == "1"
LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
EMBED_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TRIAGE_RULES = {
    "payment_failure": r"deducted|debited|charged|payment|declined",
    "refund": r"refund|money back|reimburs",
    "wrong_item": r"wrong|different dish|missing|someone else",
    "food_quality": r"cold|stale|tasted|smell|hair|soggy|undercooked|oily|quality",
    "account": r"log ?in|account|phone number|otp|address",
    "delivery_delay": r"late|not reached|still waiting|delivery time|after an hour",
}


@lru_cache(maxsize=1)
def _hf():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return AutoTokenizer.from_pretrained(LLM_NAME), AutoModelForCausalLM.from_pretrained(LLM_NAME)


def hf_generate(prompt: str, max_new_tokens: int = 200) -> str:
    """Greedy decoding with the local instruction model."""
    tok, model = _hf()
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def stub_triage(text: str) -> str:
    """Keyword rules; returns JSON text like the model would, or an unparsable string."""
    hits = {label: len(re.findall(rule, text.lower())) for label, rule in TRIAGE_RULES.items()}
    label = max(hits, key=hits.get)
    return json.dumps({"category": label}) if hits[label] else "unknown"
