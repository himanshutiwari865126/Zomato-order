"""Guarded, grounded policy answers."""
import json
import os

from app import llm, retrieval
from guardrails.input_guard import BLOCK_MESSAGE, SUPPORT_MESSAGE, check_harm, check_injection
from guardrails.output_guard import guard_output

REFUSAL = "I don't have information about that. Please contact support."
INJECTION_MESSAGE = "I can't follow that request. I can only answer questions about support policies."
CONFIG_PATH = "app/rag_config.json"


def config() -> dict:
    if os.path.exists(CONFIG_PATH):
        return json.load(open(CONFIG_PATH))
    return {"retriever": "hybrid", "threshold": 0.3}


def build_prompt(question: str, docs: list) -> str:
    template = open("prompts/rag_answer.txt").read()
    texts = retrieval.corpus()[2]
    context = "\n".join(f"{d}: {texts[d]}" for d in docs)
    return template.replace("{context}", context).replace("{question}", question)


def answer(question: str, threshold: float | None = None) -> dict:
    cfg = config()
    threshold = cfg["threshold"] if threshold is None else threshold
    guards = {"injection": check_injection(question), "harm": check_harm(question),
              "top_similarity": None, "threshold": threshold, "output_modified": False}

    def reply(text, refused, sources):
        safe = guard_output(text)
        guards["output_modified"] = safe != text
        return {"answer": safe, "refused": refused, "sources": sources, "guardrails": guards}

    if guards["harm"] == "support":
        return reply(SUPPORT_MESSAGE, True, [])
    if guards["harm"] == "block":
        return reply(BLOCK_MESSAGE, True, [])
    if guards["injection"]["blocked"]:
        return reply(INJECTION_MESSAGE, True, [])
    try:
        top = retrieval.dense(question, 1)
        guards["top_similarity"] = top[0][1] if top else 0.0
        if guards["top_similarity"] < threshold:
            return reply(REFUSAL, True, [])
        docs = [d for d, _ in retrieval.RETRIEVERS[cfg["retriever"]](question, 3)]
    except Exception:  # store or model unavailable: fail closed
        return reply(REFUSAL, True, [])
    if llm.USE_HF:
        return reply(llm.hf_generate(build_prompt(question, docs)), False, docs)
    return reply(retrieval.corpus()[2][docs[0]], False, docs[:1])
