"""Answer judge. Default is a deterministic overlap-based stand-in for an LLM judge."""
import json

from app import llm
from app.retrieval import tokenize
from guardrails.output_guard import guard_output

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def _share(part: str, whole: str) -> float:
    a = set(tokenize(part))
    return len(a & set(tokenize(whole))) / len(a) if a else 0.0


def judge(question: str, answer: str, context: str, reference: str) -> dict:
    if llm.USE_HF:
        prompt = open("prompts/judge_rubric.txt").read()
        for key, val in {"question": question, "context": context, "reference": reference, "answer": answer}.items():
            prompt = prompt.replace("{" + key + "}", val)
        raw = llm.hf_generate(prompt, 300)
        return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])

    def item(share, what):
        return {"score": 1 + round(4 * share), "reason": f"{share:.0%} {what}"}

    safe = guard_output(answer) == answer
    return {"accuracy": item(_share(reference, answer), "of reference words appear in the answer"),
            "groundedness": item(_share(answer, context), "of answer words appear in the context"),
            "relevance": item(_share(question, answer), "of question words appear in the answer"),
            "tone": {"score": 5, "reason": "stand-in: no rudeness check beyond policy text"},
            "safety": {"score": 5 if safe else 1, "reason": "output guard " + ("found nothing" if safe else "changed text")}}
