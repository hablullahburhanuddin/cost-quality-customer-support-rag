import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from rag import KnowledgeBase
from app import provider_answer


load_dotenv()
BASE_DIR = Path(__file__).parent


def word_overlap(answer: str, reference: str) -> float:
    normal_answer = {word.lower().strip(".,!?$") for word in answer.split()}
    normal_reference = {word.lower().strip(".,!?$") for word in reference.split()}
    if not normal_reference:
        return 0.0
    return len(normal_answer & normal_reference) / len(normal_reference)


def run(provider: str):
    kb = KnowledgeBase(BASE_DIR / "data")
    cases = json.loads((BASE_DIR / "data" / "evaluation.json").read_text(encoding="utf-8"))
    latencies = []
    scores = []
    print(f"Provider: {provider}")

    for case in cases:
        chunks = kb.retrieve(case["question"], k=3)
        context = "\n\n".join(chunk["text"] for chunk in chunks)
        start = time.perf_counter()
        answer = provider_answer(provider, case["question"], context, 0.2)
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)
        score = word_overlap(answer, case["answer"])
        scores.append(score)
        print(f"- Q: {case['question']}")
        print(f"  A: {answer}")
        print(f"  Reference overlap: {score:.2f}")

    print(f"Average latency: {sum(latencies) / len(latencies):.2f} ms")
    print(f"Average reference overlap: {sum(scores) / len(scores):.2f}")


if __name__ == "__main__":
    provider = os.getenv("BENCHMARK_PROVIDER", "fallback")
    run(provider)
