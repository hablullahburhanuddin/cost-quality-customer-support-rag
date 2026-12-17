import json
import os
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
from dotenv import load_dotenv

from app import provider_answer
from rag import KnowledgeBase


load_dotenv()
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)


def normalize(text: str):
    text = text.lower()
    text = re.sub(r"[^a-z0-9$]+", " ", text)
    return set(text.split()) - {
        "a", "an", "and", "are", "at", "be", "by", "for", "from", "has",
        "have", "how", "i", "if", "in", "is", "it", "my", "of", "on",
        "the", "to", "what", "which", "with",
    }


def evaluate(answer: str, reference: str):
    answer_tokens = normalize(answer)
    reference_tokens = normalize(reference)
    overlap = answer_tokens & reference_tokens
    precision = len(overlap) / len(answer_tokens) if answer_tokens else 0.0
    recall = len(overlap) / len(reference_tokens) if reference_tokens else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    reference_text = re.sub(r"[^a-z0-9$]+", " ", reference.lower()).strip()
    answer_text = re.sub(r"[^a-z0-9$]+", " ", answer.lower()).strip()
    accuracy = 1.0 if reference_text in answer_text else recall
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def run_provider(provider: str, kb: KnowledgeBase, cases):
    rows = []
    errors = []
    latencies = []

    for case in cases:
        chunks = kb.retrieve(case["question"], k=3)
        context = "\n\n".join(chunk["text"] for chunk in chunks)
        start = time.perf_counter()
        try:
            answer = provider_answer(provider, case["question"], context, 0.2)
            status = "success"
        except Exception as exc:
            answer = f"ERROR: {exc}"
            status = "error"
            errors.append(str(exc))
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)
        metrics = evaluate(answer, case["answer"]) if status == "success" else {
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
        }
        rows.append({
            "question": case["question"],
            "reference": case["answer"],
            "answer": answer,
            "latency_ms": round(latency, 2),
            "status": status,
            **metrics,
        })

    successful = [row for row in rows if row["status"] == "success"]
    summary = {
        "provider": provider,
        "successful_queries": len(successful),
        "total_queries": len(rows),
        "accuracy": round(sum(row["accuracy"] for row in successful) / len(successful), 4) if successful else 0.0,
        "precision": round(sum(row["precision"] for row in successful) / len(successful), 4) if successful else 0.0,
        "recall": round(sum(row["recall"] for row in successful) / len(successful), 4) if successful else 0.0,
        "f1": round(sum(row["f1"] for row in successful) / len(successful), 4) if successful else 0.0,
        "average_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }
    return {"summary": summary, "results": rows, "errors": list(dict.fromkeys(errors))}


def create_charts(all_results, case_count):
    providers = [item["summary"]["provider"] for item in all_results]
    summaries = [item["summary"] for item in all_results]
    colors = ["#2878B5", "#D95F02", "#7F8C8D"]

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(10, 6))
    metric_names = ["accuracy", "precision", "recall", "f1"]
    x = range(len(metric_names))
    width = 0.24
    for index, (provider, summary) in enumerate(zip(providers, summaries)):
        values = [summary[name] for name in metric_names]
        ax.bar([position + (index - 1) * width for position in x], values, width,
               label=provider.capitalize(), color=colors[index])
    ax.set_xticks(list(x), [name.upper() for name in metric_names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Provider Quality Metrics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "quality_metrics.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    latencies = [summary["average_latency_ms"] for summary in summaries]
    bars = ax.bar(providers, latencies, color=colors[:len(providers)])
    ax.set_ylabel("Average latency (ms)")
    ax.set_title("Provider Latency Comparison")
    ax.bar_label(bars, fmt="%.2f ms")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "latency_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    width = 0.8 / len(providers)
    for index, item in enumerate(all_results):
        rows = item["results"]
        successful = [row["accuracy"] for row in rows if row["status"] == "success"]
        positions = [x + (index - (len(providers) - 1) / 2) * width for x in range(len(rows))]
        ax.bar(positions, [row["accuracy"] for row in rows], width,
               label=item["summary"]["provider"].capitalize(), color=colors[index])
    ax.set_xticks(range(case_count), [f"Q{i+1}" for i in range(case_count)], rotation=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy score")
    ax.set_title("Per-Question Accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "per_question_accuracy.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    kb = KnowledgeBase(BASE_DIR / "data")
    cases = json.loads((BASE_DIR / "data" / "evaluation.json").read_text(encoding="utf-8"))
    all_results = [
        run_provider("fallback", kb, cases),
    ]

    ollama_result = run_provider("ollama", kb, cases)
    all_results.append(ollama_result)

    gemini_result = run_provider("gemini", kb, cases)
    all_results.append(gemini_result)

    report = {"cases": len(cases), "providers": all_results}
    (OUTPUT_DIR / "provider_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    create_charts(all_results, len(cases))

    for item in all_results:
        summary = item["summary"]
        print(json.dumps(summary, indent=2))
