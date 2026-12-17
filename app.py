import os
import time
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

from rag import KnowledgeBase


load_dotenv()
BASE_DIR = Path(__file__).parent
app = FastAPI(title="Cost-Quality RAG Benchmark")

kb = KnowledgeBase(base_dir=BASE_DIR / "data")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class ChatRequest(BaseModel):
    question: str
    provider: Literal["gemini", "ollama", "fallback"] = "fallback"
    temperature: float = 0.2


class BenchRequest(BaseModel):
    provider: Literal["gemini", "ollama", "fallback"] = "fallback"


def provider_answer(provider: str, question: str, context: str, temperature: float) -> str:
    prompt = (
        "You are a precise customer-support assistant. Answer ONLY using the provided context. "
        "If the answer is not in the context, say: \"I could not find that information in the knowledge base.\"\n\n"
        f"Context:\n{context}\n\nQuestion:\n{question}"
    )

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(503, "GEMINI_API_KEY is not configured")
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        response = httpx.post(url, params={"key": api_key}, json=payload, timeout=60)
        if response.status_code >= 400:
            raise HTTPException(response.status_code, f"Gemini API error: {response.text[:300]}")
        parts = response.json()["candidates"][0]["content"]["parts"]
        return "".join(part.get("text", "") for part in parts)

    if provider == "ollama":
        url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/generate"
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")
        response = httpx.post(url, json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }, timeout=180)
        if response.status_code >= 400:
            raise HTTPException(response.status_code, f"Ollama error: {response.text[:300]}")
        return response.json().get("response", "").strip()

    return kb.answer_from_context(question, context)


@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status():
    return {
        "documents": kb.document_count,
        "chunks": kb.chunk_count,
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "ollama_url": os.getenv("OLLAMA_URL", "http://localhost:11434"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b"),
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    start = time.perf_counter()
    chunks = kb.retrieve(req.question, k=3)
    context = "\n\n".join(chunk["text"] for chunk in chunks)
    answer = provider_answer(req.provider, req.question.strip(), context, req.temperature)
    elapsed_ms = round((time.perf_counter() - start) * 1000)
    return {
        "answer": answer,
        "sources": chunks,
        "latency_ms": elapsed_ms,
        "provider": req.provider,
    }


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No filename supplied")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".txt", ".md"}:
        raise HTTPException(400, "Only .txt and .md files are supported")
    content = file.file.read().decode("utf-8", errors="replace")
    if not content.strip():
        raise HTTPException(400, "Uploaded file is empty")
    kb.add_document(file.filename, content)
    return {"filename": file.filename, "chunks": kb.chunk_count, "documents": kb.document_count}


@app.post("/api/benchmark")
def benchmark(req: BenchRequest):
    if not (BASE_DIR / "data" / "evaluation.json").exists():
        raise HTTPException(404, "Evaluation dataset not found")
    import json
    cases = json.loads((BASE_DIR / "data" / "evaluation.json").read_text(encoding="utf-8"))
    results = []
    start_all = time.perf_counter()
    for case in cases:
        chunks = kb.retrieve(case["question"], k=3)
        context = "\n\n".join(chunk["text"] for chunk in chunks)
        start = time.perf_counter()
        answer = provider_answer(req.provider, case["question"], context, 0.2)
        latency = round((time.perf_counter() - start) * 1000)
        results.append({
            "question": case["question"],
            "answer": answer,
            "reference": case["answer"],
            "latency_ms": latency,
        })
    elapsed = round((time.perf_counter() - start_all) * 1000)
    return {
        "provider": req.provider,
        "results": results,
        "summary": {
            "queries": len(results),
            "total_ms": elapsed,
            "average_ms": round(elapsed / max(len(results), 1)),
        },
    }
