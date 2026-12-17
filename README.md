# Cost-Quality Trade-offs in Customer Support RAG

A developer-oriented Generative AI project that compares a cloud LLM (Google Gemini), a local Ollama model, and an offline extractive fallback in a Retrieval-Augmented Generation (RAG) customer-support application.

## Features

- TF-IDF document retrieval with source attribution and similarity scores
- Gemini API integration
- Ollama integration for locally hosted open-weight models
- Offline fallback that requires no API key or model download
- Markdown/text knowledge-base upload
- Batch benchmark with latency measurements
- Responsive browser interface and dark mode

## Requirements

- Python 3.10 or newer
- Internet access only for Gemini
- Optional Ollama installation for the local model path

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python -m uvicorn app:app --reload
```

Open http://127.0.0.1:8000

## Provider configuration

**Offline fallback:** select it and run without configuration.

**Gemini:** add `GEMINI_API_KEY` to `.env`.

**Ollama:** install Ollama, start it, and run:

```bash
ollama pull qwen2.5:0.5b
ollama serve
```

The defaults can be changed in `.env`.

## Benchmarking

Open the application and select a provider, then choose **Run benchmark**. The included dataset in `data/evaluation.json` measures eight support questions and reports generated answers, references, and latency.

For a reproducible command-line benchmark, run:

```bash
python benchmark.py
```

## Evaluation metrics

The project reports:

- Retrieval: TF-IDF cosine-similarity rank
- Generation quality: manual or reference-answer inspection
- Latency: end-to-end request time in milliseconds
- Cost: $0 for fallback and local Ollama; cloud usage according to Gemini billing
- Reliability: API availability and configuration status

For the course report, run all three providers and record average latency, answer correctness, estimated cost, and a brief qualitative assessment.

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the report structure and verified benchmark observations. A working chat screenshot is available in [screenshots/chat-result.png](screenshots/chat-result.png).

## Benchmark screenshots and graphs

- [Complete provider comparison report](screenshots/provider-comparison-report.png)
- [Offline fallback benchmark](screenshots/benchmark-fallback.png)
- [Ollama benchmark](screenshots/benchmark-ollama.png)
- [Gemini not-configured provider screenshot](screenshots/provider-gemini-not-configured.png)
- [Quality metrics graph](results/quality_metrics.png)
- [Latency comparison graph](results/latency_comparison.png)
- [Per-question accuracy graph](results/per_question_accuracy.png)

Gemini can be benchmarked by setting `GEMINI_API_KEY` in `.env`, restarting the server, and running `python evaluate_providers.py`.

## GitHub submission

Create a repository on GitHub, then run:

```bash
git init
git add .
git commit -m "Add Cost-Quality RAG project"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```
