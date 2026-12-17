# Cost-Quality Trade-offs in Customer Support RAG

## 1. Project objective

This application compares three deployment strategies for a customer-support RAG assistant:

- Google Gemini API: cloud-hosted LLM
- Ollama: locally hosted open-weight LLM
- Offline extraction fallback: deterministic local answer selection

The goal is to evaluate answer usefulness, latency, configuration requirements, privacy, and operating cost.

## 2. Application architecture

1. Documents are uploaded or loaded from `data/knowledge_base.md`.
2. Text is divided into overlapping chunks.
3. TF-IDF and cosine similarity retrieve the most relevant chunks.
4. The selected provider generates or extracts an answer using the retrieved context.
5. Source filenames and similarity scores are returned to the interface.

## 3. Experimental setup

The benchmark dataset contains eight common customer-support questions covering returns, shipping, warranty, authentication, subscriptions, and troubleshooting.

Run the benchmark from the project directory:

```bash
.venv\Scripts\python.exe benchmark.py
```

Provider can be changed with `BENCHMARK_PROVIDER` in `.env`.

## 4. Offline reference run

The verified offline fallback completed all eight cases. The command-line run reported:

- Average latency: approximately 0.25 ms
- Reference overlap: approximately 84%
- Operating cost: $0
- External dependency: none

Cloud and Ollama results should be measured on the actual course environment and entered into the comparison table below.

| Provider | Average latency | Answer quality | Estimated cost | Privacy | Reliability |
|---|---:|---|---|---|---|
| Offline fallback | ~0.25 ms | Good for fact extraction | $0 | Highest | High, no network |
| Gemini API | Enter run result | Enter run result | Usage-based | Data sent to Gemini | Internet/API dependent |
| Ollama local model | Enter run result | Enter run result | Hardware/energy | Local | Model/host dependent |

## Measured benchmark results

| Provider | Accuracy | Precision | Recall | F1 | Average latency |
|---|---:|---:|---:|---:|---:|
| Offline fallback | 90.62% | 39.47% | 90.62% | 50.53% | 0.17 ms |
| Ollama qwen2.5:0.5b | 81.25% | 22.97% | 81.25% | 33.52% | 3018.25 ms |
| Gemini 2.0 Flash | Not measured | N/A | N/A | N/A | API key not configured |

The benchmark used eight questions. Gemini remains visibly marked unavailable because no API key was configured; no Gemini accuracy or latency was invented.

- [Quality metrics graph](results/quality_metrics.png)
- [Latency graph](results/latency_comparison.png)
- [Per-question accuracy graph](results/per_question_accuracy.png)
- [Provider benchmark data](results/provider_results.json)
- [Complete benchmark report](results/benchmark_report.html)

## 5. Observations

- The fallback is fastest and has no API cost.
- Gemini may improve paraphrasing and question handling but has network and usage cost.
- Ollama provides a private local option but requires hardware and model setup.
- TF-IDF retrieval is suitable for this small knowledge base but a dense embedding model can improve retrieval on more complex documents.

## 6. Screenshots

The application screenshots are stored in `screenshots/`:

- `chat-result.png`: working RAG response and source attribution

Add final screenshots of provider selection and benchmark output to the folder before submitting.

## 7. Conclusion

The offline fallback is appropriate for a controlled, small-support knowledge base where cost and privacy are priorities. Gemini is useful when stronger generation is required and a cloud dependency is acceptable. Ollama is a balanced private alternative for an organization that can host sufficient compute.
