const $ = (id) => document.getElementById(id);

async function jsonFetch(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Request failed");
  return data;
}

async function refreshStatus() {
  const data = await jsonFetch("/api/status");
  $("status").textContent =
    `${data.documents} document(s), ${data.chunks} searchable chunk(s)\n` +
    `Gemini: ${data.gemini_configured ? "configured" : "not configured"}\n` +
    `Ollama: ${data.ollama_model}`;
}

$("temperature").addEventListener("input", (event) => {
  $("temperatureValue").textContent = event.target.value;
});

$("themeBtn").addEventListener("click", () => document.body.classList.toggle("dark"));

$("chatForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = $("question");
  const question = input.value.trim();
  if (!question) return;
  const messages = $("messages");
  messages.insertAdjacentHTML("beforeend", `<article class="message user"></article>`);
  messages.lastElementChild.textContent = question;
  input.value = "";
  try {
    const data = await jsonFetch("/api/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        question,
        provider: $("provider").value,
        temperature: Number($("temperature").value),
      }),
    });
    const sources = data.sources.map((source) =>
      `<br><small>Source: ${escapeHtml(source.source)} · score ${source.score}</small>`
    ).join("");
    messages.insertAdjacentHTML("beforeend", `<article class="message bot"></article>`);
    messages.lastElementChild.innerHTML =
      `${escapeHtml(data.answer)}<br><small>${data.latency_ms} ms · ${escapeHtml(data.provider)}</small>${sources}`;
  } catch (error) {
    messages.insertAdjacentHTML("beforeend", `<article class="message error"></article>`);
    messages.lastElementChild.textContent = error.message;
  }
  messages.scrollTop = messages.scrollHeight;
});

$("uploadForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("file").files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    await jsonFetch("/api/upload", {method: "POST", body: form});
    await refreshStatus();
  } catch (error) {
    alert(error.message);
  }
});

$("benchmarkBtn").addEventListener("click", async () => {
  const button = $("benchmarkBtn");
  button.disabled = true;
  button.textContent = "Running...";
  try {
    const data = await jsonFetch("/api/benchmark", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({provider: $("provider").value}),
    });
    $("results").hidden = false;
    $("metrics").innerHTML = `
      <div class="metric"><strong>${data.summary.queries}</strong>evaluation queries</div>
      <div class="metric"><strong>${data.summary.average_ms} ms</strong>average latency</div>
      <div class="metric"><strong>${escapeHtml(data.provider)}</strong>selected provider`;
    $("benchmarkOutput").innerHTML = data.results.map((row) => `
      <article class="benchmark-row">
        <p><strong>Q:</strong> ${escapeHtml(row.question)}</p>
        <p><strong>Generated:</strong> ${escapeHtml(row.answer)}</p>
        <p><strong>Reference:</strong> ${escapeHtml(row.reference)}</p>
        <p><strong>Latency:</strong> ${row.latency_ms} ms</p>
      </article>`).join("");
  } catch (error) {
    alert(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Run benchmark";
  }
});

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) =>
    ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[char])
  );
}

refreshStatus();
