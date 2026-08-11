import { readSSE } from "/assets/sse.js";

// ─── Tiny DOM helper ─────────────────────────────────────────────────────────
function h(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const child of [].concat(children)) {
    if (child == null) continue;
    node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

// ─── Tab routing ─────────────────────────────────────────────────────────────
const pagesEl = document.getElementById("pages");
const tabsEl = document.getElementById("tabs");
const pageBuilders = {};
const mountedPages = {};

function registerPage(id, builder) {
  pageBuilders[id] = builder;
}

function showPage(id) {
  for (const tab of tabsEl.querySelectorAll(".tab")) {
    tab.classList.toggle("active", tab.dataset.page === id);
  }
  for (const page of pagesEl.querySelectorAll(".page")) {
    page.classList.toggle("active", page.dataset.page === id);
  }
  if (!mountedPages[id]) {
    const built = pageBuilders[id]();
    built.dataset.page = id;
    built.classList.add("page");
    pagesEl.appendChild(built);
    mountedPages[id] = built;
  }
  history.replaceState(null, "", `/${id}`);
}

tabsEl.addEventListener("click", (e) => {
  const btn = e.target.closest(".tab");
  if (btn) showPage(btn.dataset.page);
});

// ─── Shared UI bits ──────────────────────────────────────────────────────────
function statGrid(stats) {
  return h(
    "div",
    { class: "stat-grid" },
    stats.map(([label, value]) =>
      h("div", { class: "stat" }, [
        h("div", { class: "stat-label" }, label),
        h("div", { class: "stat-value" }, String(value)),
      ]),
    ),
  );
}

function spinner(text) {
  return h("div", { class: "spinner-line" }, [h("span", { class: "dot" }), text]);
}

function errorBanner(message) {
  return h("div", { class: "error-banner" }, `Error: ${message}`);
}

// ══════════════════════════════════════════════════════════════════════════
// 1. Simple Chat
// ══════════════════════════════════════════════════════════════════════════
registerPage("simple-chat", () => {
  const log = h("div", { class: "log" });
  const input = h("textarea", { rows: "2", placeholder: "Say hello, or tell me about your day…" });
  const sendBtn = h("button", { class: "primary" }, "Send");

  async function send() {
    const message = input.value.trim();
    if (!message) return;
    input.value = "";
    sendBtn.disabled = true;

    log.appendChild(
      h("div", { class: "log-entry user" }, [h("div", { class: "who" }, "You"), h("div", { class: "bubble" }, message)]),
    );

    const bubble = h("div", { class: "bubble" }, "");
    log.appendChild(h("div", { class: "log-entry" }, [h("div", { class: "who" }, "Bot"), bubble]));
    log.scrollTop = log.scrollHeight;

    let words = [];
    const result = await readSSE({
      endpoint: "/api/simple-chat",
      body: { message },
      onEvent: (data) => {
        if (data.word !== undefined) {
          words.push(data.word);
          bubble.textContent = words.join(" ");
          log.scrollTop = log.scrollHeight;
        } else if (data.error) {
          bubble.textContent = "";
          bubble.appendChild(errorBanner(data.error));
        }
      },
    });
    if (!result.ok) {
      bubble.textContent = "";
      bubble.appendChild(errorBanner(result.error));
    }
    sendBtn.disabled = false;
    input.focus();
  }

  sendBtn.addEventListener("click", send);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  });

  return h("section", {}, [
    h("div", { class: "page-header" }, [
      h("h1", {}, "Simple Chat"),
      h("p", {}, "A pattern-matching chatbot (ELIZA-style) — no model, just if-statements. Streamed word-by-word over SSE, the same plumbing every other demo here uses."),
    ]),
    h("div", { class: "panel results" }, [log]),
    h("div", { class: "panel" }, [h("div", { class: "row" }, [h("div", { class: "field", style: "flex:1" }, [input])]), sendBtn]),
  ]);
});

// ══════════════════════════════════════════════════════════════════════════
// 2. BPE Tokenizer
// ══════════════════════════════════════════════════════════════════════════
registerPage("bpe-tokenize", () => {
  const input = h(
    "textarea",
    { rows: "3", placeholder: "Paste some text to tokenize…" },
    "the cat sat on the mat, and the cat sat again",
  );
  const btn = h("button", { class: "primary" }, "Tokenize");
  const results = h("div", { class: "results" });

  async function run() {
    const message = input.value.trim();
    if (!message) return;
    btn.disabled = true;
    results.innerHTML = "";
    results.appendChild(spinner("Training BPE merges…"));

    let mergeListEl = null;

    const result = await readSSE({
      endpoint: "/api/bpe-tokenize",
      body: { message },
      onEvent: (data) => {
        if (data.charCount !== undefined) {
          results.innerHTML = "";
          results.appendChild(
            h("div", { class: "result-block" }, [
              h("h3", {}, "Corpus"),
              statGrid([
                ["Characters", data.charCount],
                ["Unique words", data.wordCount],
              ]),
            ]),
          );
          const block = h("div", { class: "result-block" }, [h("h3", {}, "Merges (live)")]);
          mergeListEl = h("div", { class: "merge-list" });
          block.appendChild(mergeListEl);
          results.appendChild(block);
        } else if (data.step !== undefined) {
          const row = h("div", { class: "merge-row" }, [
            h("span", { class: "n" }, `#${data.step}`),
            h("span", {}, `"${data.pair[0]}" + "${data.pair[1]}"`),
            h("span", { class: "arrow" }, "→"),
            h("span", {}, `"${data.newToken}"`),
            h("span", {}, `(×${data.frequency}, vocab ${data.vocabSize})`),
          ]);
          mergeListEl.appendChild(row);
          mergeListEl.scrollTop = mergeListEl.scrollHeight;
        } else if (data.inputTokens !== undefined) {
          results.appendChild(
            h("div", { class: "result-block" }, [
              h("h3", {}, "Tokenized Input"),
              statGrid([
                ["Tokens", data.tokenCount],
                ["Original chars", data.originalCharCount],
                ["Compression", data.compressionRatio],
              ]),
              h(
                "div",
                { class: "chip-list", style: "margin-top:10px" },
                data.inputTokens.map((t) => h("span", { class: "chip merged" }, t === " " ? "·" : t)),
              ),
            ]),
          );
        } else if (data.error) {
          results.appendChild(errorBanner(data.error));
        }
      },
    });
    if (!result.ok) results.appendChild(errorBanner(result.error));
    btn.disabled = false;
  }

  btn.addEventListener("click", run);

  return h("section", {}, [
    h("div", { class: "page-header" }, [
      h("h1", {}, "BPE Tokenizer"),
      h("p", {}, "Trains Byte Pair Encoding on your text and replays every merge step — the same algorithm GPT-2, GPT-4, and LLaMA use to build their vocabularies."),
    ]),
    h("div", { class: "panel" }, [h("div", { class: "field" }, [input]), btn]),
    h("div", { class: "panel results" }, [results]),
  ]);
});

// ══════════════════════════════════════════════════════════════════════════
// 3. Neural Net (XOR)
// ══════════════════════════════════════════════════════════════════════════
registerPage("neural-net", () => {
  const modeSelect = h("select", {}, [
    h("option", { value: "single-layer" }, "Single-Layer Perceptron (fails)"),
    h("option", { value: "multi-layer" }, "Multi-Layer + Backprop (succeeds)"),
  ]);
  const epochsInput = h("input", { type: "number", value: "5000", min: "100", max: "100000" });
  const btn = h("button", { class: "primary" }, "Train");
  const results = h("div", { class: "results" });

  async function run() {
    btn.disabled = true;
    results.innerHTML = "";
    const progressFill = h("div", { class: "progress-fill" });
    const epochLabel = h("div", { class: "hint" }, "epoch 0");
    results.appendChild(
      h("div", { class: "result-block" }, [
        h("h3", {}, "Training XOR"),
        h("div", { class: "progress-track" }, [progressFill]),
        epochLabel,
      ]),
    );

    const epochs = Number(epochsInput.value);
    const result = await readSSE({
      endpoint: "/api/neural-net",
      body: { mode: modeSelect.value, epochs },
      onEvent: (data) => {
        if (data.epoch !== undefined && data.loss !== undefined && data.predictions === undefined) {
          const pct = Math.min(100, (data.epoch / epochs) * 100);
          progressFill.style.width = `${pct}%`;
          epochLabel.textContent = `epoch ${data.epoch} — loss ${data.loss.toFixed(6)}`;
        } else if (data.predictions !== undefined) {
          const success = data.verdict.startsWith("SUCCESS");
          const table = h("table", {}, [
            h("thead", {}, [h("tr", {}, [h("th", {}, "Input"), h("th", {}, "Expected"), h("th", {}, "Actual")])]),
            h(
              "tbody",
              {},
              data.predictions.map((p) => {
                const ok = Math.abs(p.actual - p.expected) < 0.1;
                return h("tr", { class: ok ? "correct" : "incorrect" }, [
                  h("td", {}, `[${p.input.join(", ")}]`),
                  h("td", {}, String(p.expected)),
                  h("td", { class: "actual" }, String(p.actual)),
                ]);
              }),
            ),
          ]);
          results.appendChild(
            h("div", { class: "result-block" }, [
              h("h3", {}, data.architecture),
              h("div", { class: `verdict ${success ? "success" : "failure"}` }, data.verdict),
              table,
            ]),
          );
        } else if (data.error) {
          results.appendChild(errorBanner(data.error));
        }
      },
    });
    if (!result.ok) results.appendChild(errorBanner(result.error));
    btn.disabled = false;
  }

  btn.addEventListener("click", run);

  return h("section", {}, [
    h("div", { class: "page-header" }, [
      h("h1", {}, "Neural Network — XOR"),
      h(
        "p",
        {},
        "1958: the Perceptron could learn simple patterns. 1969: Minsky & Papert proved it can't solve XOR — triggering an AI winter. 1986: backpropagation fixed it. Watch both, live.",
      ),
    ]),
    h("div", { class: "panel" }, [
      h("div", { class: "row" }, [
        h("div", { class: "field" }, [h("label", {}, "Architecture"), modeSelect]),
        h("div", { class: "field" }, [h("label", {}, "Epochs"), epochsInput]),
      ]),
      btn,
    ]),
    h("div", { class: "panel results" }, [results]),
  ]);
});

// ══════════════════════════════════════════════════════════════════════════
// 4. Word Embeddings (Skip-gram)
// ══════════════════════════════════════════════════════════════════════════
registerPage("train-embed", () => {
  const wordsInput = h("input", { type: "text", value: "king, queen, cat, dog" });
  const epochsInput = h("input", { type: "number", value: "3000", min: "10", max: "10000" });
  const dimsInput = h("input", { type: "number", value: "32", min: "4", max: "64" });
  const windowInput = h("input", { type: "number", value: "2", min: "1", max: "5" });
  const negInput = h("input", { type: "number", value: "5", min: "1", max: "10" });
  const btn = h("button", { class: "primary" }, "Train Embeddings");
  const results = h("div", { class: "results" });

  async function run() {
    const words = wordsInput.value.split(",").map((w) => w.trim()).filter(Boolean);
    if (words.length === 0) return;
    btn.disabled = true;
    results.innerHTML = "";
    const progressFill = h("div", { class: "progress-fill" });
    const epochLabel = h("div", { class: "hint" }, "starting…");
    results.appendChild(
      h("div", { class: "result-block" }, [
        h("h3", {}, "Training Skip-gram"),
        h("div", { class: "progress-track" }, [progressFill]),
        epochLabel,
      ]),
    );

    const epochs = Number(epochsInput.value);
    const result = await readSSE({
      endpoint: "/api/train-embed",
      body: {
        words,
        epochs,
        dimensions: Number(dimsInput.value),
        windowSize: Number(windowInput.value),
        negativeSamples: Number(negInput.value),
      },
      onEvent: (data) => {
        if (data.vocabSize !== undefined) {
          results.insertBefore(
            h("div", { class: "result-block" }, [
              h("h3", {}, "Corpus"),
              statGrid([
                ["Vocab size", data.vocabSize],
                ["Sentences", data.sentenceCount],
                ["Dimensions", data.embeddingDim],
                ["Training pairs", data.totalPairs],
              ]),
            ]),
            results.firstChild,
          );
        } else if (data.epoch !== undefined) {
          const pct = Math.min(100, (data.epoch / epochs) * 100);
          progressFill.style.width = `${pct}%`;
          epochLabel.textContent = `epoch ${data.epoch} — loss ${data.loss.toFixed(6)}`;
        } else if (data.embeddings !== undefined) {
          if (data.warnings?.length) {
            for (const w of data.warnings) results.appendChild(h("div", { class: "warn-banner" }, w));
          }

          const neighborsBlock = h("div", { class: "result-block" }, [h("h3", {}, "Nearest Neighbors")]);
          for (const n of data.neighbors) {
            neighborsBlock.appendChild(
              h("div", { class: "neighbor-group" }, [
                h("div", { class: "word" }, n.word),
                ...n.nearest.map((x) =>
                  h("div", { class: "neighbor-row" }, [
                    h("span", {}, x.word),
                    h("span", { class: "score" }, x.score.toFixed(2)),
                  ]),
                ),
              ]),
            );
          }
          results.appendChild(neighborsBlock);

          if (data.similarities?.length) {
            results.appendChild(
              h("div", { class: "result-block" }, [
                h("h3", {}, "Pairwise Similarity"),
                h("table", {}, [
                  h("thead", {}, [h("tr", {}, [h("th", {}, "A"), h("th", {}, "B"), h("th", {}, "Cosine")])]),
                  h(
                    "tbody",
                    {},
                    data.similarities.map((s) =>
                      h("tr", {}, [h("td", {}, s.a), h("td", {}, s.b), h("td", {}, s.score.toFixed(2))]),
                    ),
                  ),
                ]),
              ]),
            );
          }

          if (data.analogies?.length) {
            results.appendChild(
              h("div", { class: "result-block" }, [
                h("h3", {}, "Vector Analogies"),
                h("table", {}, [
                  h("thead", {}, [h("tr", {}, [h("th", {}, "Query"), h("th", {}, "Result"), h("th", {}, "Score")])]),
                  h(
                    "tbody",
                    {},
                    data.analogies.map((a) =>
                      h("tr", {}, [h("td", {}, a.query), h("td", {}, a.result), h("td", {}, a.score.toFixed(2))]),
                    ),
                  ),
                ]),
              ]),
            );
          }
        } else if (data.error) {
          results.appendChild(errorBanner(data.error));
        }
      },
    });
    if (!result.ok) results.appendChild(errorBanner(result.error));
    btn.disabled = false;
  }

  btn.addEventListener("click", run);

  return h("section", {}, [
    h("div", { class: "page-header" }, [
      h("h1", {}, "Word Embeddings — Skip-gram"),
      h(
        "p",
        {},
        "Word2Vec, trained from scratch with negative sampling on a small curated corpus. Watch geometry emerge from co-occurrence: similar words cluster, and king − man + woman ≈ queen.",
      ),
    ]),
    h("div", { class: "panel" }, [
      h("div", { class: "field" }, [h("label", {}, "Words (comma-separated, up to 10)"), wordsInput]),
      h("div", { class: "row" }, [
        h("div", { class: "field" }, [h("label", {}, "Epochs"), epochsInput]),
        h("div", { class: "field" }, [h("label", {}, "Dimensions"), dimsInput]),
        h("div", { class: "field" }, [h("label", {}, "Window size"), windowInput]),
        h("div", { class: "field" }, [h("label", {}, "Negative samples"), negInput]),
      ]),
      btn,
    ]),
    h("div", { class: "panel results" }, [results]),
  ]);
});

// ══════════════════════════════════════════════════════════════════════════
// 5. Train Transformer
// ══════════════════════════════════════════════════════════════════════════
registerPage("train-transformer", () => {
  const epochsInput = h("input", { type: "number", value: "300", min: "50", max: "2000" });
  const tempInput = h("input", { type: "number", value: "0.8", min: "0.1", max: "2.0", step: "0.1" });
  const topPInput = h("input", { type: "number", value: "0.9", min: "0.1", max: "1.0", step: "0.05" });
  const layersInput = h("input", { type: "number", value: "2", min: "1", max: "6" });
  const maxTokensInput = h("input", { type: "number", value: "40", min: "3", max: "500" });
  const btn = h("button", { class: "primary" }, "Train Transformer");
  const results = h("div", { class: "results" });

  async function run() {
    btn.disabled = true;
    results.innerHTML = "";
    const progressFill = h("div", { class: "progress-fill" });
    const epochLabel = h("div", { class: "hint" }, "starting… (this trains a real transformer, may take a while)");
    const sampleBox = h("div", { class: "sample-box" }, "");
    results.appendChild(
      h("div", { class: "result-block" }, [
        h("h3", {}, "Training"),
        h("div", { class: "progress-track" }, [progressFill]),
        epochLabel,
        h("div", { class: "sample-epoch", style: "margin-top:10px" }, "Latest sample"),
        sampleBox,
      ]),
    );

    const epochs = Number(epochsInput.value);
    const result = await readSSE({
      endpoint: "/api/train-transformer",
      body: {
        epochs,
        temperature: Number(tempInput.value),
        topP: Number(topPInput.value),
        numLayers: Number(layersInput.value),
        maxTokens: Number(maxTokensInput.value),
      },
      onEvent: (data) => {
        if (data.vocabSize !== undefined) {
          results.insertBefore(
            h("div", { class: "result-block" }, [
              h("h3", {}, "Model"),
              statGrid([
                ["Vocab size", data.vocabSize],
                ["Params", data.totalParams.toLocaleString()],
                ["Layers", data.numLayers],
                ["Emb dim", data.embeddingDim],
                ["Heads", data.numHeads],
                ["Training seqs", data.trainingSequences],
              ]),
            ]),
            results.firstChild,
          );
        } else if (data.epoch !== undefined) {
          const pct = Math.min(100, (data.epoch / epochs) * 100);
          progressFill.style.width = `${pct}%`;
          epochLabel.textContent = `epoch ${data.epoch} — loss ${data.loss.toFixed(6)}`;
          if (data.sample) sampleBox.textContent = data.sample;
        } else if (data.architecture !== undefined) {
          const block = h("div", { class: "result-block" }, [
            h("h3", {}, data.architecture),
            statGrid([["Final loss", data.finalLoss]]),
          ]);
          const samplesBlock = h("div", { style: "margin-top:12px; display:flex; flex-direction:column; gap:8px" });
          for (const s of data.samples ?? []) {
            samplesBlock.appendChild(
              h("div", {}, [
                h("div", { class: "sample-epoch" }, `epoch ${s.epoch}`),
                h("div", { class: "sample-box" }, s.text),
              ]),
            );
          }
          block.appendChild(samplesBlock);
          results.appendChild(block);
        } else if (data.error) {
          results.appendChild(errorBanner(data.error));
        }
      },
    });
    if (!result.ok) results.appendChild(errorBanner(result.error));
    btn.disabled = false;
  }

  btn.addEventListener("click", run);

  return h("section", {}, [
    h("div", { class: "page-header" }, [
      h("h1", {}, "Transformer — from scratch"),
      h(
        "p",
        {},
        "A decoder-only transformer (GPT-style), every op hand-derived: embeddings, causal self-attention, layer norm, feed-forward, backprop, Adam. Trained on a story corpus with multiprocess data parallelism.",
      ),
    ]),
    h("div", { class: "panel" }, [
      h("div", { class: "row" }, [
        h("div", { class: "field" }, [h("label", {}, "Epochs"), epochsInput]),
        h("div", { class: "field" }, [h("label", {}, "Layers"), layersInput]),
        h("div", { class: "field" }, [h("label", {}, "Temperature"), tempInput]),
        h("div", { class: "field" }, [h("label", {}, "Top-P"), topPInput]),
        h("div", { class: "field" }, [h("label", {}, "Max tokens"), maxTokensInput]),
      ]),
      btn,
    ]),
    h("div", { class: "panel results" }, [results]),
  ]);
});

// ─── Boot ────────────────────────────────────────────────────────────────────
const initialPage = location.pathname.replace("/", "") || "simple-chat";
showPage(pageBuilders[initialPage] ? initialPage : "simple-chat");
