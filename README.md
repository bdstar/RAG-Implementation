# AquaTech RAG System

A minimal, production-shaped **Retrieval-Augmented Generation (RAG)** pipeline built with
**LlamaIndex**, **ChromaDB**, **Hugging Face sentence-transformers**, and a **FastAPI** backend
with an interactive web UI. It answers questions about the fictional *AquaTech Corporation
Employee Policies* and **refuses to answer (anti-hallucination guardrail)** when the information
is not in the knowledge base.

---

## ✨ Features

- **Document loading & chunking** of PDFs from the `knowledge/` folder (semantic, overlapping chunks).
- **Embeddings + vector store**: `sentence-transformers/all-MiniLM-L6-v2` embeddings persisted in a
  local **ChromaDB** collection.
- **Retrieval + generation**: top-k retrieval, context injection, and grounded generation with the
  `Qwen/Qwen2.5-0.5B-Instruct` LLM (configurable).
- **Pydantic guardrails** (3 layers) so the model says *"I don't know"* instead of hallucinating.
- **FastAPI backend** exposing the end-to-end pipeline (`/api/query`, `/api/ingest`, `/api/upload`, `/api/health`).
- **Interactive chat UI** served at `/` with live status, example queries, source inspection, and PDF upload.
- **Evaluation script** that runs the 3 required test queries (+1 guardrail check).

---

## 📁 Project structure

```
rag/
├── app/
│   ├── config.py          # Settings (env / .env) via pydantic-settings
│   ├── schemas.py         # Pydantic models incl. the GroundedAnswer guardrail
│   ├── llm.py             # Configurable LLM backends (huggingface | stub)
│   ├── guardrails.py      # Prompt contract + JSON parsing + faithfulness check
│   ├── rag_pipeline.py    # LlamaIndex pipeline: load→chunk→embed→store→retrieve→generate
│   ├── main.py            # FastAPI app + routes + serves the UI
│   └── static/index.html  # Interactive web UI
├── knowledge/             # Knowledge base PDFs (the provided AquaTech policies)
├── scripts/
│   ├── generate_knowledge_pdf.py  # Optional: regenerate a sample KB into samples/
│   └── evaluate.py                # Runs the 3 test queries + guardrail check
├── samples/               # Optional generated sample KB (not used at runtime)
├── requirements.txt
├── .env.example
├── README.md
└── SUMMARY.md             # Rationale: embedding model, LLM, chunking strategy
```

---

## 🚀 Quickstart (Windows / PowerShell)

> Requires Python 3.10+ (tested on 3.14). A GPU is optional — the default model runs on CPU too.

```powershell
# 1. (Recommended) create & activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure (copy the example; defaults already work out-of-the-box)
Copy-Item .env.example .env

# 4. Run the API + UI
python -m uvicorn app.main:app --reload --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

On first start the app automatically loads the PDFs in `knowledge/`, chunks them, computes
embeddings, and builds the ChromaDB index. The first query downloads and loads the LLM
(`Qwen/Qwen2.5-0.5B-Instruct`, ~1 GB) once; subsequent queries are fast.

---

## 🔌 LLM configuration

The LLM is configurable in `.env`:

| Variable        | Default                         | Notes |
|-----------------|---------------------------------|-------|
| `LLM_BACKEND`   | `huggingface`                   | `huggingface` (real model) or `stub` (no-GPU extractive fallback). |
| `LLM_MODEL`     | `Qwen/Qwen2.5-0.5B-Instruct`    | Any Hugging Face causal LM. Small, open, and instruction-tuned, so it runs anywhere and follows the JSON guardrail contract. |

**Want a stronger model?** Set `LLM_MODEL` to any larger Hugging Face instruct model
(e.g. `Qwen/Qwen2.5-1.5B-Instruct`). Larger models improve answer recall at the cost of more
memory and slower generation; on low-VRAM GPUs set `LOAD_IN_4BIT=true`. If a model is gated,
add your access token as `HF_TOKEN=hf_...` in `.env`.

**No GPU / want it fully offline-light?** Set `LLM_BACKEND=stub` — the pipeline stays fully
runnable using an extractive fallback that can only ever echo retrieved context (so it cannot
hallucinate). The backend also auto-falls back to the stub if the chosen model fails to load.

---

## 🧪 Evaluation

Runs the 3 required queries plus an out-of-scope guardrail check:

```powershell
python scripts/evaluate.py
```

Expected output:

```
[1] How many days per week can employees work remotely? -> "Up to 3 days a week"   PASS
[2] How many days of PTO do employees get annually?     -> "20 days"               PASS
[3] How many free therapy sessions per year?            -> "up to 12"              PASS
[4] Policy on bonuses in cryptocurrency?  -> "I don't know..." (guardrail)          PASS
RESULT: 4/4 test cases passed.
```

---

## 🌐 API reference

| Method | Endpoint        | Description |
|--------|-----------------|-------------|
| GET    | `/`             | Interactive chat UI. |
| GET    | `/api/health`   | Index status + active models. |
| POST   | `/api/query`    | `{ "query": "...", "top_k": 4 }` → grounded answer + sources. |
| POST   | `/api/ingest`   | Rebuild the vector index from `knowledge/`. |
| POST   | `/api/upload`   | Upload a `.pdf/.txt/.md` to the knowledge base and re-index. |

Interactive Swagger docs are available at **`/docs`**.

Example:

```powershell
$body = @{ query = "How many free therapy sessions are covered?" } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/query -Method POST -Body $body -ContentType "application/json"
```

---

## 🛡️ How hallucination is prevented

1. **Retrieval threshold** — if the best chunk's similarity is below
   `SIMILARITY_THRESHOLD`, refuse before calling the LLM.
2. **Prompt contract + Pydantic** — the LLM must emit JSON validated against the
   `GroundedAnswer` schema; unparseable/ungrounded output becomes a safe refusal.
3. **Faithfulness check** — the answer's content words (and any numbers) must be
   supported by the retrieved context, otherwise it is refused.

See `SUMMARY.md` for the design rationale.
